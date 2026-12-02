import json
import numpy as np
import pytest

from portal_bim.params.export_training_labels import make_view
from portal_bim.params.building_parameters import pair_rows


def test_engineering_labels_use_actual_transform_and_member_stroke():
    sample=dict(members=[dict(id='c',ifc_guid='g',role='main_column',section='H400')])
    source=dict(view='front',view_to_pixel=np.eye(3).tolist(),image_size_px=[100,100],world_to_view=[[0,1,0],[0,0,1]],hidden_edges_drawn=False,
                members=[dict(member_id='c',ifc_guid='g',edges=[dict(visibility='visible',points_m=[[0,0],[1,2]])])])
    matrix=[[30,0,90],[0,-30,150],[0,0,1]]
    view=make_view(sample,source,'engineering_front','new.png',matrix=matrix,size=[300,240],stroke_widths={'c':2.55})
    assert view['components'][0]['visible_paths_px']==[[[90.,150.],[120.,90.]]]
    assert view['components'][0]['bbox_visible_xywh']==[88.725,88.725,32.55,62.55]
    with pytest.raises(ValueError,match='stroke widths'):
        make_view(sample,source,'engineering_front','new.png',stroke_widths={})


def test_parameter_pairs_add_new_inputs_without_changing_target():
    record=dict(sample_key='sample_0000',geometry_group_id='geometry',truth_file='same_truth.json',
                images=[dict(variant=v,file=v+'.png') for v in ('clean','annotated','engineering')],engineering_style='engineering_compact_v1')
    row=pair_rows([record])[0]
    assert row['target_file']=='same_truth.json'
    assert row['input_view_sets']['engineering']==['engineering.png']
    record.pop('engineering_style');record['images']=record['images'][:2]
    assert set(pair_rows([record])[0]['input_view_sets'])=={'clean','annotated'}


@pytest.mark.parametrize('flags', [[], ['--annotate'], ['--engineering-views'], ['--annotation-style','engineering']])
def test_generation_wires_new_sheets_before_dependent_exports(tmp_path,monkeypatch,flags):
    from portal_bim.cli import generate_data as cli
    from portal_bim.drawing import draw_engineering
    from portal_bim.params import export_training_labels,building_parameters
    events=[]
    def generate(count,output,**kwargs):
        assert kwargs['annotate'] is False
        output.mkdir();(output/'metadata.json').write_text(json.dumps([dict(sample_id=0)]))
        events.append('model')
    monkeypatch.setattr(cli,'generate_dataset',generate)
    monkeypatch.setattr(draw_engineering,'draw_engineering_all',lambda *a:events.append('engineering'))
    monkeypatch.setattr(export_training_labels,'export_dataset',lambda *a:events.append('labels'))
    monkeypatch.setattr(building_parameters,'export_dataset',lambda *a:events.append('parameters'))
    assert cli.main(['1',str(tmp_path/'new'),'--structure-mode','detailed','--drawing-mode','solid','--joint-mode','refined',
                     '--export-labels','--export-parameters',*flags])==0
    assert events==['model','engineering','labels','parameters']


@pytest.mark.parametrize('style,annotated', [('legacy',True), ('none',False)])
def test_explicit_annotation_style_excludes_engineering(tmp_path,monkeypatch,style,annotated):
    from portal_bim.cli import generate_data as cli
    from portal_bim.drawing import draw_engineering
    calls=[]
    monkeypatch.setattr(cli,'generate_dataset',lambda *a,**kw:calls.append(kw['annotate']))
    monkeypatch.setattr(draw_engineering,'draw_engineering_all',lambda *a:pytest.fail('Unexpected engineering export'))
    assert cli.main(['1',str(tmp_path/'source'),'--structure-mode','detailed','--drawing-mode','solid',
                     '--annotation-style',style])==0
    assert calls==[annotated]


def test_default_parameter_pairs_have_no_empty_legacy_inputs():
    record=dict(sample_key='sample_0000',geometry_group_id='g',truth_file='truth.json',
                images=[dict(variant=v,file=v+'.png') for v in ('clean','engineering')],engineering_style='engineering_compact_v1')
    assert list(pair_rows([record])[0]['input_view_sets'])==['engineering','clean']


def test_inspector_names_describe_views_without_version_labels():
    from portal_bim.params.label_preview import PAGE
    assert "engineering_front:'正立面'" in PAGE
    assert "engineering_side:'纵向立面'" in PAGE
    assert "engineering_plan:'平面图'" in PAGE
    assert '新版' not in PAGE and '旧版' not in PAGE


def test_default_package_end_to_end(tmp_path):
    from portal_bim.cli.generate_data import main
    from portal_bim.params.building_parameters import read,save
    from portal_bim.experiment.reading_baseline import prepare
    config=tmp_path/'layout.json'
    save(config,dict(span_m=12,eave_height_m=5,roof_slope=.1,frame_positions_m=[0,5],
                     doors=[],wall_girt_levels_m=[1.4,3.]))
    root=tmp_path/'dataset'
    assert main(['1',str(root),'--structure-mode','detailed','--drawing-mode','solid',
                 '--layout-config',str(config),'--export-labels','--export-parameters'])==0
    assert (root/'sample_0000/engineering/front_elevation.png').is_file()
    assert not (root/'sample_0000/annotated').exists()
    labels=read(root/'training_labels/samples/sample_0000.json')
    assert {v['name'] for v in labels['views']}=={f'{kind}_{view}' for kind in ('clean','engineering') for view in ('plan','front','side')}
    assert read(root/'training_labels/label_audit.json')['ok']
    assert read(root/'building_parameters/parameter_audit.json')['ok']
    pair=json.loads((root/'building_parameters/pairs.jsonl').read_text(encoding='utf8'))
    assert set(pair['input_view_sets'])=={'clean','engineering'}
    experiment=tmp_path/'experiment'
    prepare(root/'building_parameters',experiment)
    for view in ('front','side','plan'):
        original=root/'building_parameters/samples/sample_0000/images'/f'engineering_{view}.png'
        assert (experiment/'public/cases/case_0000'/f'{view}.png').read_bytes()==original.read_bytes()
