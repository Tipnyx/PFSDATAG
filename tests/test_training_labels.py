import copy
import json
import pytest
from portal_bim.params.export_training_labels import make_view,make_coco,geometry_group,CATEGORY_ID,export_dataset,validate_export


def fixture():
    sample=dict(sample_id=0,members=[dict(id='a',ifc_guid='guid-a',role='main_column',section='H400'),dict(id='b',ifc_guid='guid-b',role='rafter',section='H450')],connections=[])
    view=dict(view='front',image_size_px=[200,100],view_to_pixel=[[10,0,30],[0,-10,80],[0,0,1]],world_to_view=[[0,1,0],[0,0,1]],hidden_edges_drawn=False,
              members=[dict(member_id='a',ifc_guid='guid-a',edges=[dict(visibility='visible',points_m=[[0,0],[2,3]]),dict(visibility='hidden',points_m=[[0,0],[4,0]])]),
                       dict(member_id='b',ifc_guid='guid-b',edges=[dict(visibility='hidden',points_m=[[1,1],[2,2]])])])
    return sample,view


def test_transform_boxes_and_hidden_exclusion():
    sample,source=fixture();view=make_view(sample,source,'clean_front','image.png')
    a,b=view['components'];assert a['visible_paths_px']==[[[30.,80.],[50.,50.]]]
    assert a['bbox_visible_xywh']==[29.5,49.5,21.,31.]
    assert a['bbox_projected_edges_xywh']==[30.,50.,40.,30.]
    assert b['visibility']=='hidden_only' and b['bbox_visible_xywh'] is None and not b['detection_eligible']
    s=dict(sample_key='sample_0000',geometry_group_id='x',views=[view])
    assert len(make_coco([s])['annotations'])==1
    assert make_coco([s])['annotations'][0]['member_id']=='a'


def test_annotation_transform_is_not_double_clean_coordinates():
    sample,source=fixture()
    view=make_view(sample,source,'annotated_front','image.png',matrix=[[3,0,90],[0,-3,60],[0,0,1]],size=[240,180],stroke_width=1.5)
    assert view['components'][0]['visible_paths_px']==[[[90.,60.],[96.,51.]]]
    assert view['ifc_world_to_pixel']==[[0,3,0,90],[0,0,-3,60],[0,0,0,1]]


def test_visibility_thresholds_and_no_edges():
    sample,source=fixture();source['hidden_edges_drawn']=True;source['members'][1]['edges']=[]
    labels=make_view(sample,source,'front','image.png',min_length=100)['components']
    assert labels[0]['ignore_reason']=='below_min_visible_length'
    assert labels[1]['visibility']=='no_projected_edges'
    assert labels[1]['bbox_projected_edges_xywh'] is None


def test_stable_categories_and_geometry_group():
    sample,source=fixture();a=geometry_group(sample);sample['members'][0]['ifc_guid']='new-guid'
    assert geometry_group(sample)==a and CATEGORY_ID['wall_brace']==17
    sample['members'][0]['section']='H600';assert geometry_group(sample)!=a
    with pytest.raises(ValueError,match='identity'):make_view(sample,source,'front','image.png')


def test_full_export_and_tamper_checks(tmp_path):
    from portal_bim.cli.generate_data import main
    root=tmp_path/'source';out=root/'training_labels'
    layout=tmp_path/'layout.json'
    layout.write_text(json.dumps(dict(span_m=12,eave_height_m=5,roof_slope=.1,frame_positions_m=[0,5],doors=[],wall_girt_levels_m=[1.4,3.])),encoding='utf-8')
    assert main(['1',str(root),'--structure-mode','detailed','--drawing-mode','solid','--annotate','--layout-config',str(layout),'--export-labels'])==0
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['image_count']==6 and validate_export(out)['ok']
    path=out/'samples/sample_0000.json';payload=json.loads(path.read_text(encoding='utf-8'))
    target=next(c for c in payload['views'][0]['components'] if c['detection_eligible'])
    target['bbox_visible_xywh'][0]+=10;path.write_text(json.dumps(payload),encoding='utf-8')
    with pytest.raises(ValueError,match='provenance'):validate_export(out)
    assert not json.loads((out/'label_audit.json').read_text(encoding='utf-8'))['ok']
