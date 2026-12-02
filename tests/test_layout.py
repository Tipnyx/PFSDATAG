import copy
import json
import random
from pathlib import Path
import pytest
from portal_bim.core.generator import generate_params
from portal_bim.core.layout_frame import build_layout_frame
from portal_bim.audit.layout_validation import validate_layout_sample
from portal_bim.cli.generate_data import main,generate_dataset

def parameters():
    random.seed(42);return generate_params()

def configuration():
    return dict(span_m=24,eave_height_m=7,roof_slope=.05,frame_positions_m=[0,5.5,12.5,21],
                transverse_axes_m=[-12,-6,0,6,12],wall_girt_levels_m={'left':[1.2,2.8,5.5],'right':[1.5,4.,5.8],'front':[1.3,3.,5.5],'rear':[1.6,3.5,5.5]},
                doors=[dict(id='entry1',wall='front',center_m=-5,width_m=3,height_m=4),dict(id='entry2',wall='front',center_m=5,width_m=4,height_m=4.5),dict(id='rear1',wall='rear',center_m=0,width_m=4,height_m=4.2)],
                sections={'wall_girt':'C160x60x20x2','roof_purlin':'C220x75x20x2.5','gable_post':'RHS180x160x5','door_jamb':'RHS200x200x6','door_header':'RHS150x200x5'})

def test_layout_dimensions_roles_and_openings():
    data=build_layout_frame(parameters(),configuration())
    assert validate_layout_sample(data)
    assert data['params']['bay_spacing'] is None
    assert data['params']['bay_spacings_m']==[5.5,7.,8.5]
    assert len(data['layout']['doors'])==3
    assert {m['section'] for m in data['members'] if m['role']=='wall_girt'}=={'C160x60x20x2'}
    assert {m['section'] for m in data['members'] if m['role']=='roof_purlin'}=={'C220x75x20x2.5'}
    # All primary geometry shifts rigidly; flange/end-plate widths never scale.
    cols=[m for m in data['members'] if m['role']=='main_column']
    assert sorted({m['primitives'][0]['origin'][0] for m in cols})==[0,5.5,12.5,21]
    corrupted=copy.deepcopy(data)
    next(m for m in corrupted['members'] if m['role']=='wall_girt')['end'][0]+=.5
    with pytest.raises(ValueError,match='secondary bay'):validate_layout_sample(corrupted)

def test_no_doors_and_explicit_posts():
    c=configuration();c['doors']=[];c['gable_posts_m']={'front':[-12,-7,-1,4,12],'rear':[-12,-3,5,12]}
    data=build_layout_frame(parameters(),c)
    assert validate_layout_sample(data)
    assert not any(m['role'] in ('door_header','door_jamb') for m in data['members'])

def test_seeded_sampler_layout_variation_and_boundary_cases():
    from portal_bim.core.layout_config import sample_layout
    signatures=[]
    for seed in range(60):
        random.seed(seed);p=generate_params();cfg=sample_layout(p)
        data=build_layout_frame(p,cfg)
        assert validate_layout_sample(data)
        signatures.append((len(data['layout']['doors']),len(data['layout']['gable_posts_m']['front'])))
        random.seed(seed);p2=generate_params()
        assert sample_layout(p2)==cfg
    assert {n for n,_ in signatures}>={0,1,2,3,4}

@pytest.mark.parametrize('change',[
    {'frame_positions_m':[0,7,6]}, {'frame_positions_m':[1,7]}, {'frame_positions_m':[0,20]},
    {'frame_positions_m':[0,float('nan')]}, {'transverse_axes_m':[-10,12]},
    {'wall_girt_levels_m':[1,1.05]}, {'sections':{'wall_girt':'H300x200x6x8'}},
    {'sections':{'door_jamb':'RHS100x100x60'}}, {'gable_posts_m':{'front':[-12,-5,12]}},
    {'doors':[dict(id='d',wall='left',center_m=0,width_m=3,height_m=4)]},
    {'doors':[dict(id='d',wall='front',center_m=11,width_m=3,height_m=4)]},
    {'doors':[dict(id='d',wall='front',center_m=0,width_m=3,height_m=4),dict(id='e',wall='front',center_m=2,width_m=3,height_m=4)]},
    {'unknown':123},
])
def test_invalid_layouts(change):
    c=configuration();c.update(change)
    with pytest.raises(ValueError):build_layout_frame(parameters(),c)

def test_cli_invalid_config_preserves_directory(tmp_path):
    out=tmp_path/'keep';out.mkdir();marker=out/'marker';marker.write_text('keep')
    cfg=tmp_path/'layout.json';cfg.write_text('{}')
    with pytest.raises(SystemExit):main(['1',str(out),'--structure-mode','detailed','--drawing-mode','solid','--layout-config',str(cfg),'--clean'])
    assert marker.read_text()=='keep'
    with pytest.raises(ValueError,match='new empty'):generate_dataset(1,out,structure_mode='detailed',drawing_mode='solid',layout_config={})

def test_end_to_end_layout_annotations_and_audit(tmp_path):
    from portal_bim.audit.audit_dataset import audit_dataset
    data=generate_dataset(1,tmp_path/'dataset',seed=42,structure_mode='detailed',drawing_mode='solid',annotate=True,layout_config=configuration())
    report=audit_dataset(tmp_path/'dataset',expected_count=1,ifc_rules=True)
    assert report.ok,report.errors
    sheets=json.loads((tmp_path/'dataset/sample_0000/annotated/annotations.json').read_text(encoding='utf-8'))['sheets']
    for view in ('plan','side'):
        dims=sheets[view]['dimensions']
        assert [d['value_m'] for d in dims if d['source'].startswith('bay_spacing_')]==[5.5,7.,8.5]
        assert next(d['value_m'] for d in dims if d['source']=='total_length')==21
    assert [d['value_m'] for d in sheets['front']['dimensions'] if d['source'].startswith('transverse_spacing_')]==[6.]*4
