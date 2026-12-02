import copy
import random
from collections import Counter
import pytest
from portal_bim.core.generator import generate_params
from portal_bim.core.layout_frame import build_layout_frame
from portal_bim.core.joint_detail import refine_joints
from portal_bim.core.bracing import add_bracing,settings,validate_bracing


def layout():return dict(span_m=24,eave_height_m=7,roof_slope=.05,frame_positions_m=[0,6,13],doors=[],wall_girt_levels_m=[1.4,3,5.5])


def test_bracing_contract_and_distinct_adjacent_bays():
    random.seed(42);base=refine_joints(build_layout_frame(generate_params(),layout()))
    data=add_bracing(base);count=Counter(m['role'] for m in data['members'])
    assert count['wall_brace']==count['roof_brace']==8
    assert count['eave_strut']==4 and count['ridge_strut']==2 and count['fly_brace']==6
    assert validate_bracing(data)
    assert 'bracing' not in base
    data['bracing']['settings']['bays']=[0]
    with pytest.raises(ValueError):validate_bracing(data)


@pytest.mark.parametrize('value',[{'bays':[0,0]},{'bays':[2]},{'bays':[True]}, {'fly_braces':'false'}, {'bar_width_m':float('nan')},{'unexpected':1}])
def test_reject_invalid_bracing_settings(value):
    with pytest.raises(ValueError):settings(value,2)


def test_disabled_features_and_empty_bays():
    random.seed(42);base=refine_joints(build_layout_frame(generate_params(),layout()))
    data=add_bracing(base,dict(bays=[],fly_braces=False,ridge_strut=False,eave_struts=False))
    assert data['members']==base['members'] and data['bracing']['member_ids']==[]
    assert validate_bracing(data)
    from portal_bim.core.bracing import view_member_ids
    assert all(view_member_ids(data).values())


def test_bracing_ifc_end_to_end(tmp_path):
    import json
    import ifcopenshell
    from portal_bim.cli.generate_data import main
    from portal_bim.audit.audit_dataset import audit_dataset
    config=tmp_path/'layout.json';cfg=layout();cfg['frame_positions_m']=[0,6]
    config.write_text(json.dumps(cfg),encoding='utf-8')
    root=tmp_path/'dataset'
    assert main(['1',str(root),'--structure-mode','detailed','--drawing-mode','solid','--joint-mode','refined','--bracing-mode','standard','--layout-config',str(config)])==0
    assert audit_dataset(root,expected_count=1,ifc_rules=True).ok
    model=ifcopenshell.open(str(root/'sample_0000/model.ifc'))
    assert len(model.by_type('IfcCircleHollowProfileDef'))==3
    report=json.loads((root/'sample_0000/geometry_check.json').read_text(encoding='utf-8'))
    assert report['joint_check']['ok']
