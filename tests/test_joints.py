import copy,json,random
import numpy as np
import pytest
from portal_bim.core.generator import generate_params
from portal_bim.core.layout_config import sample_layout
from portal_bim.core.layout_frame import build_layout_frame
from portal_bim.core.joint_detail import refine_joints,settings
from portal_bim.audit.layout_validation import validate_layout_sample

def fixture_layout():
    return dict(span_m=24,eave_height_m=7,roof_slope=.05,frame_positions_m=[0,6],doors=[],
                transverse_axes_m=[-12,-6,0,6,12],wall_girt_levels_m=[1.4,3,5.5],
                sections={'main_column':'H400x250x8x12','rafter':'H450x200x8x12'})

def test_refined_layout_sampler_and_clearance():
    for seed in range(25):
        random.seed(seed);p=generate_params();cfg=sample_layout(p)
        data=refine_joints(build_layout_frame(p,cfg))
        assert validate_layout_sample(data)
        assert len({m['id'] for m in data['members']})==len(data['members'])
        assert sum(m['role']=='bolt' for m in data['members'])==12*(p.n_bays+1)
        assert sum(m['role']=='column_stiffener' for m in data['members'])==8*(p.n_bays+1)
        for m in data['members']:
            if m['role']=='roof_purlin':
                shape=m['primitives'][0];ref=np.array(shape['ref']);axis=np.array(shape['axis'])
                assert np.cross(axis,ref)[2]>0
                assert ref[1]*m['start'][2]<0  # C opening points toward ridge
            if m['role']=='purlin_cleat':assert m['primitives'][0]['depth']==.008

@pytest.mark.parametrize('config',[{'main_bolts':'false'},{'cleat_thickness_m':float('nan')},{'purlin_roof_clearance_m':-.01},{'unknown':1}])
def test_invalid_joint_settings(config):
    with pytest.raises(ValueError):settings(config)

def test_joint_audit_detects_gap_clash_and_disconnected_piece():
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.gp import gp_Pnt
    from portal_bim.drawing.draw_ifc import Solid
    from portal_bim.audit.joint_audit import joint_summary
    def run(x,connect=True):
        solids=[Solid('a','a','base_plate',BRepPrimAPI_MakeBox(gp_Pnt(0,0,0),1,1,1).Shape()),Solid('b','b','plate',BRepPrimAPI_MakeBox(gp_Pnt(x,0,0),1,1,1).Shape())]
        data={'members':[{'id':'a','role':'base_plate'},{'id':'b','role':'plate'}],'connections':[{'a':'a','b':'b','kind':'contact'}] if connect else [],'joint_settings':{}}
        records={'a':{'bounds_ifc_m':[0,0,0,1,1,1]},'b':{'bounds_ifc_m':[x,0,0,x+1,1,1]}}
        return joint_summary(solids,data,records)
    assert run(1)['ok']
    assert run(1.02)['connection_gaps']
    assert run(.9)['overlaps']
    assert run(1,False)['unrooted_member_ids']==['b']

def test_refined_ifc_holes_contacts_and_export(tmp_path):
    import ifcopenshell
    from portal_bim.cli.generate_data import generate_dataset
    from portal_bim.audit.audit_dataset import audit_dataset
    data=generate_dataset(1,tmp_path/'refined',seed=42,structure_mode='detailed',drawing_mode='solid',annotate=True,layout_config=fixture_layout(),joint_mode='refined')[0]
    root=tmp_path/'refined';folder=root/'sample_0000'
    model=ifcopenshell.open(str(folder/'model.ifc'))
    assert len(model.by_type('IfcMechanicalFastener'))==24
    assert len([v for v in model.by_type('IfcBooleanResult') if v.Operator=='DIFFERENCE'])==48
    geo=json.loads((folder/'geometry_check.json').read_text(encoding='utf-8'))
    assert geo['joint_check']['ok'] and not geo['joint_check']['connection_gaps']
    assert audit_dataset(root,ifc_rules=True).ok
    for name in ('roof_purlin','eaves','ridge','gable_top'):assert (folder/f'joints/{name}.png').exists()
    meta=json.loads((root/'metadata.json').read_text(encoding='utf-8'))
    meta[0]['connections'].pop()
    (folder/'detail_model.json').write_text(json.dumps(meta[0]),encoding='utf-8');(root/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')
    assert not audit_dataset(root).ok
