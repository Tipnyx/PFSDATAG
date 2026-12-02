import copy
import json
import random
from dataclasses import replace

import numpy as np
import pytest

from portal_bim.core.generator import generate_params
from portal_bim.core.detailed_frame import build_detailed_frame,write_detailed_ifc
from portal_bim.audit.detailed_audit import geometry_summary
from portal_bim.cli.generate_data import generate_dataset,main


@pytest.mark.parametrize('span,height,bays',[(12,4.5,1),(36,12,8),(27.3,6.6,2)])
def test_detail_template_axes_offsets_and_door_clearance(span,height,bays):
    random.seed(42);p=generate_params()
    p=replace(p,span=span,eave_height=height,n_bays=bays,ridge_height=height+span*p.roof_slope/2)
    data=build_detailed_frame(p)
    members=data['members'];rules=data['detail_rules']
    assert len({m['id'] for m in members})==len(members)
    for m in members:
        for shape in m['primitives']:
            assert shape['depth']>0
            assert np.isclose(np.dot(shape['axis'],shape['ref']),0)
            assert np.isclose(np.linalg.norm(shape['ref']),1)
        if m['role']=='main_column':
            assert m['end'][1]==p.eave_height  # annotations retain nominal axes
        if m['role']=='roof_purlin':
            shape=m['primitives'][0]
            direction=np.cross(shape['axis'],shape['ref'])
            assert direction[2]>0 and abs(direction[1])>0  # normal follows slope
        if m['role']=='gable_girt':
            crosses_door=m['start'][2]<rules['door_width_m']/2 and m['end'][2]>-rules['door_width_m']/2
            assert not crosses_door or m['start'][1]-.06>=rules['door_height_m']+.1
    assert rules['door_clear_height_m']==pytest.approx(rules['door_height_m']-.1)
    assert rules['roof_rows_per_slope']>=2
    assert data['params']['n_purlins_per_slope']==rules['roof_rows_per_slope']
    assert data['source_params']['n_purlins_per_slope']==p.n_purlins_per_slope


def test_ifc_main_joints_have_no_overlapping_volume_and_haunch_exists(tmp_path):
    from portal_bim.drawing.draw_ifc import load_solids
    random.seed(42);p=generate_params();data=build_detailed_frame(p)
    write_detailed_ifc(data,tmp_path/'model.ifc')
    solids=load_solids(tmp_path/'model.ifc')
    report=geometry_summary(solids,data)
    assert report['primary_clashes']==[]
    assert all(s['solid_count']==1 and s['valid'] for s in report['parts'].values())
    left=report['parts']['F00_L_rafter']['bounds_ifc_m']
    plate=report['parts']['F00_L_eaves_plate']['bounds_ifc_m']
    # Vertical sawn end touches plate face, not the column axis.
    # OCC Add() enlarges boxes by each shape's tolerance (~10 micrometres).
    assert left[1]==pytest.approx(plate[4],abs=3e-5)
    from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
    by_id={s.member_id:s for s in solids}
    distance=BRepExtrema_DistShapeShape(by_id['F00_L_rafter'].shape,by_id['F00_L_eaves_plate'].shape)
    assert distance.IsDone() and distance.Value()<1e-7
    right=report['parts']['F00_R_rafter']['bounds_ifc_m']
    assert left[4]<0<right[1]  # ridge gap occupied by two end plates
    # Eaves haunch extends appreciably below the un-haunched rafter lower edge.
    assert left[2]<p.eave_height-p.rafter_section[1]/2000-.1
    assert report['parts']['F00_L_base']['bounds_ifc_m'][5]==pytest.approx(0,abs=2e-5)


def test_detailed_requires_solid_before_clean(tmp_path):
    out=tmp_path/'preserve';out.mkdir();marker=out/'marker';marker.write_text('keep')
    with pytest.raises(SystemExit): main(['1',str(out),'--clean','--structure-mode','detailed'])
    assert marker.read_text()=='keep'
    with pytest.raises(ValueError,match='requires solid'):generate_dataset(1,out,structure_mode='detailed')


def test_single_frame_selection_and_annotation(tmp_path):
    from portal_bim.audit.audit_dataset import audit_dataset
    data=generate_dataset(1,tmp_path,seed=42,structure_mode='detailed',drawing_mode='solid',annotate=True)
    report=audit_dataset(tmp_path,expected_count=1)
    assert report.ok,report.errors
    folder=tmp_path/'sample_0000'
    selection=json.loads((folder/'single_frame/view.json').read_text(encoding='utf-8'))
    assert len(selection['included_member_ids'])==10  # 2 columns + 2 rafters + 6 plates
    assert not any(mid.startswith('G') or mid.startswith('P_') for mid in selection['included_member_ids'])
    sheet=json.loads((folder/'single_frame/annotations.json').read_text(encoding='utf-8'))
    assert len(sheet['dimensions'])==3
    assert next(d['value_m'] for d in sheet['dimensions'] if d['source']=='span')==data[0]['params']['span']
    # Corruption must be reported rather than accepting a missing single-frame member.
    selection['included_member_ids'].pop()
    (folder/'single_frame/view.json').write_text(json.dumps(selection),encoding='utf-8')
    assert not audit_dataset(tmp_path).ok


def test_basic_cannot_overwrite_detailed(tmp_path):
    (tmp_path/'metadata.json').write_text(json.dumps([dict(structure_mode='detailed',drawing_mode='solid',annotated=False)]))
    with pytest.raises(ValueError,match='Drawing mode differs'):
        generate_dataset(1,tmp_path,drawing_mode='solid')
