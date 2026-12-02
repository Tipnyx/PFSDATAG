"""Spatial checks of refined connection geometry, independent of its builder."""
import hashlib,json,math

def joint_summary(solids,sample,records):
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    by_id={s.member_id:s.shape for s in solids};ids=sorted(by_id)
    overlaps=[];tested=0
    # Broad phase over ALL members, not only the main frame. Every positive
    # volume clash is reported; connected pairs are never blindly exempted.
    for i,a in enumerate(ids):
        ba=records[a]['bounds_ifc_m']
        for b in ids[i+1:]:
            bb=records[b]['bounds_ifc_m']
            if any(min(ba[k+3],bb[k+3])-max(ba[k],bb[k])<1e-5 for k in range(3)):continue
            op=BRepAlgoAPI_Common(by_id[a],by_id[b]);op.Build()
            if not op.IsDone():raise ValueError('Boolean intersection failed '+a+' / '+b)
            props=GProp_GProps();brepgprop.VolumeProperties(op.Shape(),props);tested+=1
            if props.Mass()>1e-8:overlaps.append(dict(a=a,b=b,volume_m3=props.Mass()))
    pairs={tuple(sorted((c['a'],c['b']))) for c in sample['connections']}
    gaps=[];distances=[]
    for a,b in sorted(pairs):
        op=BRepExtrema_DistShapeShape(by_id[a],by_id[b]);op.Perform()
        if not op.IsDone():raise ValueError('Distance computation failed '+a+' / '+b)
        value=op.Value();distances.append(dict(a=a,b=b,distance_m=value))
        if value>2e-6:gaps.append(dict(a=a,b=b,distance_m=value))
    # Graph connectivity to a primary or shared base plate catches unconnected
    # pieces that cannot be detected through edge distances alone.
    adjacency={i:set() for i in ids}
    for a,b in pairs:adjacency[a].add(b);adjacency[b].add(a)
    roots={m['id'] for m in sample['members'] if m['role']=='base_plate'};seen=set(roots);queue=list(roots)
    while queue:
        for neighbor in adjacency[queue.pop()]-seen:seen.add(neighbor);queue.append(neighbor)
    unrooted=sorted(set(ids)-seen)
    clearance_checks=[];clearance_errors=[]
    for g in sample.get('joint_groups',[]):
        if g['kind']!='roof_web_cleat':continue
        members={m['id']:m for m in sample['members']}
        support=next(i for i in g['member_ids'] if members[i]['role']=='rafter')
        for mid in g['member_ids']:
            if members[mid]['role']!='roof_purlin':continue
            op=BRepExtrema_DistShapeShape(by_id[mid],by_id[support]);op.Perform()
            if not op.IsDone():raise ValueError('Roof clearance distance failed')
            record=dict(purlin=mid,rafter=support,distance_m=op.Value(),expected_m=sample['joint_settings']['purlin_roof_clearance_m'])
            clearance_checks.append(record)
            if not math.isclose(record['distance_m'],record['expected_m'],abs_tol=2e-6):clearance_errors.append(record)
    return dict(schema_version='1.0',source_connections_sha256=hashlib.sha256(json.dumps(sample['connections'],sort_keys=True).encode()).hexdigest(),
                source_settings_sha256=hashlib.sha256(json.dumps(sample['joint_settings'],sort_keys=True).encode()).hexdigest(),
                boolean_pairs_tested=tested,overlaps=overlaps,connection_distances=distances,connection_gaps=gaps,
                unrooted_member_ids=unrooted,contact_tolerance_m=2e-6,clash_volume_tolerance_m3=1e-8,
                roof_clearance_checks=clearance_checks,roof_clearance_errors=clearance_errors,
                scope='all member pairs after bounding-box filtering, every declared contact, connectivity to base plates; no structural verification',
                ok=not(overlaps or gaps or unrooted or clearance_errors))
