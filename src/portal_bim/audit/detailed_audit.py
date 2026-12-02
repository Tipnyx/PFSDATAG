"""Checks for the explicit detailing schema; does not certify structural design."""
import json
import hashlib
import math
import time
from pathlib import Path
from collections import Counter

import numpy as np


def geometry_summary(solids,sample):
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepBndLib import brepbndlib
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCC.Core.TopAbs import TopAbs_SOLID
    from OCC.Core.TopExp import TopExp_Explorer
    records={}
    for s in solids:
        props=GProp_GProps();brepgprop.VolumeProperties(s.shape,props)
        bb=Bnd_Box();brepbndlib.Add(s.shape,bb)
        bounds=list(bb.Get())
        explorer=TopExp_Explorer(s.shape,TopAbs_SOLID);count=0
        while explorer.More(): count+=1;explorer.Next()
        records[s.member_id]=dict(volume_m3=props.Mass(),bounds_ifc_m=bounds,
                                  valid=bool(BRepCheck_Analyzer(s.shape).IsValid()),solid_count=count)
        if not records[s.member_id]['valid'] or props.Mass()<=1e-10 or count!=1:
            raise ValueError('Invalid/disconnected detailed solid: '+s.member_id)
    # Main members and connection plates must meet at faces rather than overlap.
    by_id={s.member_id:s for s in solids}
    overlaps=[]
    primary={m['id'] for m in sample['members'] if m['frame_index'] is not None}
    tested=0
    ids=sorted(primary)
    for i,a in enumerate(ids):
        for b in ids[i+1:]:
            ba=records[a]['bounds_ifc_m'];bb=records[b]['bounds_ifc_m']
            penetration=[min(ba[k+3],bb[k+3])-max(ba[k],bb[k]) for k in range(3)]
            if min(penetration)<1e-5: continue
            common=BRepAlgoAPI_Common(by_id[a].shape,by_id[b].shape).Shape()
            props=GProp_GProps();brepgprop.VolumeProperties(common,props)
            tested+=1
            if props.Mass()>1e-8: overlaps.append(dict(a=a,b=b,volume_m3=props.Mass()))
    if overlaps: raise ValueError('Primary assembly clashes: '+str(overlaps))
    result=dict(schema_version='1.0',parts=records,
                source_members_sha256=hashlib.sha256(json.dumps(sample['members'],sort_keys=True).encode()).hexdigest(),
                primary_boolean_pairs_tested=tested,
                primary_clashes=overlaps,check_scope='solid validity and primary assembly overlaps; not structural analysis')
    if sample.get('joint_mode')=='refined':
        from portal_bim.audit.joint_audit import joint_summary
        joints=joint_summary(solids,sample,records)
        result['joint_check']=joints
        if not joints['ok']:
            raise ValueError('Refined joint check failed: '+str({k:joints[k][:8] for k in ('overlaps','connection_gaps','unrooted_member_ids','roof_clearance_errors')}))
        result['check_scope']=joints['scope']
    return result


def audit_detailed_dataset(root,metadata,expected_count=None,ifc_rules=False,workers=1):
    import ifcopenshell
    import ifcopenshell.validate
    from ifcopenshell.util.element import get_psets,get_material,get_type
    from PIL import Image
    from portal_bim.audit.audit_dataset import AuditReport
    from portal_bim.audit.solid_audit import validate_solid_views
    started=time.perf_counter();root=Path(root)
    report=AuditReport(str(root),expected_count,ifc_rules,workers)
    if expected_count is not None and len(metadata)!=expected_count: report.add_error('sample_count','Wrong sample count')
    expected_dirs={f'sample_{s["sample_id"]:04d}' for s in metadata}
    if {p.name for p in root.glob('sample_*') if p.is_dir()}!=expected_dirs:
        report.add_error('sample_directories','Unexpected or missing sample directory')
    for sample in metadata:
        sid=sample['sample_id'];folder=root/f'sample_{sid:04d}'
        report.sample_count+=1;report.member_count+=len(sample['members'])
        try:
            def check(condition,message):
                if not condition: raise ValueError(message)
            check(sample.get('structure_mode')=='detailed','Mixed structure modes')
            check(json.loads((folder/'detail_model.json').read_text(encoding='utf-8'))==sample,'detail_model differs from metadata')
            members={m['id']:m for m in sample['members']}
            check(len(members)==len(sample['members']),'Duplicate part IDs')
            check(all(c['a'] in members and c['b'] in members for c in sample['connections']),'Dangling connection')
            if 'layout' in sample:
                from portal_bim.audit.layout_validation import validate_layout_sample
                validate_layout_sample(sample)
            if 'bracing' in sample:
                from portal_bim.core.bracing import validate_bracing
                validate_bracing(sample)
            frame_count=sample['params']['n_bays']+1
            roles=Counter(m['role'] for m in members.values())
            check(roles['main_column']==2*frame_count and roles['rafter']==2*frame_count,'Main frame count')
            check(roles['eaves_end_plate']==2*frame_count and roles['apex_end_plate']==2*frame_count,'End plate count')
            for message in validate_solid_views(folder,members,sample['show_hidden']): report.add_error('solid_views',message,sid)
            model=ifcopenshell.open(str(folder/'model.ifc'));report.ifc_count+=1
            products=model.by_type('IfcElement');report.ifc_product_count+=len(products)
            check({p.Tag:p.GlobalId for p in products}=={k:m['ifc_guid'] for k,m in members.items()},'IFC identity')
            for product in products:
                m=members[product.Tag]
                check(product.ObjectType==m['role'],'IFC role')
                check(get_material(product) is not None and get_type(product) is not None,'IFC material/type')
                check(get_psets(product)['Pset_PortalFrameMember']['MemberId']==m['id'],'IFC properties')
            actual_connections=Counter((c.RelatingElement.Tag,c.RelatedElement.Tag,c.Name) for c in model.by_type('IfcRelConnectsElements'))
            check(actual_connections==Counter((c['a'],c['b'],c['kind']) for c in sample['connections']),'IFC connection graph')
            logger=ifcopenshell.validate.json_logger()
            ifcopenshell.validate.validate(model,logger,express_rules=ifc_rules)
            check(not logger.statements,'IFC validation: '+str(logger.statements[:2]))
            geom=json.loads((folder/'geometry_check.json').read_text(encoding='utf-8'))
            check(geom['source_ifc_sha256']==hashlib.sha256((folder/'model.ifc').read_bytes()).hexdigest(),'Stale geometry report: IFC changed')
            check(geom['source_members_sha256']==hashlib.sha256(json.dumps(sample['members'],sort_keys=True).encode()).hexdigest(),'Stale geometry report: members changed')
            check(set(geom['parts'])==set(members),'Geometry check identity')
            check(not geom['primary_clashes'] and all(v['valid'] and v['solid_count']==1 and v['volume_m3']>0 for v in geom['parts'].values()),'Invalid geometry report')
            if sample.get('joint_mode')=='refined':
                jc=geom['joint_check']
                check(jc['ok'] and not jc['overlaps'] and not jc['connection_gaps'] and not jc['unrooted_member_ids'] and not jc['roof_clearance_errors'],'Invalid joint contact report')
                check(jc['source_connections_sha256']==hashlib.sha256(json.dumps(sample['connections'],sort_keys=True).encode()).hexdigest(),'Stale joint graph report')
                check(jc['source_settings_sha256']==hashlib.sha256(json.dumps(sample['joint_settings'],sort_keys=True).encode()).hexdigest(),'Stale joint settings report')
                expected_pairs={tuple(sorted((c['a'],c['b']))) for c in sample['connections']}
                check({(v['a'],v['b']) for v in jc['connection_distances']}==expected_pairs,'Missing joint distance checks')
                check(all(v['distance_m']<=jc['contact_tolerance_m'] for v in jc['connection_distances']),'Joint contact exceeds tolerance')
            files=[('plan',1200,900),('front_elevation',1200,900),('side_elevation',1200,900),('axonometric',1200,900),('single_frame/front_elevation',1200,900)]
            if 'bracing' in sample:
                from portal_bim.core.bracing import view_member_ids
                selected=json.loads((folder/'bracing/views.json').read_text(encoding='utf-8'))
                check(set(selected)==set(view_member_ids(sample)),'Missing bracing views')
                for name,ids in view_member_ids(sample).items():
                    record=selected[name]
                    check(set(record['included_member_ids'])==ids,'Bracing view selection')
                    check({v['member_id']:v['ifc_guid'] for v in record['view']['members']}=={i:members[i]['ifc_guid'] for i in ids},'Bracing view identity')
                    files.append(('bracing/'+name,1200,900))
            if sample.get('joint_mode')=='refined':
                catalog=json.loads((folder/'joints/index.json').read_text(encoding='utf-8'))
                check({'roof_purlin','gable_top'}<={v['name'] for v in catalog},'Missing joint closeups')
                for v in catalog:
                    files.append(('joints/'+v['name'],1200,900))
                    jview=json.loads((folder/'joints'/(v['name']+'.json')).read_text(encoding='utf-8'))
                    check(set(jview['selected_member_ids'])<=set(members),'Unknown closeup member')
                    check({m['member_id'] for m in jview['view']['members']}==set(jview['visible_member_ids']),'Joint view identity')
            if 'layout' in sample:
                for wall,index in (('front',0),('rear',sample['params']['n_bays'])):
                    files.append(('endwalls/'+wall,1200,900))
                    chosen=json.loads((folder/'endwalls'/(wall+'.json')).read_text(encoding='utf-8'))
                    expected_ids={m['id'] for m in members.values() if m['frame_index']==index or m['id'].startswith(f'G{index:02}_')}
                    check(set(chosen['included_member_ids'])==expected_ids,'End-wall selection')
                    check({m['member_id']:m['ifc_guid'] for m in chosen['view']['members']}=={i:members[i]['ifc_guid'] for i in expected_ids},'End-wall view identity')
            if sample['annotated']:
                files += [('annotated/'+s,2400,1800) for s in ('plan','front_elevation','side_elevation')]+[('single_frame/annotated',2400,1800)]
                sheets=json.loads((folder/'annotated/annotations.json').read_text(encoding='utf-8'))['sheets']
                for name,sheet in sheets.items():
                    check(set(sheet['included_member_ids'])==set(members),'Annotation selection')
                    expected=sample['params']|{'total_length':sample['params']['length_m'] if 'length_m' in sample['params'] else sample['params']['n_bays']*sample['params']['bay_spacing']}
                    if 'layout' in sample:
                        expected.update({f'bay_spacing_{i}':b-a for i,(a,b) in enumerate(zip(sample['layout']['frame_positions_m'],sample['layout']['frame_positions_m'][1:]))})
                        expected.update({f'transverse_spacing_{i}':b-a for i,(a,b) in enumerate(zip(sample['layout']['transverse_axes_m'],sample['layout']['transverse_axes_m'][1:]))})
                    for d in sheet['dimensions']:
                        check(math.isclose(d['value_m'],expected[d['source']],abs_tol=1e-7),'Annotation dimension value')
                        check(abs(float(d['displayed_text'])-d['value_m']*1000)<.00051,'Annotation dimension text')
            selection=json.loads((folder/'single_frame/view.json').read_text(encoding='utf-8'))
            correct={m['id'] for m in members.values() if m['frame_index']==selection['frame_index']}
            check(set(selection['included_member_ids'])==correct,'Single frame selection')
            check({m['member_id'] for m in selection['view']['members']}==correct,'Single frame projection identity')
            for stem,w,h in files:
                with Image.open(folder/(stem+'.png')) as im:
                    check(im.size==(w,h),'PNG size: '+stem);im.verify()
                check((folder/(stem+'.svg')).stat().st_size>100,'Missing SVG: '+stem)
                report.image_count+=1
        except (OSError,ValueError,KeyError,TypeError) as exc:
            report.add_error('detailed_model',str(exc),sid)
    report.elapsed_seconds=time.perf_counter()-started
    return report
