"""IFC-derived cropped joint views. Cropping is declared, never line retouching."""
import numpy as np

def export_joint_views(sample,folder,solids):
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    from portal_bim.drawing.draw_ifc import Solid,project_solids,view_metadata,_write_png,_write_svg,VIEW_CONFIG
    from portal_bim.core.generate_detailed import _save
    groups=sample['joint_groups'];members={m['id']:m for m in sample['members']}
    frame=sample['params']['n_bays']//2
    specs=[]
    g=next(g for g in groups if g['kind']=='roof_web_cleat' and g['id'].endswith(f'_{frame:02}') and '_L_' in g['id'])
    plate=members[g['id']];o=plate['primitives'][0]['origin']
    specs.append(('roof_purlin',g,[o[0],o[1],o[2]+.12],[.25,.30,.32]))
    g=next((g for g in groups if g['id']==f'J_F{frame:02}_L_eaves'),None)
    if g:
        ep=members[f'F{frame:02}_L_eaves_plate']['primitives'][0];o=ep['origin']
        specs.append(('eaves',g,[sample['layout']['frame_positions_m'][frame],o[1],o[2]+ep['depth']/2],[.38,.7,ep['depth']/2+.18]))
    g=next((g for g in groups if g['id']==f'J_F{frame:02}_ridge'),None)
    if g:
        ep=members[f'F{frame:02}_L_apex_plate']['primitives'][0];o=ep['origin']
        specs.append(('ridge',g,[sample['layout']['frame_positions_m'][frame],0.,o[2]+ep['depth']/2],[.38,.55,ep['depth']/2+.15]))
    g=next((g for g in groups if g['kind']=='gable_post_top' and abs(members[g['member_ids'][0]]['start'][2])<sample['params']['span']/2-1),next(g for g in groups if g['kind']=='gable_post_top'))
    post=members[g['member_ids'][0]];x,z,y=post['end']
    specs.append(('gable_top',g,[x,y,z+.13],[.6,.35,.48]))
    key='joint_detail';old=VIEW_CONFIG.get(key)
    target=folder/'joints';target.mkdir(exist_ok=True)
    catalog=[]
    try:
        for name,group,center,half in specs:
            # Show the closed purlin web and the outside of the front gable.
            direction={'roof_purlin':[1.,-1.,1.], 'gable_top':[-1.,1.,1.]}.get(name,[1.,1.,1.])
            back=np.array(direction);back/=np.linalg.norm(back)
            u=np.array([-back[1],back[0],0.]);u/=np.linalg.norm(u)
            v=np.cross(back,u)
            lo=np.array(center)-half;hi=np.array(center)+half
            crop=BRepPrimAPI_MakeBox(gp_Pnt(*map(float,lo)),gp_Pnt(*map(float,hi))).Shape()
            clipped=[]
            for s in solids:
                if s.member_id not in group['member_ids']:continue
                op=BRepAlgoAPI_Common(s.shape,crop);op.Build()
                if not op.IsDone():raise ValueError('Joint view clipping failed')
                props=GProp_GProps();brepgprop.VolumeProperties(op.Shape(),props)
                if props.Mass()>1e-10:clipped.append(Solid(s.member_id,s.ifc_guid,s.role,op.Shape()))
            VIEW_CONFIG[key]=dict(u=u.tolist(),v=v.tolist(),back=back.tolist(),page_y_sign=-1,filename=name,title=name+' - cropped IFC joint / template geometry')
            view=view_metadata(project_solids(clipped,key),key)
            _write_svg(view,target/(name+'.svg'));_write_png(view,target/(name+'.png'))
            record=dict(name=name,joint_id=group['id'],source_ifc='../model.ifc',selected_member_ids=group['member_ids'],
                        visible_member_ids=[s.member_id for s in clipped],clip_bounds_ifc_m=[*lo.tolist(),*hi.tolist()],
                        scope='Cropped IFC solids; boundary cuts are visualization cuts, not fabrication ends',view=view)
            _save(target/(name+'.json'),record);catalog.append(dict(name=name,joint_id=group['id']))
    finally:
        if old is None:VIEW_CONFIG.pop(key)
        else:VIEW_CONFIG[key]=old
    _save(target/'index.json',catalog)
