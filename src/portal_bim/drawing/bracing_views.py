"""Bracing-system views selected from the same IFC solids as the whole model."""
import numpy as np
from portal_bim.core.bracing import view_member_ids


def export_bracing_views(sample,folder,solids):
    from portal_bim.drawing.draw_ifc import project_solids,view_metadata,_write_png,_write_svg,VIEW_CONFIG
    from portal_bim.core.generate_detailed import _save
    target=folder/'bracing';target.mkdir(exist_ok=True)
    selections=view_member_ids(sample);records={}
    key='bracing_axonometric';old=VIEW_CONFIG.get(key)
    back=np.array([1.,1.,1.])/np.sqrt(3);u=np.array([-1.,1.,0.])/np.sqrt(2)
    VIEW_CONFIG[key]=dict(u=u.tolist(),v=np.cross(back,u).tolist(),back=back.tolist(),page_y_sign=-1,
                          filename=key,title='Bracing system - IFC selection with supporting members')
    try:
        for name,ids in selections.items():
            camera=key if name=='axonometric' else 'plan' if name=='roof' else 'side'
            view=view_metadata(project_solids([s for s in solids if s.member_id in ids],camera),camera)
            _write_svg(view,target/(name+'.svg'));_write_png(view,target/(name+'.png'))
            records[name]=dict(source_ifc='../model.ifc',included_member_ids=sorted(ids),view=view,
                               scope='IFC element selection: bracing and supporting members; not a separate geometry model')
    finally:
        if old is None:VIEW_CONFIG.pop(key)
        else:VIEW_CONFIG[key]=old
    _save(target/'views.json',records)
