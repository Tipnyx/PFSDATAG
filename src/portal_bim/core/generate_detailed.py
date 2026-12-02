"""Detailed portal-frame generation and drawing orchestration."""
import copy
import json
import hashlib
import random
from pathlib import Path

from portal_bim.core.detailed_frame import build_detailed_frame,write_detailed_ifc


def _save(path,data):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def detailed_sheet(view,sample,single=False):
    from portal_bim.drawing.draw_annotations import build_sheet
    sheet=build_sheet(view,sample)
    for primitive in sheet['primitives']:
        if primitive['kind']!='text': continue
        value=primitive['text']
        if '门式刚架  /' in value:
            primitive['text']=('单榀门式刚架结构图' if single else value+'（构造模式）')
        elif '同类型同截面分组' in value:
            primitive['text']='构造模板数据；构件表仅列主刚架'+('。未进行承载力设计。' if single else '及屋面檩条。未进行承载力设计。')
        elif '尺寸单位' in value:
            primitive['text']='尺寸单位：mm；标高：m。跨度与高度为名义轴线尺寸，实体含加腋、端板及安装偏置。'
        elif '样本 ' in value and single:
            primitive['text']=f"样本 {sample['sample_id']:04d}    第 {sample['selected_frame_index']+1} 榀    仅显示所选主刚架及其节点板"
    sheet['scope']='single_frame' if single else 'whole_model'
    sheet['included_member_ids']=[m['id'] for m in sample['members']]
    return sheet


def export_detailed_views(sample,folder,annotate,show_hidden):
    import numpy as np
    from portal_bim.drawing.draw_ifc import load_solids,project_solids,view_metadata,_write_png,_write_svg,VIEW_CONFIG
    from portal_bim.drawing.draw_annotations import render_sheet,FILES
    from portal_bim.audit.detailed_audit import geometry_summary
    solids=load_solids(folder/'model.ifc')
    checked=geometry_summary(solids,sample)
    checked['source_ifc_sha256']=hashlib.sha256((folder/'model.ifc').read_bytes()).hexdigest()
    _save(folder/'geometry_check.json',checked)
    if 'bracing' in sample:
        from portal_bim.drawing.bracing_views import export_bracing_views
        export_bracing_views(sample,folder,solids)
    if sample.get('joint_mode')=='refined':
        from portal_bim.drawing.joint_views import export_joint_views
        export_joint_views(sample,folder,solids)
    views={}
    for name in ('plan','front','side'):
        print('  projecting '+name,flush=True)
        view=view_metadata(project_solids(solids,name),name,show_hidden=show_hidden)
        views[name]=view
        stem=FILES[name]
        _write_svg(view,folder/(stem+'.svg'));_write_png(view,folder/(stem+'.png'))
    _save(folder/'views.json',dict(schema_version='1.0',source_ifc='model.ifc',engine='OpenCASCADE HLRBRep',views=views))
    if 'layout' in sample:
        # Separate end-wall selections make offset/multiple openings inspectable;
        # the opposite wall must not obscure the selected wall's aperture.
        target=folder/'endwalls';target.mkdir(exist_ok=True)
        for wall,index in (('front',0),('rear',sample['params']['n_bays'])):
            ids={m['id'] for m in sample['members'] if m['frame_index']==index or m['id'].startswith(f'G{index:02}_')}
            view=view_metadata(project_solids([s for s in solids if s.member_id in ids],'front'),'front',show_hidden=show_hidden)
            _write_svg(view,target/(wall+'.svg'));_write_png(view,target/(wall+'.png'))
            _save(target/(wall+'.json'),dict(wall=wall,source_ifc='../model.ifc',frame_index=index,included_member_ids=sorted(ids),
                                           coordinate_note='Both end walls use the same transverse coordinate direction',view=view))
    if annotate:
        sheets={}
        for name,view in views.items():
            sheet=detailed_sheet(view,sample)
            render_sheet(sheet,folder/'annotated'/FILES[name])
            sheets[name]=sheet
        _save(folder/'annotated/annotations.json',dict(schema_version='2.0',sample_id=sample['sample_id'],sheets=sheets))
    # This is element selection before HLR, not deletion of unwanted image lines.
    frame=sample['params']['n_bays']//2
    selected=[m for m in sample['members'] if m['frame_index']==frame]
    ids={m['id'] for m in selected}
    frame_view=view_metadata(project_solids([s for s in solids if s.member_id in ids],'front'),'front',show_hidden=show_hidden)
    target=folder/'single_frame';target.mkdir(exist_ok=True)
    _write_svg(frame_view,target/'front_elevation.svg');_write_png(frame_view,target/'front_elevation.png')
    _save(target/'view.json',dict(source_ifc='../model.ifc',frame_index=frame,included_member_ids=sorted(ids),view=frame_view))
    if annotate:
        local=copy.deepcopy(sample);local['members']=selected;local['selected_frame_index']=frame
        sheet=detailed_sheet(frame_view,local,single=True)
        render_sheet(sheet,target/'annotated')
        _save(target/'annotations.json',sheet)
    # Isometric HLR uses the same solids, useful for inspecting installed offsets.
    u=np.array([-1.,1.,0.])/np.sqrt(2)
    back=np.array([1.,1.,1.])/np.sqrt(3)
    v=np.cross(back,u)
    key='axonometric'
    old=VIEW_CONFIG.get(key)
    VIEW_CONFIG[key]=dict(u=u.tolist(),v=v.tolist(),back=back.tolist(),page_y_sign=-1,
                          filename=key,title='Detailed portal frame - axonometric')
    try:
        view=view_metadata(project_solids(solids,key),key)
        _write_svg(view,folder/'axonometric.svg');_write_png(view,folder/'axonometric.png')
    finally:
        if old is None: VIEW_CONFIG.pop(key)
        else: VIEW_CONFIG[key]=old


def generate_detailed_dataset(n,out_dir,seed=None,*,annotate=False,show_hidden=False,layout_config=None,layout_preset=None,joint_mode="simple",joint_config=None, bracing_mode="none", bracing_config=None):
    if bracing_mode not in ('none','standard') or bracing_config is not None and bracing_mode!='standard':
        raise ValueError('Invalid bracing mode/configuration')
    if bracing_mode=='standard' and joint_mode!='refined':raise ValueError('Bracing requires refined joints')
    from portal_bim.core.generator import generate_params
    from portal_bim.drawing.draw_ifc import _require_occ
    _require_occ()
    if annotate:
        from portal_bim.drawing.draw_annotations import _font
        _font()
    if n<1: raise ValueError('n must be at least 1')
    if layout_preset not in (None,'varied') or layout_preset is not None and layout_config is not None:
        raise ValueError('Choose either a layout config or the varied preset')
    if joint_mode not in ('simple','refined') or joint_config is not None and joint_mode!='refined':
        raise ValueError('Invalid joint mode/configuration')
    if joint_mode=='refined':
        from portal_bim.core.joint_detail import settings
        joint_config=settings(joint_config)
    configured=layout_config is not None or layout_preset is not None or joint_mode=='refined'
    if joint_mode=='refined' and layout_config is None and layout_preset is None:layout_config={}
    root=Path(out_dir)
    if configured and root.exists() and any(root.iterdir()):
        raise ValueError('Configured layouts require a new empty output directory')
    if (root/'metadata.json').exists():
        old=json.loads((root/'metadata.json').read_text(encoding='utf-8'))
        if any(m.get('structure_mode')!='detailed' or m.get('annotated')!=annotate or m.get('show_hidden')!=show_hidden or ('layout' in m)!=configured or m.get('joint_mode','simple')!=joint_mode for m in old):
            raise ValueError('Dataset configuration differs; use a new output directory')
    if seed is not None: random.seed(seed)
    # Resolve every requested layout before creating any output files.
    configs=layout_config if isinstance(layout_config,list) else [layout_config]
    if not configs:raise ValueError('Empty layout list')
    prepared=[]
    for index in range(n):
        params=generate_params()
        if not configured:
            prepared.append(build_detailed_frame(params))
        else:
            from portal_bim.core.layout_frame import build_layout_frame
            if layout_preset is not None:
                from portal_bim.core.layout_config import sample_layout
                config=sample_layout(params)
            else:config=configs[index % len(configs)]
            data=build_layout_frame(params,config)
            if joint_mode=='refined':
                from portal_bim.core.joint_detail import refine_joints
                data=refine_joints(data,joint_config)
            if bracing_mode=="standard":
                from portal_bim.core.bracing import add_bracing
                data=add_bracing(data,bracing_config)
            prepared.append(data)
    root.mkdir(parents=True,exist_ok=True)
    samples=[]
    for index,sample in enumerate(prepared):
        folder=root/f'sample_{index:04d}';folder.mkdir(exist_ok=True)
        sample.update(sample_id=index,drawing_mode='solid',annotated=annotate,show_hidden=show_hidden)
        print(f'Detailed sample {index+1}/{n}: {len(sample["members"])} parts',flush=True)
        write_detailed_ifc(sample,folder/'model.ifc')
        _save(folder/'detail_model.json',sample)
        export_detailed_views(sample,folder,annotate,show_hidden)
        samples.append(sample)
    _save(root/'metadata.json',samples)
    print(f'Detailed dataset complete: {root.resolve()}',flush=True)
    return samples
