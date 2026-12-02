"""Geometric bracing assemblies, with explicit faces and semantic connections."""
import copy
import math
import numpy as np
from portal_bim.core.joint_detail import box, prism

DEFAULTS = dict(bays=None, wall_bracing=True, roof_bracing=True, eave_struts=True,
                ridge_strut=True, fly_braces=True, bar_width_m=.04, bar_thickness_m=.008,
                gusset_thickness_m=.008, tube_diameter_m=.076, tube_wall_m=.003)


def settings(values, n_bays):
    if values is None: values={}
    if not isinstance(values,dict) or set(values)-set(DEFAULTS):
        raise ValueError('Unknown bracing configuration fields')
    out=DEFAULTS|copy.deepcopy(values)
    for key in ('wall_bracing','roof_bracing','eave_struts','ridge_strut','fly_braces'):
        if not isinstance(out[key],bool):raise ValueError(key+' must be boolean')
    for key,lo,hi in [('bar_width_m',.025,.06),('bar_thickness_m',.004,.012),
                      ('gusset_thickness_m',.006,.012),('tube_diameter_m',.06,.10),('tube_wall_m',.002,.006)]:
        v=out[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi:
            raise ValueError('Bracing parameter outside template range: '+key)
        out[key]=float(v)
    if out['bays'] is None:out['bays']=sorted({0,n_bays-1})
    bays=out['bays']
    if not isinstance(bays,list) or any(type(v) is not int or not 0<=v<n_bays for v in bays) or len(set(bays))!=len(bays):
        raise ValueError('bays must be distinct zero-based bay indices')
    out['bays']=sorted(bays)
    return out


def add_bracing(sample, config=None):
    if sample.get('joint_mode')!='refined':raise ValueError('Bracing requires refined joints')
    sample=copy.deepcopy(sample)
    if 'bracing' in sample:raise ValueError('Bracing already generated')
    p=sample['params'];layout=sample['layout'];xs=layout['frame_positions_m']
    cfg=settings(config,len(xs)-1);members={m['id']:m for m in sample['members']}
    groups=[];new=[];links=sample['connections']
    h=p['span']/2;e=p['eave_height'];s=p['roof_slope'];c=1/math.sqrt(1+s*s)
    dc,bc,wc,fc=[v/1000 for v in layout['sections']['main_column'][1:]]
    dr,br,wr,fr=[v/1000 for v in layout['sections']['rafter'][1:]]
    bw=cfg['bar_width_m'];bt=cfg['bar_thickness_m'];gt=cfg['gusset_thickness_m']
    radius=cfg['tube_diameter_m']/2
    def internal(q):return [float(q[0]),float(q[2]),float(q[1])]
    def add(mid,role,shapes,a,b,section,clips=None,**extra):
        m=dict(id=mid,role=role,type='plate' if role=='brace_gusset' else 'brace',section=section,
               start=internal(a),end=internal(b),primitives=shapes,frame_index=None,**extra)
        if clips:m['clips']=clips
        members[mid]=m;new.append(m);return mid
    def link(a,b):links.append(dict(a=a,b=b,kind='bracing_fitted_face'))
    def group(mid,kind,ids,**extra):groups.append(dict(id=mid,kind=kind,member_ids=ids,**extra))
    def extrusion(a,b,ref,kind='flat'):
        a=np.array(a,float);b=np.array(b,float);axis=b-a;depth=float(np.linalg.norm(axis));axis/=depth
        ref=np.array(ref,float);ref-=axis*np.dot(axis,ref);ref/=np.linalg.norm(ref)
        if kind=='tube':shape=dict(kind='CHS',radius=radius,wall=cfg['tube_wall_m'])
        elif kind=='angle':shape=dict(kind='polygon',polygon=[[-.025,-.025],[.025,-.025],[.025,-.020],[-.020,-.020],[-.020,.025],[-.025,.025]])
        else:shape=dict(kind='polygon',polygon=[[-bw/2,-bt/2],[bw/2,-bt/2],[bw/2,bt/2],[-bw/2,bt/2]])
        shape.update(origin=(a-axis*.2).tolist(),axis=axis.tolist(),ref=ref.tolist(),depth=depth+.4)
        return shape
    def clip(x0,x1,N=(0,0,1),n0=-100.,n1=100.):
        N=np.array(N,float);U=np.cross(N,[1.,0,0])
        return prism([[0,0],[x1-x0,0],[x1-x0,200],[0,200]],
                     (np.array([x0,0.,0.])-100*U+n0*N).tolist(),N.tolist(),[1,0,0],n1-n0)
    def tube(mid,a,b,ids):
        shape=extrusion(a,b,[0,1,0],'tube')
        add(mid,'eave_strut' if 'EAVE' in mid else 'ridge_strut',[shape],a,b,
            f'CHS{radius*2000:g}x{cfg["tube_wall_m"]*1000:g}',[clip(a[0],b[0])])
        for target in ids:link(mid,target)
        return mid

    # Two staggered flat tension bars; gussets meet the column web side faces.
    top=e-dr/(2*c)-sample['detail_rules']['haunch_depth_m']-.55
    bottom=.5
    if top-bottom<1.:raise ValueError('Insufficient clear height for wall bracing')
    for side,sign in (('L',-1),('R',1)):
        wall='left' if sign<0 else 'right'
        if cfg['eave_struts']:
            for bay,(xa,xb) in enumerate(zip(xs,xs[1:])):
                a=[xa+wc/2,sign*h,top+.25];b=[xb-wc/2,sign*h,top+.25]
                mid=tube(f'BS_EAVE_{side}_{bay:02}',a,b,[f'F{bay:02}_{side}_column',f'F{bay+1:02}_{side}_column'])
                members[mid].update(bay_index=bay,wall=wall)
        if cfg['wall_bracing']:
            for bay in cfg['bays']:
                for diag in (0,1):
                    y=sign*h+(2*diag-1)*.025
                    end_ids=[];points=[]
                    for end,frame in enumerate((bay,bay+1)):
                        inward=1 if end==0 else -1;x=xs[frame]
                        z=(bottom,top)[end if diag==0 else 1-end]
                        root=x+inward*wc/2;tip=x+inward*(bc/2+.18)
                        gid=f'BS_WG_{side}_{bay:02}_{diag}_{end}'
                        shape=box(min(root,tip),max(root,tip),y-gt/2,y+gt/2,z-.12,z+.12)
                        add(gid,'brace_gusset',[shape],[root,y,z],[tip,y,z],f'PL{gt*1000:g}',bay_index=bay,wall=wall)
                        link(gid,f'F{frame:02}_{side}_column');end_ids.append(gid);points.append([tip,y,z])
                    a,b=points;axis=np.array(b)-a
                    # In-plane width perpendicular to the diagonal.
                    ref=np.cross([0,1,0],axis)
                    mid=f'BS_WX_{side}_{bay:02}_{diag}'
                    add(mid,'wall_brace',[extrusion(a,b,ref)],a,b,f'FL{bw*1000:g}x{bt*1000:g}',
                        [clip(a[0],b[0])],bay_index=bay,wall=wall,crossing_connected=False)
                    for gid in end_ids:link(mid,gid)
                    group(mid,'wall_x_diagonal',[mid,*end_ids],bay_index=bay)

    # Roof bracing lies between rafter flanges, beyond the haunch zone.
    for side,sign in (('L',-1),('R',1)):
        N=np.array([0,sign*s,1.])*c;U=np.cross(N,[1.,0,0])
        outer=h-dc/2-sample['detail_rules']['haunch_length_m']-.35
        inner=.8
        if outer<=inner+.5:raise ValueError('Insufficient roof panel width')
        def point(x,y,offset=0.):return np.array([x,y,e+s*(h-abs(y))])+N*offset
        if cfg['roof_bracing']:
            for bay in cfg['bays']:
                for diag in (0,1):
                    offset=(2*diag-1)*.025;points=[];end_ids=[]
                    for end,frame in enumerate((bay,bay+1)):
                        inward=1 if end==0 else -1;x=xs[frame]
                        y=sign*(inner,outer)[end if diag==0 else 1-end]
                        root=x+inward*wr/2;tip=x+inward*(br/2+.18)
                        q=point(0,y,offset);z0=float(np.dot(q,N));u0=float(np.dot(q,U))
                        origin=np.array([min(root,tip),0.,0.])+U*(u0-.12)+N*(z0-gt/2)
                        shape=prism([[0,0],[abs(tip-root),0],[abs(tip-root),.24],[0,.24]],origin.tolist(),N.tolist(),[1,0,0],gt)
                        gid=f'BS_RG_{side}_{bay:02}_{diag}_{end}'
                        a=point(root,y,offset);b=point(tip,y,offset)
                        add(gid,'brace_gusset',[shape],a,b,f'PL{gt*1000:g}',bay_index=bay)
                        link(gid,f'F{frame:02}_{side}_rafter');end_ids.append(gid);points.append(b.tolist())
                    a,b=points;ref=np.cross(N,np.array(b)-a)
                    mid=f'BS_RX_{side}_{bay:02}_{diag}'
                    add(mid,'roof_brace',[extrusion(a,b,ref)],a,b,f'FL{bw*1000:g}x{bt*1000:g}',
                        [clip(a[0],b[0])],bay_index=bay,crossing_connected=False)
                    for gid in end_ids:link(mid,gid)
                    group(mid,'roof_x_diagonal',[mid,*end_ids],bay_index=bay)

        # Angle fly braces from lower flange edge to the underside of the
        # innermost purlin. Keep their route outside the roof X panel.
        if cfg['fly_braces']:
            for frame,x in enumerate(xs):
                inward=1 if frame<len(xs)-1 else -1;bay=frame if inward==1 else frame-1
                pm=members[f'P_{side}_00_{bay:02}'];shape=pm['primitives'][0]
                center=np.array(shape['origin'],float);d=shape['dimensions'][0]
                upper=float(np.dot(center,N)-d/2)
                roof_top=upper-cfg_value(sample,'purlin_roof_clearance_m')
                lower=roof_top-dr+fr/2
                u=float(np.dot(center,U))
                a=np.array([x+inward*br/2,0,0])+U*u+N*lower
                b=np.array([x+inward*.72,0,0])+U*u+N*upper
                x0,x1=(a[0],x+1.1) if inward==1 else (x-1.1,a[0])
                mid=f'BS_FLY_{side}_{frame:02}'
                add(mid,'fly_brace',[extrusion(a,b,U,'angle')],a,b,'L50x50x5',
                    [clip(x0,x1,N,n1=upper)],bay_index=bay)
                link(mid,pm['id']);link(mid,f'F{frame:02}_{side}_rafter')
                group(mid,'fly_brace',[mid,pm['id'],f'F{frame:02}_{side}_rafter'])

    if cfg['ridge_strut']:
        plates=[];bottoms=[]
        for frame,x in enumerate(xs):
            ep=members[f'F{frame:02}_L_apex_plate'];bottom=ep['primitives'][0]['origin'][2]
            pt=sample['detail_rules']['end_plate_thickness_m']
            y=.12
            top_outer=bottom-s*(y-pt)
            poly=[[-y,bottom-.3],[y,bottom-.3],[y,top_outer],[pt,bottom],[-pt,bottom],[-y,top_outer]]
            gid=f'BS_RIDGE_G_{frame:02}'
            add(gid,'brace_gusset',[prism(poly,[x-gt/2,0,0],[1,0,0],[0,1,0],gt)],
                [x,0,bottom-.3],[x,0,bottom],f'PL{gt*1000:g}')
            for side in ('L','R'):
                link(gid,f'F{frame:02}_{side}_apex_plate');link(gid,f'F{frame:02}_{side}_rafter')
            plates.append(gid);bottoms.append(bottom)
        for bay,(xa,xb) in enumerate(zip(xs,xs[1:])):
            tube(f'BS_RIDGE_{bay:02}',[xa+gt/2,0,bottoms[bay]-.18],
                 [xb-gt/2,0,bottoms[bay+1]-.18],[plates[bay],plates[bay+1]])
    sample['members'].extend(new)
    sample['bracing']=dict(schema_version='1.0',settings=cfg,groups=groups,
                           member_ids=[m['id'] for m in new],structural_design_verified=False,
                           connection_template='fitted welded faces; secondary bolts/weld beads omitted')
    sample['schema_version']='2.3'
    sample['detail_rules']['omissions']=[v for v in sample['detail_rules']['omissions'] if v!='longitudinal bracing']
    return sample


def cfg_value(sample,key):return sample['joint_settings'][key]


def validate_bracing(sample):
    """Rebuild the explicit contract to detect changed settings, roles or labels."""
    if 'bracing' not in sample:return True
    ids=set(sample['bracing']['member_ids']);base=copy.deepcopy(sample)
    original=base.pop('bracing')
    base['members']=[m for m in base['members'] if m['id'] not in ids]
    base['connections']=[v for v in base['connections'] if v['a'] not in ids and v['b'] not in ids]
    expected=add_bracing(base,original['settings'])
    if expected['bracing']!=original:raise ValueError('Bracing metadata differs from configured construction')
    def records(data):return [{k:v for k,v in m.items() if k!='ifc_guid'} for m in data['members'] if m['id'] in ids]
    if records(expected)!=records(sample):raise ValueError('Bracing members differ from configured construction')
    def edges(data):return sorted((v['a'],v['b'],v['kind']) for v in data['connections'] if v['a'] in ids or v['b'] in ids)
    if edges(expected)!=edges(sample):raise ValueError('Bracing connection graph differs from construction')
    return True


def view_member_ids(sample):
    members={m['id']:m for m in sample['members']};ids=set(sample['bracing']['member_ids'])
    supports={c[k] for c in sample['connections'] if c['a'] in ids or c['b'] in ids for k in ('a','b')}
    main={m['id'] for m in members.values() if m['role'] in ('main_column','rafter')}
    roof={i for i in ids|supports if members[i]['role'] not in ('wall_brace','main_column','eave_strut') and not members[i].get('wall')}
    # Retain the roof frame as context even when every optional brace is off.
    roof|={i for i in main if members[i]['role']=='rafter'}
    sides={wall:{m['id'] for m in members.values() if m.get('wall')==wall and m['id'] in ids} for wall in ('left','right')}
    # Main column IDs use L/R while wall metadata uses left/right.
    for wall,code in (('left','L'),('right','R')):
        sides[wall]|={m['id'] for m in members.values() if m['role']=='main_column' and f'_{code}_' in m['id']}
    return dict(axonometric=ids|supports|main,roof=roof,left=sides['left'],right=sides['right'])
