"""Refined, explicit fabrication-geometry templates, NOT connection design."""
import copy
import math
import numpy as np

DEFAULTS=dict(purlin_roof_clearance_m=.012,secondary_butt_gap_m=.006,cleat_thickness_m=.008,
              cleat_length_m=.12,wall_web_clearance_m=.030,gable_cap_thickness_m=.008,
              gable_bearing_gap_m=.010,stiffener_thickness_m=.008,bolt_diameter_m=.020,
              hole_clearance_m=.002,main_bolts=True,column_stiffeners=True)

def settings(values=None):
    values={} if values is None else values
    if not isinstance(values,dict) or set(values)-set(DEFAULTS):raise ValueError('Unknown joint configuration fields')
    out=DEFAULTS|values
    ranges={'purlin_roof_clearance_m':(.006,.03),'secondary_butt_gap_m':(.004,.02),
            'cleat_thickness_m':(.004,.012),'cleat_length_m':(.08,.16),'wall_web_clearance_m':(.020,.06),
            'gable_cap_thickness_m':(.006,.015),'gable_bearing_gap_m':(.005,.025),
            'stiffener_thickness_m':(.006,.015),'bolt_diameter_m':(.012,.024),'hole_clearance_m':(.001,.004)}
    for key,(lo,hi) in ranges.items():
        v=out[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Joint parameter outside template range: '+key)
        out[key]=float(v)
    for key in ('main_bolts','column_stiffeners'):
        if not isinstance(out[key],bool):raise ValueError(key+' must be boolean')
    return out

def prism(poly,origin,axis,ref,depth):
    return dict(kind='polygon',polygon=poly,origin=list(origin),axis=list(axis),ref=list(ref),depth=float(depth))

def box(x0,x1,y0,y1,z0,z1):
    if min(x1-x0,y1-y0,z1-z0)<=0:raise ValueError('Invalid joint plate bounds')
    return prism([[0,0],[x1-x0,0],[x1-x0,y1-y0],[0,y1-y0]],[x0,y0,z0],[0,0,1],[1,0,0],z1-z0)

def plate_local(origin,u,v,normal,width,height,thickness):
    return prism([[-width/2,0],[width/2,0],[width/2,height],[-width/2,height]],origin,normal,u,thickness)

def refine_joints(sample,config=None):
    if 'layout' not in sample:raise ValueError('Refined joints require a resolved layout')
    sample=copy.deepcopy(sample);cfg=settings(config);p=sample['params'];layout=sample['layout']
    members={m['id']:m for m in sample['members']};connections=sample['connections']
    new=[];removed=set();joint_groups=[]
    xs=layout['frame_positions_m'];h=p['span']/2;e=p['eave_height'];slope=p['roof_slope'];cos=1/math.sqrt(1+slope*slope)
    def dims(role):return [v/1000 for v in layout['sections'][role][1:]]
    dc,bc,wc,fc=dims('main_column');dr,br,wr,fr=dims('rafter')
    def add(id,role,shapes,frame=None,**extra):
        m=dict(id=id,role=role,type='fastener' if role=='bolt' else 'plate',section=extra.pop('section','PLATE'),
               start=list(shapes[0]['origin']),end=list(shapes[0]['origin']),primitives=shapes,frame_index=frame,**extra)
        # Nominal coordinates use (length,height,transverse), unlike primitives.
        m['start']=[m['start'][0],m['start'][2],m['start'][1]];m['end']=list(m['start'])
        members[id]=m;new.append(m);return m
    def link(a,b,kind):connections.append(dict(a=a,b=b,kind=kind))
    def group(id,kind,ids):joint_groups.append(dict(id=id,kind=kind,member_ids=list(dict.fromkeys(ids))))
    t=cfg['cleat_thickness_m'];length=min(cfg['cleat_length_m'],bc-.02,br-.02)
    gap=cfg['secondary_butt_gap_m']/2

    # C webs face their thin cleats; roof openings face upslope symmetrically.
    for role in ('roof_purlin','wall_girt'):
        d,b,lip,wall_t=dims(role)
        for m in list(members.values()):
            if m['role']!=role:continue
            _,side,row,bay=m['id'].split('_');bay=int(bay);sign=-1 if side=='L' else 1
            x0=xs[bay]+gap;x1=xs[bay+1]-gap
            if role=='roof_purlin':
                original=np.array(m['primitives'][0]['origin']);roof_n=np.array([0.,sign*slope,1.])*cos
                roof=original-roof_n*(.05+d/2);roof[0]=0
                # The old fixed 300 mm edge inset can put a cleat over a deep
                # column instead of the rafter. Reserve the whole C/cleat width.
                inset=dc/2+sample['detail_rules']['end_plate_thickness_m']+(b/2+t)*cos+(cfg['purlin_roof_clearance_m']+d/2)*slope*cos+.020
                roof[1]=sign*min(abs(roof[1]),h-inset)
                roof[2]=e+slope*(h-abs(roof[1]))+dr/(2*cos)
                ref=np.array([0.,-sign, slope])*cos
                axis=np.array([-sign,0.,0.]);normal=roof_n
                center=roof+normal*(cfg['purlin_roof_clearance_m']+d/2)
                m['roof_reference_ifc_m']=roof.tolist()
            else:
                ref=np.array([0.,sign,0.]);axis=np.array([sign,0.,0.]);normal=np.array([0.,0.,1.])
                center=np.array([0.,sign*(h+dc/2+cfg['wall_web_clearance_m']+b/2),m['start'][1]])
            origin=center.copy();origin[0]=x0 if axis[0]>0 else x1
            m['primitives'][0].update(origin=origin.tolist(),axis=axis.tolist(),ref=ref.tolist(),depth=x1-x0)
            m['start']=[x0,float(center[2]),float(center[1])];m['end']=[x1,float(center[2]),float(center[1])]
            for frame in (bay,bay+1):
                cid=f'{"PC" if role=="roof_purlin" else "WC"}_{side}_{row}_{frame:02}'
                cleat=members[cid];x=xs[frame]
                if role=='roof_purlin':
                    # Plate lies in longitudinal/normal plane on the OUTSIDE of
                    # the closed C web; its lower edge touches the roof flange.
                    start=roof-ref*(b/2+t);start[0]=x
                    height=cfg['purlin_roof_clearance_m']+.72*d
                    # Extrude toward the C web. axis x ref must be normal.
                    u=np.cross(normal,ref)
                    cleat['primitives']=[plate_local(start.tolist(),u.tolist(),normal.tolist(),ref.tolist(),length,height,t)]
                    support=f'F{frame:02}_{side}_rafter'
                else:
                    web=center[1]-sign*b/2;col=sign*(h+dc/2);z=center[2]
                    ya,yb=sorted([web-sign*t,web]);sa,sb=sorted([col,web-sign*t])
                    cleat['primitives']=[box(x-length/2,x+length/2,ya,yb,z-.32*d,z+.32*d),
                                          box(x-length/2,x+length/2,sa,sb,z-t/2,z+t/2)]
                    support=f'F{frame:02}_{side}_column'
                cleat['section']=f'PL{t*1000:g}';cleat['connection_model']='web_cleat_without_fastener_geometry'
                origin=cleat['primitives'][0]['origin'];cleat['start']=[origin[0],origin[2],origin[1]];cleat['end']=list(cleat['start'])
                gid=cid
                existing=next((g for g in joint_groups if g['id']==gid),None)
                if existing:existing['member_ids'].append(m['id'])
                else:group(gid,'roof_web_cleat' if role=='roof_purlin' else 'wall_web_cleat',[cleat['id'],support,m['id']])

    # Optional column stiffeners are fitted between the I-section web/flanges.
    if cfg['column_stiffeners']:
        st=cfg['stiffener_thickness_m']
        for i,x in enumerate(xs):
            for side,sign in (('L',-1),('R',1)):
                col=members[f'F{i:02}_{side}_column'];ep=members[f'F{i:02}_{side}_eaves_plate']
                z0=ep['primitives'][0]['origin'][2];z1=z0+ep['primitives'][0]['depth']
                ys=[z0+fr/(2*cos),min(z1-fr/(2*cos),col['primitives'][0]['depth']-.02)]
                ids=[col['id'],ep['id'],f'F{i:02}_{side}_rafter']
                for level,z in enumerate(ys):
                    for hand in (-1,1):
                        xa,xb=sorted([x+hand*wc/2,x+hand*bc/2])
                        mid=f'F{i:02}_{side}_stiff_{level}_{hand+1}'
                        m=add(mid,'column_stiffener',[box(xa,xb,sign*h-dc/2+fc,sign*h+dc/2-fc,z-st/2,z+st/2)],i,section=f'PL{st*1000:g}')
                        link(mid,col['id'],'fitted_stiffener');ids.append(mid)
                group(f'J_F{i:02}_{side}_eaves','eaves_end_plate',ids)

    # Main joint bolts have shanks, hexagonal heads/nuts and actual clearance
    # holes. All geometry is a configurable template, not a bolt design check.
    def circle(center,axis,radius,depth):
        return dict(kind='circle',radius=radius,origin=list(center),axis=list(axis),ref=[1.,0.,0.],depth=float(depth))
    def bolt(id,x,z,start_y,end_y,sign,targets,frame):
        diameter=cfg['bolt_diameter_m'];axis=[0.,float(sign),0.];head=.65*diameter;nut=.8*diameter
        radius=diameter*.87
        poly=[[radius*math.cos(k*math.pi/3),radius*math.sin(k*math.pi/3)] for k in range(6)]
        shank=abs(end_y-start_y)+nut+.2*diameter
        shapes=[circle([x,start_y,z],axis,diameter/2,shank),
                prism(poly,[x,start_y-sign*head,z],axis,[1,0,0],head),
                prism(poly,[x,end_y,z],axis,[1,0,0],nut)]
        m=add(id,'bolt',shapes,frame,section=f'M{diameter*1000:g}',nominal_diameter_m=diameter,nominal_length_m=shank)
        hole=circle([x,start_y-sign*.001,z],axis,(diameter+cfg['hole_clearance_m'])/2,abs(end_y-start_y)+.002)
        for target in targets:
            target.setdefault('cuts',[]).append(copy.deepcopy(hole));link(id,target['id'],'bolt_bearing_face')
        return m['id']
    if cfg['main_bolts']:
        if min(bc,br)/4<=wr/2+cfg['bolt_diameter_m']*1.1:raise ValueError('Flange too narrow for main bolt template')
        for i,x in enumerate(xs):
            for side,sign in (('L',-1),('R',1)):
                ep=members[f'F{i:02}_{side}_eaves_plate'];col=members[f'F{i:02}_{side}_column']
                face=sign*(h-dc/2);end=face-sign*sample['detail_rules']['end_plate_thickness_m']
                shape=ep['primitives'][0];bottom=shape['origin'][2];top=bottom+shape['depth'];margin=max(.065,cfg['bolt_diameter_m']*3)
                g=next((g for g in joint_groups if g['id']==f'J_F{i:02}_{side}_eaves'),None)
                if g is None:
                    group(f'J_F{i:02}_{side}_eaves','eaves_end_plate',[ep['id'],col['id'],f'F{i:02}_{side}_rafter'])
                    g=joint_groups[-1]
                for row,z in enumerate((bottom+margin,top-margin)):
                    for hand in (-1,1):g['member_ids'].append(bolt(f'F{i:02}_{side}_bolt_{row}_{hand+1}',x+hand*min(bc,br)/4,z,end,face+sign*fc,sign,[ep,col],i))
            left=members[f'F{i:02}_L_apex_plate'];right=members[f'F{i:02}_R_apex_plate']
            shape=left['primitives'][0];bottom=shape['origin'][2];top=bottom+shape['depth'];pt=sample['detail_rules']['end_plate_thickness_m']
            margin=max(.065,cfg['bolt_diameter_m']*3)
            if top-bottom<=2*margin+2*cfg['bolt_diameter_m']:raise ValueError('Ridge plate too shallow for bolt rows')
            ids=[left['id'],right['id'],f'F{i:02}_L_rafter',f'F{i:02}_R_rafter']
            for row,z in enumerate((bottom+margin,top-margin)):
                for hand in (-1,1):ids.append(bolt(f'F{i:02}_ridge_bolt_{row}_{hand+1}',x+hand*br/4,z,-pt,pt,1,[left,right],i))
            group(f'J_F{i:02}_ridge','ridge_end_plate',ids)

    def underside(z):
        z=math.copysign(max(abs(z),sample['detail_rules']['end_plate_thickness_m']),z)
        end=h-dc/2-sample['detail_rules']['end_plate_thickness_m'];tip=h-dc/2-sample['detail_rules']['haunch_length_m']
        taper=max(0.,(abs(z)-tip)/(end-tip))
        return e+slope*(h-abs(z))-dr/(2*cos)-sample['detail_rules']['haunch_depth_m']*taper

    # Post caps and thin fitted bearing plates replace the previous solid block.
    cap_t=cfg['gable_cap_thickness_m']
    for post in list(members.values()):
        if post['role'] not in ('gable_post','door_jamb'):continue
        wall=post['wall'];i=0 if wall=='front' else len(xs)-1;out=-1 if wall=='front' else 1;x=xs[i]
        gx,_,z=post['start'];d,b,th=post['primitives'][0]['dimensions'];tie=members[post['id']+'_tie'];base=members[post['id']+'_base']
        boundary=math.isclose(abs(z),h,abs_tol=1e-7);side='L' if z<0 else 'R'
        if boundary:
            col=members[f'F{i:02}_{side}_column'];post_top=col['primitives'][0]['depth']
            xa=x+out*(wc/2);xb=gx+out*(b/2+.01)
            # Cover the column flange tops and RHS rim with one common cap.
            tie['primitives']=[box(min(xa,xb),max(xa,xb),z-max(dc,d)/2,z+max(dc,d)/2,post_top,post_top+cap_t)]
            support=col['id']
            # Adjacent corner posts share a single base plate; the former two
            # overlapping plates are not retained as coincident steel solids.
            main_base=members[f'F{i:02}_{side}_base'];shape=main_base['primitives'][0];oldbase=base['primitives'][0]
            ax=shape['origin'][0];bx=ax+shape['polygon'][1][0];cx=oldbase['origin'][0];dx=cx+oldbase['polygon'][1][0]
            ay=shape['origin'][1];by=ay+shape['polygon'][2][1];cy=oldbase['origin'][1];dy=cy+oldbase['polygon'][2][1]
            main_base['primitives']=[box(min(ax,cx),max(bx,dx),min(ay,cy),max(by,dy),-.02,0.)]
            main_base['shared_corner_post_id']=post['id'];removed.add(base['id']);link(post['id'],main_base['id'],'shared_corner_base')
        else:
            za=z-min(.08,d/2-.01);zb=z+min(.08,d/2-.01)
            if za<=-h+dc/2+.012 or zb>=h-dc/2-.012:raise ValueError('Gable post too close to knee for bearing-plate template')
            # The low horizontal cap supports a fitted plate whose upper edge
            # follows the rafter underside, including a haunch/ridge kink.
            knots=[za,zb]
            tip=h-dc/2-sample['detail_rules']['haunch_length_m']
            pt=sample['detail_rules']['end_plate_thickness_m']
            knots+= [v for v in (-tip,-pt,0.,pt,tip) if za<v<zb];knots=sorted(knots)
            lower=min(underside(v) for v in [z-d/2,z+d/2,*knots])-cfg['gable_bearing_gap_m']
            post_top=lower-cap_t
            xa=x+out*(br/2-.025);xb=gx+out*b/2
            poly=[[za,lower],[zb,lower]]+[[v,underside(v)] for v in reversed(knots)]
            wedge=prism(poly,[min(xa,xb),0,0],[1,0,0],[0,1,0],abs(xb-xa))
            cap=box(gx-b/2-.01,gx+b/2+.01,z-d/2-.01,z+d/2+.01,post_top,lower)
            tie['primitives']=[cap,wedge];support=f'F{i:02}_{side}_rafter'
            # A centreline ridge post bears on both lower flanges.
            if za<0<zb:
                for s in ('L','R'):
                    link(tie['id'],f'F{i:02}_{s}_rafter','gable_roof_tie')
                    link(tie['id'],f'F{i:02}_{s}_apex_plate','gable_roof_tie')
        post['end'][1]=post_top;post['primitives'][0]['depth']=post_top
        tie['section']='CAP+FITTED_PLATE';tie['connection_model']='bearing_geometry_template_without_uplift_design'
        tie['start']=[gx,post_top,z];tie['end']=[x,post_top+cap_t,z]
        group(post['id']+'_joint','gable_post_top',[post['id'],tie['id'],support])
    connections=[c for c in connections if c['a'] not in removed and c['b'] not in removed]
    # Correct the support choice at the ridge to cover both beams exactly once.
    unique={(c['a'],c['b'],c['kind']):c for c in connections}
    sample['connections']=list(unique.values());sample['members']=[m for m in members.values() if m['id'] not in removed]
    sample['schema_version']='2.2';sample['joint_mode']='refined';sample['joint_settings']=cfg;sample['joint_groups']=joint_groups
    sample['detail_rules']['secondary_seat_height_m']=cfg['purlin_roof_clearance_m']
    sample['detail_rules']['joint_template']='fitted_connections_v2'
    sample['detail_rules']['omissions']=['secondary connection bolts','weld beads','threads','anchors and foundations','longitudinal bracing','cladding','structural load checks']
    sample['detail_rules']['structural_design_verified']=False
    return sample
