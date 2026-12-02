"""Configurable single-span portal layouts; no new structural system implied."""
import copy
import math
import numpy as np
from portal_bim.core.layout_config import resolve_layout


def build_layout_frame(params, config):
    from portal_bim.core.detailed_frame import build_detailed_frame
    p,layout=resolve_layout(params,config)
    sample=build_detailed_frame(p)
    xs=layout['frame_positions_m']; h=p.span/2;e=p.eave_height;slope=p.roof_slope
    cos=1/math.sqrt(1+slope*slope)
    sections=layout['sections']; rules=sample['detail_rules']
    parts=[];connections=[]
    for m in sample['members']:
        if m['frame_index'] is None:continue
        m=copy.deepcopy(m);i=m['frame_index'];delta=xs[i]-i*p.bay_spacing
        m['start'][0]+=delta;m['end'][0]+=delta
        for shape in m['primitives']:shape['origin'][0]+=delta
        parts.append(m)
    ids={m['id'] for m in parts}
    connections=[c for c in sample['connections'] if c['a'] in ids and c['b'] in ids]
    def dims(role):return [v/1000 for v in sections[role][1:]]
    dc,bc,wc,fc=dims('main_column');dr,br,wr,fr=dims('rafter')
    dp,bp,lp,tp=dims('roof_purlin')
    def profile(kind,ds,origin,axis,ref,depth):
        if depth<=0:raise ValueError('Nonpositive layout extrusion')
        return dict(kind=kind,dimensions=ds,origin=origin,axis=axis,ref=ref,depth=depth)
    def yz(poly,x,width):
        return dict(kind='polygon',polygon=poly,origin=[x-width/2,0.,0.],axis=[1.,0.,0.],ref=[0.,1.,0.],depth=width)
    def box(x0,x1,y0,y1,z0,z1):
        return dict(kind='polygon',polygon=[[0.,0.],[x1-x0,0.],[x1-x0,y1-y0],[0.,y1-y0]],origin=[x0,y0,z0],axis=[0.,0.,1.],ref=[1.,0.,0.],depth=z1-z0)
    def part(id,role,type,section,start,end,shapes,**extra):
        parts.append(dict(id=id,role=role,type=type,section=section,start=start,end=end,primitives=shapes,frame_index=None,**extra));return id
    def connect(a,b,kind):connections.append(dict(a=a,b=b,kind=kind))
    count=rules['roof_rows_per_slope']
    # Retain the existing roof/purlin and seat construction, change bay positions.
    for sign in (-1,1):
        side='L' if sign<0 else 'R';normal=np.array([0.,sign*slope,1.])*cos;ref=np.array([0.,1.,-sign*slope])*cos
        for row,zabs in enumerate(np.linspace(.3,h-.3,count)):
            z=sign*float(zabs);roof=np.array([0.,z,e+slope*(h-zabs)+dr/(2*cos)])
            center=roof+normal*(.05+dp/2)
            for bay,(xa,xb) in enumerate(zip(xs,xs[1:])):
                x0=xa+.01;x1=xb-.01
                mid=part(f'P_{side}_{row:02}_{bay:02}','roof_purlin','purlin',sections['roof_purlin'][0],
                         [x0,float(center[2]),float(center[1])],[x1,float(center[2]),float(center[1])],
                         [profile('C',[dp,bp,lp,tp],[x0,float(center[1]),float(center[2])],[1.,0.,0.],ref.tolist(),x1-x0)])
                for frame in (bay,bay+1):connect(mid,f'PC_{side}_{row:02}_{frame:02}','purlin_seat')
            for frame,x in enumerate(xs):
                cc=roof+normal*.025
                poly=[(cc+ref*a+normal*b)[1:].tolist() for a,b in [(-.03,-.025),(.03,-.025),(.03,.025),(-.03,.025)]]
                pid=part(f'PC_{side}_{row:02}_{frame:02}','purlin_cleat','plate','SEAT',
                         [x,float(roof[2]),z],[x,float(roof[2]+normal[2]*.05),float(roof[1]+normal[1]*.05)],[yz(poly,x,.08)])
                connect(pid,f'F{frame:02}_{side}_rafter','rafter_seat')
    dw,bw,lw,tw=dims('wall_girt')
    for sign,wall in ((-1,'left'),(1,'right')):
        side='L' if sign<0 else 'R';trans=sign*(h+dc/2+bw/2+.04)
        for row,height in enumerate(layout['wall_girt_levels_m'][wall]):
            for bay,(xa,xb) in enumerate(zip(xs,xs[1:])):
                x0=xa+.01;x1=xb-.01
                mid=part(f'W_{side}_{row:02}_{bay:02}','wall_girt','purlin',sections['wall_girt'][0],
                         [x0,height,trans],[x1,height,trans],[profile('C',[dw,bw,lw,tw],[x0,trans,height],[1.,0.,0.],[0.,1.,0.],x1-x0)],wall=wall)
                for frame in (bay,bay+1):connect(mid,f'WC_{side}_{row:02}_{frame:02}','wall_rail_seat')
            for frame,x in enumerate(xs):
                y0,y1=sorted([sign*(h+dc/2),trans-sign*bw/2])
                pid=part(f'WC_{side}_{row:02}_{frame:02}','wall_cleat','plate','PL8',[x,height,y0],[x,height,y1],
                         [box(x-.04,x+.04,y0,y1,height-.004,height+.004)])
                connect(pid,f'F{frame:02}_{side}_column','column_wall_seat')

    def underside(z):
        if abs(z)>=h-dc/2:return e+slope*dc/2+dr/(2*cos)
        end=h-dc/2-rules['end_plate_thickness_m'];tip=h-dc/2-rules['haunch_length_m']
        taper=max(0.,(abs(z)-tip)/(end-tip))
        return e+slope*(h-abs(z))-dr/(2*cos)-rules['haunch_depth_m']*taper

    for frame,wall,outward in ((0,'front',-1),(len(xs)-1,'rear',1)):
        x=xs[frame];doors=[v for v in layout['doors'] if v['wall']==wall]
        post_z=layout['gable_posts_m'][wall]
        # All post webs share a wall plane; offset clears the widest post section.
        max_depth=max(dims('gable_post')[1],dims('door_jamb')[1])
        gx=x+outward*(max(bc,br)/2+.04+max_depth/2)
        post_meta=[]
        for index,z in enumerate(post_z):
            door_ids=[v['id'] for v in doors if any(math.isclose(z,v[k],abs_tol=1e-7) for k in ('left_m','right_m'))]
            role='door_jamb' if door_ids else 'gable_post';d,b,t=dims(role);half=d/2
            top=min(underside(z-half),underside(z+half))-.012
            mid=part(f'G{frame:02}_post_{index:02}',role,'column',sections[role][0],[gx,0.,z],[gx,top,z],
                     [profile('RHS',[d,b,t],[gx,z,0.],[0.,0.,1.],[1.,0.,0.],top)],wall=wall,door_ids=door_ids)
            post_meta.append((mid,half,top))
            bid=part(mid+'_base','base_plate','plate','PL20',[gx,-.02,z],[gx,0.,z],
                     [box(gx-b/2-.08,gx+b/2+.08,z-half-.08,z+half+.08,-.02,0.)])
            connect(mid,bid,'gable_base')
            side='L' if z<0 else 'R';xa=x+outward*(bc/2-.02 if abs(z)>=h-dc/2 else br/2-.02);xb=gx+outward*b*.4
            za,zb=z-half*.8,z+half*.8
            poly=[[za,top],[zb,top],[zb,underside(zb)+.008],[za,underside(za)+.008]]
            tie=part(mid+'_tie','gable_top_tie','plate','PLATE',[xa,top,z],[xb,top,z],[yz(poly,(xa+xb)/2,abs(xb-xa))])
            connect(mid,tie,'gable_post_top');connect(tie,f'F{frame:02}_{side}_'+('column' if abs(z)>=h-dc/2 else 'rafter'),'gable_roof_tie')
        # Every opening has its own header, IDs and clear dimensions.
        dh,bh,th=dims('door_header')
        for door in doors:
            ia=next(i for i,z in enumerate(post_z) if math.isclose(z,door['left_m'],abs_tol=1e-7))
            ib=next(i for i,z in enumerate(post_z) if math.isclose(z,door['right_m'],abs_tol=1e-7))
            za=post_z[ia]+post_meta[ia][1];zb=post_z[ib]-post_meta[ib][1];height=door['height_m']
            if height+dh/2>=min(post_meta[ia][2],post_meta[ib][2]):raise ValueError('Door header exceeds local post top')
            mid=part(f'G{frame:02}_header_{door["id"]}','door_header','rafter',sections['door_header'][0],
                     [gx,height,za],[gx,height,zb],[profile('RHS',[dh,bh,th],[gx,za,height],[0.,1.,0.],[1.,0.,0.],zb-za)],wall=wall,door_id=door['id'])
            connect(mid,post_meta[ia][0],'door_header_face');connect(mid,post_meta[ib][0],'door_header_face')
            door['header_member_id']=mid;door['jamb_member_ids']=[post_meta[ia][0],post_meta[ib][0]]
        dg,bg,tg=dims('gable_girt')
        for row,height in enumerate(layout['wall_girt_levels_m'][wall]):
            for index,(a,b) in enumerate(zip(post_z,post_z[1:])):
                opening=next((v for v in doors if a>=v['left_m']-1e-7 and b<=v['right_m']+1e-7),None)
                # Do not cross the aperture or intersect its header.
                if opening and height-dg/2<opening['height_m']+dh/2+.01:continue
                if height+dg/2>=min(post_meta[index][2],post_meta[index+1][2]):raise ValueError('Gable girt exceeds local post top')
                za=a+post_meta[index][1];zb=b-post_meta[index+1][1]
                mid=part(f'G{frame:02}_rail_{row:02}_{index:02}','gable_girt','purlin',sections['gable_girt'][0],
                         [gx,height,za],[gx,height,zb],[profile('RHS',[dg,bg,tg],[gx,za,height],[0.,1.,0.],[1.,0.,0.],zb-za)],wall=wall)
                connect(mid,post_meta[index][0],'gable_rail_face');connect(mid,post_meta[index+1][0],'gable_rail_face')
    sample['members']=parts;sample['connections']=connections;sample['layout']=layout
    sample['schema_version']='2.1'
    sample['params']['frame_positions_m']=xs
    sample['params']['bay_spacings_m']=[b-a for a,b in zip(xs,xs[1:])]
    sample['params']['length_m']=xs[-1]
    if any(not math.isclose(b-a,p.bay_spacing,abs_tol=1e-7) for a,b in zip(xs,xs[1:])):sample['params']['bay_spacing']=None
    # One scalar opening cannot describe a multi-door layout.
    for key in ('door_width_m','door_height_m','door_clear_width_m','door_clear_height_m'):rules.pop(key,None)
    rules['layout_template']='configured_single_span_v1'
    return sample
