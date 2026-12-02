"""Compact, model-grounded engineering drawing previews.

Uses existing HLR edges, preserving their visibility and member identity. Adds
paper-space annotations with model-space provenance. The exporter deliberately
requires a new output directory so previews cannot replace an existing dataset.
"""
import argparse
import copy
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

FILES = {'front': 'front_elevation', 'side': 'side_elevation', 'plan': 'plan'}
TITLES = {'front': '正立面结构图', 'side': '纵向结构立面图', 'plan': '屋面结构平面图'}
ROLES = {
    'main_column': ('GJZ', '刚架柱'), 'rafter': ('GJL', '刚架梁'),
    'roof_purlin': ('LT', '屋面檩条'), 'wall_girt': ('QL', '墙梁'),
    'gable_post': ('SZ', '山墙柱'), 'gable_girt': ('SQ', '山墙墙梁'),
    'door_jamb': ('MZ', '门框柱'), 'door_header': ('ML', '门梁'),
    'wall_brace': ('ZC', '柱间支撑'), 'roof_brace': ('SC', '屋面支撑'),
    'eave_strut': ('XG', '檐口系杆'), 'ridge_strut': ('JG', '屋脊系杆'),
    'fly_brace': ('YC', '隅撑'),
}


def fmt_mm(value):
    return f'{value * 1000:.3f}'.rstrip('0').rstrip('.') if not math.isclose(value*1000, round(value*1000), abs_tol=1e-6) else str(round(value*1000))


def unique(values):
    return sorted({round(float(v), 7) for v in values})


def intersects(a, b, pad=1):
    return a[0] < b[2]+pad and b[0] < a[2]+pad and a[1] < b[3]+pad and b[1] < a[3]+pad


def segments_hit_box(segments, box):
    """Exact segment/rectangle intersection (parallel and diagonal segments)."""
    if not len(segments):
        return False
    starts=segments[:,0,:];delta=segments[:,1,:]-starts
    near=np.zeros(len(segments));far=np.ones(len(segments));valid=np.ones(len(segments),dtype=bool)
    for axis in (0,1):
        parallel=np.abs(delta[:,axis])<1e-10
        valid &= ~parallel | ((starts[:,axis]>=box[axis]) & (starts[:,axis]<=box[axis+2]))
        denom=np.where(parallel,1.,delta[:,axis])
        a=(box[axis]-starts[:,axis])/denom;b=(box[axis+2]-starts[:,axis])/denom
        near=np.maximum(near,np.where(parallel,-np.inf,np.minimum(a,b)))
        far=np.minimum(far,np.where(parallel,np.inf,np.maximum(a,b)))
    return bool(np.any(valid & (near<=far)))


class Sheet:
    def __init__(self, transform, width, height):
        self.transform = transform
        self.width, self.height = width, height
        self.primitives, self.boxes = [], []
        self.geometry_cells = set()

    def xy(self, uv):
        return (self.transform @ [*uv, 1])[:2].tolist()

    def line(self, points, width=.4, layer='annotation', dash=None, **extra):
        self.primitives.append(dict(kind='line', points=points, width=width, layer=layer, dash=dash, **extra))

    def text_box(self, point, value, size=10, rotation=0, anchor='center'):
        lines = value.split('\n')
        # SimFang renders section separators such as × as full-width glyphs,
        # even though their code points lie below 256.
        w = max(sum(size*(.98 if ord(c)>127 else .54) for c in line) for line in lines) + 3
        h = size*1.2*len(lines)+2
        if rotation == 90:
            w, h = h, w
        x, y = point
        return [x-w/2 if anchor=='center' else x-w if anchor=='right' else x, y-h/2,
                x+w/2 if anchor=='center' else x if anchor=='right' else x+w, y+h/2]

    def text(self, point, value, size=10, rotation=0, anchor='center', layer='annotation', **extra):
        box = self.text_box(point, value, size, rotation, anchor)
        self.boxes.append(box)
        self.primitives.append(dict(kind='text', point=point, text=value, size=size, rotation=rotation, anchor=anchor, layer=layer, **extra))

    def circle(self, point, radius=9, filled=False, layer='axes'):
        self.primitives.append(dict(kind='circle', center=point, radius=radius, filled=filled, layer=layer))

    def tick(self, point):
        x, y = point
        self.line([[x-2.5, y+3], [x+2.5, y-3]], width=.8)

    def occupied(self, box):
        x0,y0,x1,y1 = box
        return sum((x,y) in self.geometry_cells for x in range(int(x0//4),int(x1//4)+1) for y in range(int(y0//4),int(y1//4)+1))

    def mark_geometry(self, points):
        for a,b in zip(points,points[1:]):
            for t in np.linspace(0,1,max(2,math.ceil(math.dist(a,b)/3))):
                p = np.asarray(a)*(1-t)+np.asarray(b)*t
                self.geometry_cells.add((int(p[0]//4),int(p[1]//4)))


def build_engineering_sheet(view_data, sample, *, title=None):
    name = view_data['view']
    source = {m['id']:m for m in sample['members']}
    projected = view_data['members']
    if {m['member_id']:m['ifc_guid'] for m in projected} != {k:m['ifc_guid'] for k,m in source.items()}:
        raise ValueError('Projected member identity differs from sample metadata')
    points = np.array([p for m in projected for e in m['edges'] for p in e['points_m']])
    if not len(points):
        raise ValueError('No projected geometry')
    lo, hi = points.min(0), points.max(0)
    size = np.maximum(hi-lo, 1e-6)
    # Adaptive viewport: no oversized fixed top band or mandatory material table.
    scale = min(920/size[0], 580/size[1])
    model_w, model_h = size*scale
    left, top = 124., 66.
    right, bottom = left+model_w, top+model_h
    width = math.ceil(right+126)
    height = math.ceil(bottom+149)
    sy = scale if name == 'plan' else -scale
    transform = np.array([[scale,0,left-scale*lo[0]], [0,sy,top-sy*(lo[1] if name=='plan' else hi[1])], [0,0,1]])
    s = Sheet(transform, width, height)
    xy = s.xy
    dimensions, levels, labels, schedule = [], [], [], []

    # Preserve every edge (including overlapping projected members); do not
    # redraw or infer structural geometry from the intended visual appearance.
    candidates = defaultdict(list)
    for member in projected:
        model = source[member['member_id']]
        primary = model['role'] in ('main_column','rafter')
        for edge in member['edges']:
            visible = edge['visibility']=='visible'
            if not visible and not view_data['hidden_edges_drawn']:
                continue
            pp = [xy(p) for p in edge['points_m']]
            s.line(pp, width=(.85 if primary else .52) if visible else .3,
                   layer='geometry', dash=None if visible else 'hidden', member_id=member['member_id'])
            s.mark_geometry(pp)
            if visible:
                length = sum(math.dist(a,b) for a,b in zip(pp,pp[1:]))
                if length>6:
                    for t in (.08,.2,.35,.5,.65,.8,.92):
                        anchor = (np.array(pp[0])*(1-t)+np.array(pp[-1])*t).tolist()
                        uv = (np.array(edge['points_m'][0])*(1-t)+np.array(edge['points_m'][-1])*t).tolist()
                        candidates[(model['role'],model['section'])].append((length,member['member_id'],anchor,uv))

    columns = [m for m in source.values() if m['role']=='main_column']
    xs = unique(m['start'][0] for m in columns)
    zs = unique(m['start'][2] for m in columns)
    if len(zs)!=2 or not xs:
        raise ValueError('Expected two column lines')
    eave = max(m['end'][1] for m in columns)
    ridge = max(p[1] for m in source.values() if m['role']=='rafter' for p in (m['start'],m['end']))
    if not math.isclose(eave,sample['params']['eave_height'],abs_tol=1e-6) or not math.isclose(ridge,sample['params']['ridge_height'],abs_tol=1e-6):
        raise ValueError('Height metadata differs from geometry')
    axes = sample.get('layout',{}).get('transverse_axes_m',zs) if name=='front' else xs
    baseline = zs[-1] if name=='plan' else 0

    def dimension(a,b,offset,axis,key, *, reference='member_centrelines', member_ids=None, small=False, horizontal_text=False, text_fraction=.5):
        value = abs(b[axis]-a[axis])
        if value < 1e-7:
            return
        pa,pb = xy(a),xy(b)
        text = fmt_mm(value)
        if axis==0:
            for p in (pa,pb):
                # A single gap between object and witness line, not a full-page leader.
                direction = 1 if offset>p[1] else -1
                s.line([[p[0],p[1]+direction*4],[p[0],offset+direction*5]],width=.32)
            s.line([[pa[0]-5,offset],[pb[0]+5,offset]])
            s.tick([pa[0],offset]);s.tick([pb[0],offset])
            pos=[pa[0]+text_fraction*(pb[0]-pa[0]),offset-8]
            rotation=0
        else:
            direction = -1 if offset<min(pa[0],pb[0]) else 1
            for p in (pa,pb):
                s.line([[p[0]+direction*4,p[1]],[offset+direction*5,p[1]]],width=.32)
            s.line([[offset,pa[1]-3],[offset,pb[1]+3]])
            s.tick([offset,pa[1]]);s.tick([offset,pb[1]])
            pos=[offset-8,pa[1]+text_fraction*(pb[1]-pa[1])]
            rotation=0 if horizontal_text else 90
        text_size=9 if small else 10
        if axis==1 and horizontal_text:
            # Short adjacent height intervals can be closer than one text line.
            # Stagger labels horizontally, keeping the actual interval midpoint.
            initial=pos[:]
            step=len(text)*text_size*.54+10
            for lane in range(5):
                candidate=[initial[0]-lane*step,initial[1]]
                box=s.text_box(candidate,text,text_size,anchor='right')
                if box[0]>=2 and not any(intersects(box,previous,pad=2) for previous in s.boxes):
                    pos=candidate
                    if lane:
                        s.line([[pos[0]+3,pos[1]],[offset-4,pos[1]]],width=.28)
                    break
            else:
                raise ValueError(f'No collision-free short dimension layout for {key}')
        s.text(pos,text,size=text_size,rotation=rotation,anchor='right' if axis==1 and horizontal_text else 'center')
        dimensions.append(dict(id=f'D{len(dimensions)+1:03}',source=key,endpoints_view_m=[list(a),list(b)],axis=axis,value_m=value,
                               displayed_text=text,display_unit='mm',text_position_sheet=pos,reference=reference,member_ids=member_ids or []))

    # Lower dimensions are read from the front end wall, independently of the
    # rear wall. Gable posts are dimensioned without inventing structural axes.
    if name=='front' and sample.get('selected_frame_index') is None:
        face_members = [m for m in source.values() if m['role'] in ('gable_post','door_jamb')
                        and (m.get('wall')=='front' or m.get('frame_index')==0)]
        subdivisions = unique([*axes,*[m['start'][2] for m in face_members]])
    else:
        face_members=[]
        subdivisions=unique(axes)
    first_lane, total_lane = bottom+27,bottom+51
    for i,(a,b) in enumerate(zip(subdivisions,subdivisions[1:])):
        ids = [m['id'] for m in face_members if any(math.isclose(m['start'][2],v,abs_tol=1e-6) for v in (a,b))]
        dimension([a,baseline],[b,baseline],first_lane,0,f'front_post_spacing_{i}' if name=='front' else f'bay_spacing_{i}',member_ids=ids)
    if len(subdivisions)>2:
        dimension([subdivisions[0],baseline],[subdivisions[-1],baseline],total_lane,0,'span' if name=='front' else 'total_length')
    # Axis bubbles below the entire dimension chain, matching engineering sheets.
    axis_y = total_lane+24
    for i,coord in enumerate(axes):
        x=xy([coord,baseline])[0]
        s.line([[x,top-12],[x,axis_y-9]],width=.28,layer='axes',dash='axis')
        s.circle([x,axis_y]);s.text([x,axis_y],chr(65+i) if name=='front' else str(i+1),size=11,layer='axes')

    def level(h,point_uv,symbol_x, source_key, margin_witness=False):
        anchor=xy(point_uv)
        y=anchor[1]
        # Tip and witness line share the exact projected height. A crowded label
        # is moved horizontally; its vertical coordinate is never changed.
        tip=[symbol_x,y]
        value='±0.000' if abs(h)<1e-9 else f'{h:.3f}'
        pos=[symbol_x+24,y-13]
        for _ in range(5):
            box=s.text_box(pos,value)
            if not any(intersects(box,b) for b in s.boxes) and not s.occupied(box):
                break
            pos[0]+=59
        witness=[right+6,y] if margin_witness else anchor
        s.line([witness,tip],width=.3)
        s.line([[symbol_x-5,y-6],tip,[symbol_x+5,y-6],[symbol_x-5,y-6]],width=.55,annotation_kind='level_symbol')
        s.line([[symbol_x-5,y-6],[pos[0]+25,y-6]],width=.4,annotation_kind='level_symbol')
        s.text(pos,value)
        levels.append(dict(value_m=h,displayed_text=value,display_unit='m',datum='model Y=0',point_view_m=list(point_uv),
                           anchor_sheet=anchor,witness_start_sheet=witness,symbol_tip_sheet=tip,text_position_sheet=pos,source=source_key))

    if name=='plan':
        transverse=sample.get('layout',{}).get('transverse_axes_m',zs)
        for i,(a,b) in enumerate(zip(transverse,transverse[1:])):
            dimension([xs[0],a],[xs[0],b],left-28,1,f'transverse_spacing_{i}')
        if len(transverse)>2:
            dimension([xs[0],zs[0]],[xs[0],zs[-1]],left-54,1,'span')
        for i,z in enumerate(transverse):
            y=xy([xs[0],z])[1]
            s.line([[left-69,y],[right+12,y]],width=.28,layer='axes',dash='axis')
            s.circle([left-78,y]);s.text([left-78,y],chr(65+i),size=11,layer='axes')
        # Fit pitch notes into free purlin panels, not onto a purlin or frame axis.
        purlin_rows=unique(m['start'][2] for m in source.values() if m['role']=='roof_purlin')
        pitch_text=f"{sample['params']['roof_slope']*100:g}%"
        for sign in (-1,1):
            choices=[]
            for za,zb in zip(purlin_rows,purlin_rows[1:]):
                z=(za+zb)/2
                if z*sign<=0 or (zb-za)*scale<21:
                    continue
                for xa,xb in zip(xs,xs[1:]):
                    anchor=xy([(xa+xb)/2,z]);pos=[anchor[0]+25,anchor[1]]
                    box=s.text_box(pos,pitch_text)
                    if s.occupied([box[0]-3,box[1]-3,box[2]+3,box[3]+3]) or any(intersects(box,b) for b in s.boxes):
                        continue
                    choices.append((abs(z-sign*sample['params']['span']*.25)+abs((xa+xb)/2-(xs[0]+xs[-1])/2),anchor,pos))
            if choices:
                _,anchor,pos=min(choices)
                a=[anchor[0],anchor[1]-sign*8];b=[anchor[0],anchor[1]+sign*8]
                s.line([a,b],width=.5)
                s.line([[b[0]-2,b[1]-sign*5],b,[b[0]+2,b[1]-sign*5]],width=.5)
                s.text(pos,pitch_text,size=10)
    else:
        role='gable_girt' if name=='front' else 'wall_girt'
        girt_members=[m for m in source.values() if m['role']==role]
        if name=='front':
            girt_members=[m for m in girt_members if m.get('wall')=='front' or m['id'].startswith('G00_')]
        rows=unique(m['start'][1] for m in girt_members if 0<m['start'][1]<eave-1e-6)
        heights=unique([0,*rows,eave])
        horizontal_text=any((b-a)*scale<len(fmt_mm(b-a))*5.4+8 for a,b in zip(heights,heights[1:]))
        dimension([axes[0],0],[axes[0],eave],left-(92 if horizontal_text else 53),1,'eave_height')
        for i,(a,b) in enumerate(zip(heights,heights[1:])):
            dimension([axes[0],a],[axes[0],b],left-25,1,f'girt_level_gap_{i}',small=(b-a)*scale<36,horizontal_text=horizontal_text)
        # Overall ridge height is reported by its level, avoiding a duplicated
        # full-height outer chain and the extremely short roof-rise interval.
        for h in heights:
            level(h,[axes[-1],h],right+19,'girt_axis' if h in rows else 'ground' if h==0 else 'rafter_eave_axis')
        # Put the ridge datum outside the dense roof projection, at its exact
        # projected height. The margin witness does not cross the roof members.
        ridge_x=0 if name=='front' else (xs[0]+xs[-1])/2
        level(ridge,[ridge_x,ridge],right+19,'rafter_ridge_axis',margin_witness=True)
        if name=='front':
            # Both pitch notes follow the roof slopes and point toward the eaves.
            structural_segments=np.array([[a,b] for p in s.primitives if p['kind']=='line' and p['layer']=='geometry'
                                          for a,b in zip(p['points'],p['points'][1:])])
            for direction in (-1,1):
                span=sample['params']['span']
                z1,z2=direction*span*.22,direction*span*.35
                h1=ridge-abs(z1)*sample['params']['roof_slope']
                h2=ridge-abs(z2)*sample['params']['roof_slope']
                roof_a,roof_b=xy([z1,h1]),xy([z2,h2])
                pitch_text=f"{sample['params']['roof_slope']*100:g}%"
                # Nominal axes omit rafter/purlin depth. Lift the complete
                # note clear of projected steel, retaining the roof direction.
                for lift in (24,36,48,60,72,84,96):
                    a=[roof_a[0],roof_a[1]-lift];b=[roof_b[0],roof_b[1]-lift]
                    pos=[(a[0]+b[0])/2,(a[1]+b[1])/2-10]
                    box=s.text_box(pos,pitch_text,size=10)
                    arrow_box=[min(a[0],b[0])-3,min(a[1],b[1])-3,max(a[0],b[0])+3,max(a[1],b[1])+3]
                    if (box[0]>=1 and box[1]>=1 and box[2]<width-1 and box[3]<height-1
                            and not any(intersects(box,previous,pad=2) for previous in s.boxes)
                            and not segments_hit_box(structural_segments,[box[0]-.8,box[1]-.8,box[2]+.8,box[3]+.8])
                            and not segments_hit_box(structural_segments,arrow_box)):
                        break
                else:
                    raise ValueError('No collision-free roof pitch note layout')
                s.line([a,b],width=.45)
                vec=(np.array(a)-b);vec=vec/np.linalg.norm(vec)
                perp=np.array([-vec[1],vec[0]])
                s.line([(np.array(b)+vec*6+perp*1.6).tolist(),b,(np.array(b)+vec*6-perp*1.6).tolist()],width=.5)
                s.text(pos,pitch_text,size=10)
            doors=[d for d in sample.get('layout',{}).get('doors',[]) if d['wall']=='front']
            for door in doors:
                # Explicit clear opening dimensions supplement jamb axis spacing.
                if all(k in door for k in ('clear_width_m','clear_height_m')):
                    x=door['center_m'];cw=door['clear_width_m'];ch=door['clear_height_m']
                    # Jointly place the width/height labels: the paper-space
                    # opening may be short even when its real dimensions are large.
                    # Move text along its dimension line; measured endpoints stay fixed.
                    start_p,start_b,start_d=len(s.primitives),len(s.boxes),len(dimensions)
                    ground=xy([0,0])[1]
                    xl,xr=xy([x-cw/2,0])[0],xy([x+cw/2,0])[0]
                    placed=False
                    # A rear-wall post can project through the opening centre.
                    # Try the existing centred layouts first, then slide the
                    # width text along its line without moving measured faces.
                    for width_fraction,width_offset,height_offset,height_fraction in product(
                            (.5,.35,.65,.2,.8),
                            (ground-19,ground-32,ground-46,ground-8),
                            (xr-22,xr-12,xl+30,xr+18,xl-18),
                            (.5,.65,.8,.35,.2)):
                        dimension([x-cw/2,0],[x+cw/2,0],width_offset,0,door['id']+'_clear_width',
                                  reference='opening_clear_faces',text_fraction=width_fraction)
                        dimension([x+cw/2,0],[x+cw/2,ch],height_offset,1,door['id']+'_clear_height',
                                  reference='opening_clear_faces',text_fraction=height_fraction)
                        boxes=s.boxes[start_b:]
                        clear=not intersects(boxes[0],boxes[1],pad=2)
                        for box in boxes:
                            clear=clear and not any(intersects(box,previous,pad=2) for previous in s.boxes[:start_b])
                            clear=clear and box[0]>=1 and box[1]>=1 and box[2]<width-1 and box[3]<height-1
                            clear=clear and not segments_hit_box(structural_segments,[box[0]-.8,box[1]-.8,box[2]+.8,box[3]+.8])
                        if clear:
                            placed=True;break
                        del s.primitives[start_p:];del s.boxes[start_b:];del dimensions[start_d:]
                    if not placed:
                        raise ValueError(f'No collision-free clear-opening dimension layout for {door["id"]}')

    # Callouts also avoid dimension lines and level symbols already on the page.
    for p in s.primitives:
        if p['kind']=='line' and p['layer']=='annotation':
            s.mark_geometry(p['points'])
    groups=defaultdict(list)
    for m in source.values():
        if m['role'] in ROLES:
            groups[(m['role'],m['section'])].append(m['id'])
    role_index=defaultdict(int)
    priority=['rafter','main_column','roof_purlin','gable_post','door_jamb','door_header','gable_girt','wall_girt','wall_brace','roof_brace','eave_strut','ridge_strut','fly_brace']
    omitted=[]
    for role,section in sorted(groups,key=lambda k:(priority.index(k[0]),k[1])):
        role_index[role]+=1
        code=ROLES[role][0]+str(role_index[role])
        schedule.append(dict(code=code,name=ROLES[role][1],role=role,section=section,member_ids=groups[(role,section)]))
        pool=sorted(candidates[(role,section)],reverse=True)[:140]
        if not pool:
            continue
        if name=='front' and role in ('wall_girt','wall_brace','roof_brace','eave_strut','ridge_strut','fly_brace'):
            continue
        if name=='side' and role in ('gable_post','gable_girt','door_jamb','door_header','rafter','roof_brace','ridge_strut','fly_brace'):
            continue
        if name=='plan' and role not in ('rafter','roof_purlin','roof_brace','eave_strut','ridge_strut'):
            continue
        # Major sections are readable in situ; secondary codes refer to a separate
        # schedule instead of a densely packed table under every drawing.
        label=code+'\n'+section.replace('x','×').split('+')[0] if role in ('rafter','main_column','roof_purlin') else code
        def placement_options(value):
            options=[]
            label_box=s.text_box([0,0],value,size=10)
            half_w=(label_box[2]-label_box[0])/2
            half_h=(label_box[3]-label_box[1])/2
            offsets=[(0,-half_h-7),(0,half_h+7),(-half_w-7,0),(half_w+7,0),
                     (0,-half_h-14),(0,half_h+14),(-half_w-14,0),(half_w+14,0),
                     (-half_w-12,-half_h-12),(half_w+12,-half_h-12),
                     (-half_w-12,half_h+12),(half_w+12,half_h+12)]
            for length,mid,anchor,uv in pool:
                for dx,dy in offsets:
                    pos=[anchor[0]+dx,anchor[1]+dy]
                    box=s.text_box(pos,value,size=10)
                    if box[0]<left-3 or box[2]>right+3 or box[1]<16 or box[3]>bottom-22:
                        continue
                    if any(intersects(box,b,pad=3) for b in s.boxes):
                        continue
                    padded=[box[0]-3,box[1]-3,box[2]+3,box[3]+3]
                    if s.occupied(padded):
                        continue
                    score=math.hypot(dx,dy)*.12
                    options.append((score,mid,anchor,uv,pos,box))
            return options
        options=placement_options(label)
        if not options and label!=code:
            label=code
            options=placement_options(label)
        if not options:
            omitted.append(code);continue
        _,mid,anchor,uv,pos,box=min(options,key=lambda t:t[0])
        # Stop the leader at the label's closest horizontal edge, rather than
        # running through its text. No leader exceeds 65 drawing points.
        endpoint=[max(box[0],min(anchor[0],box[2])),box[3]+1 if anchor[1]>pos[1] else box[1]-1]
        if abs(anchor[1]-pos[1])<5:
            endpoint=[box[0]-1 if anchor[0]<pos[0] else box[2]+1,pos[1]]
        s.line([anchor,endpoint],width=.38)
        s.mark_geometry([anchor,endpoint])
        s.circle(anchor,radius=1,filled=True,layer='annotation')
        s.text(pos,label,size=10)
        labels.append(dict(code=code,displayed_text=label,member_id=mid,section=section,anchor_view_m=uv,anchor_sheet=anchor,text_position_sheet=pos,leader_end_sheet=endpoint))

    title_y=bottom+113
    s.text([(left+right)/2,title_y],title or TITLES[name],size=17)
    title_w=len(title or TITLES[name])*17
    s.line([[(left+right-title_w)/2,title_y+14],[(left+right+title_w)/2,title_y+14]],width=1.2)
    s.line([[(left+right-title_w)/2,title_y+17],[(left+right+title_w)/2,title_y+17]],width=.35)
    s.text([right+91,title_y+15],'尺寸：mm  标高：m',size=9,anchor='right')
    # Interrupt auxiliary centre lines at text (not structural contours). This
    # avoids drawing an axis through a total dimension without using opaque text.
    axes_fixed=[]
    for p in s.primitives:
        if p['kind']!='line' or p['layer']!='axes':
            axes_fixed.append(p);continue
        a,b=map(np.asarray,p['points']);delta=b-a
        intervals=[]
        for box in s.boxes:
            low,high=0.,1.
            for axis in (0,1):
                if abs(delta[axis])<1e-10:
                    if a[axis]<box[axis]-1 or a[axis]>box[axis+2]+1:
                        low,high=1.,0.;break
                else:
                    v0=(box[axis]-1-a[axis])/delta[axis];v1=(box[axis+2]+1-a[axis])/delta[axis]
                    low=max(low,min(v0,v1));high=min(high,max(v0,v1))
            if low<high:
                intervals.append((low,high))
        cursor=0.
        for low,high in sorted(intervals):
            if low>cursor:
                axes_fixed.append(dict(p,points=[(a+cursor*delta).tolist(),(a+low*delta).tolist()]))
            cursor=max(cursor,high)
        if cursor<1:
            axes_fixed.append(dict(p,points=[(a+cursor*delta).tolist(),b.tolist()]))
    s.primitives=axes_fixed
    # Coordinate convention is explicit in metadata, without printing generation
    # metadata or ground truth descriptions into the input drawing.
    return dict(schema_version='3.0',style='engineering_compact_v1',view=name,sheet_size=[width,height],image_size_px=[width*3,height*3],
                view_to_sheet=transform.tolist(),view_to_pixel=(np.diag([3,3,1])@transform).tolist(),
                dimensions=dimensions,levels=levels,labels=labels,schedule=schedule,primitives=s.primitives,
                source_ifc='model.ifc',dimension_reference='member_centrelines_except_explicit_clear_openings',
                scope=sample.get('preview_scope','whole_model'),omitted_callout_codes=omitted,
                included_member_ids=sorted(source),
                visible_stroke_width_by_member_px={mid:(.85 if m['role'] in ('main_column','rafter') else .52)*3 for mid,m in source.items()},
                model_bounds_sheet=[left,top,right,bottom],paper_scale='fit_to_viewport')


def render_engineering_sheet(sheet, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle
    from matplotlib.font_manager import FontProperties
    from matplotlib import rc_context
    font_path=Path('C:/Windows/Fonts/simfang.ttf')
    if not font_path.exists():
        from portal_bim.drawing.draw_annotations import _font
        font=_font()
    else:
        font=FontProperties(fname=str(font_path))
    w,h=sheet['sheet_size']
    # Agg truncates floating-point canvas dimensions to integers. For some
    # heights (e.g. 597 points), h/72*216 is 1790.999... instead of 1791.
    # Nudge the physical size upward by one float step, retaining the exact
    # intended integer raster size and the 3 px / point coordinate contract.
    inches=np.nextafter(np.array([w,h],dtype=float)/72,np.inf)
    fig=Figure(figsize=inches,dpi=216,facecolor='white')
    canvas=FigureCanvasAgg(fig)
    if canvas.get_width_height()!=(w*3,h*3):
        raise ValueError('Raster canvas dimensions differ from the declared pixel transform')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,w);ax.set_ylim(h,0);ax.set_axis_off()
    order={'axes':1,'geometry':2,'annotation':3,'schedule':3}
    lines=defaultdict(list)
    texts=[]
    for p in sheet['primitives']:
        z=order[p['layer']]
        if p['kind']=='line':
            lines[(p['width'],p['layer'],p.get('dash'))].append(p['points'])
        elif p['kind']=='circle':
            ax.add_patch(Circle(p['center'],p['radius'],facecolor='black' if p.get('filled') else 'white',edgecolor='black',linewidth=.4,zorder=z+1))
        else:
            a=ax.text(*p['point'],p['text'],fontproperties=font,fontsize=p['size'],ha=p['anchor'],va='center',rotation=p['rotation'],
                      color='black',linespacing=1.25,zorder=5)
            texts.append(a)
    for (line_w,layer,dash),pp in lines.items():
        linestyle=(0,(10,2.5,1.8,2.5)) if dash=='axis' else (0,(5,3)) if dash=='hidden' else 'solid'
        ax.add_collection(LineCollection(pp,linewidths=line_w,colors='black',linestyles=linestyle,zorder=order[layer]))
    canvas.draw()
    renderer=canvas.get_renderer()
    boxes=[t.get_window_extent(renderer) for t in texts]
    collisions=[(texts[i].get_text(),texts[j].get_text()) for i in range(len(boxes)) for j in range(i+1,len(boxes)) if boxes[i].overlaps(boxes[j])]
    outside=[t.get_text() for t,b in zip(texts,boxes) if b.x0<0 or b.y0<0 or b.x1>w*3 or b.y1>h*3]
    geometry=np.array([[a,b] for p in sheet['primitives'] if p['kind']=='line' and p['layer']=='geometry'
                       for a,b in zip(p['points'],p['points'][1:])])
    geometry_collisions=[]
    for t,b in zip(texts,boxes):
        box=[b.x0/3-.65,h-b.y1/3-.65,b.x1/3+.65,h-b.y0/3+.65]
        if segments_hit_box(geometry,box):
            geometry_collisions.append(t.get_text())
    if collisions or outside or geometry_collisions:
        raise ValueError(f'{sheet["view"]}: text collisions={collisions}; outside={outside}; geometry collisions={geometry_collisions}')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    canvas.print_png(str(output.with_suffix('.png')))
    with rc_context({'svg.fonttype':'path'}):
        fig.savefig(output.with_suffix('.svg'),format='svg')
    fig.clear()
    return dict(text_count=len(texts),text_collisions=0,text_geometry_collisions=0,outside_page=0)


def validate_sheet(sheet):
    transform=np.array(sheet['view_to_sheet'])
    for d in sheet['dimensions']:
        a,b=d['endpoints_view_m'];value=abs(a[d['axis']]-b[d['axis']])
        if not math.isclose(d['value_m'],value,abs_tol=1e-7) or abs(float(d['displayed_text'])-value*1000)>.00051:
            raise ValueError(f'Dimension mismatch: {d["id"]}')
    for level in sheet['levels']:
        y=(transform@[*level['point_view_m'],1])[1]
        if not math.isclose(level['symbol_tip_sheet'][1],y,abs_tol=1e-7):
            raise ValueError('Level symbol moved off its actual height')
    chain=[d for d in sheet['dimensions'] if d['source'].startswith('front_post_spacing_')]
    if chain:
        total=sum(d['value_m'] for d in chain)
        a=chain[0]['endpoints_view_m'][0][0];b=chain[-1]['endpoints_view_m'][1][0]
        if not math.isclose(total,b-a,abs_tol=1e-6):
            raise ValueError('Front subdivision chain does not close')
    return dict(dimension_count=len(sheet['dimensions']),level_count=len(sheet['levels']),front_subdivision_count=len(chain),
                max_leader_length=max((math.dist(l['anchor_sheet'],l['leader_end_sheet']) for l in sheet['labels']),default=0),
                all_level_tips_aligned=True,dimension_values_verified=True)


def build_schedule_sheet(schedule):
    """A separate member schedule keeps section information available to readers."""
    s=Sheet(np.eye(3),720,115+27*(len(schedule)+1))
    s.text([360,30],'主要构件表',size=18)
    edges=[25,100,220,605,695]
    y0,row_h=62,27
    bottom=y0+(len(schedule)+1)*row_h
    for i in range(len(schedule)+2):
        y=y0+i*row_h
        s.line([[edges[0],y],[edges[-1],y]],width=.5)
    for x in edges:
        s.line([[x,y0],[x,bottom]],width=.5)
    for i,value in enumerate(('构件代号','构件名称','截面规格','数量')):
        s.text([(edges[i]+edges[i+1])/2,y0+row_h/2],value,size=12)
    for row,entry in enumerate(schedule):
        for i,value in enumerate((entry['code'],entry['name'],entry['section'].replace('x','×'),str(len(entry['member_ids'])))):
            s.text([(edges[i]+edges[i+1])/2,y0+(row+1.5)*row_h],value,size=11)
    s.text([25,bottom+25],'数量统计范围：整栋模型。截面规格单位：mm。',size=10,anchor='left')
    return dict(view='schedule',sheet_size=[s.width,s.height],primitives=s.primitives)


def draw_engineering_all(sample_dir,out_dir,views=('front','side','plan')):
    sample_dir,out_dir=Path(sample_dir),Path(out_dir)
    if out_dir.resolve()==sample_dir.resolve():
        raise ValueError('Output must differ from the source sample directory')
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError('Use a new empty preview directory')
    sample=json.loads((sample_dir/'detail_model.json').read_text(encoding='utf8'))
    data=json.loads((sample_dir/'views.json').read_text(encoding='utf8'))['views']
    result={'schema_version':'3.0','style':'engineering_compact_v1','sample_id':sample['sample_id'],'sheets':{},'checks':{}}
    for name in views:
        sheet=build_engineering_sheet(data[name],sample)
        check=validate_sheet(sheet)
        check.update(render_engineering_sheet(sheet,out_dir/FILES[name]))
        result['sheets'][name]=sheet;result['checks'][name]=check
        print(f'{sample_dir.name} {name}: {check}',flush=True)
    # A separate end-wall view removes rear-wall superposition using the already
    # computed selected-element HLR, not by deleting inconvenient image lines.
    selected_path=sample_dir/'endwalls/front.json'
    if 'front' in views and selected_path.exists():
        selected=json.loads(selected_path.read_text(encoding='utf8'))
        local=copy.copy(sample);ids=set(selected['included_member_ids'])
        local['members']=[m for m in sample['members'] if m['id'] in ids]
        local['preview_scope']='front_endwall'
        sheet=build_engineering_sheet(selected['view'],local,title='1轴山墙结构立面图')
        check=validate_sheet(sheet);check.update(render_engineering_sheet(sheet,out_dir/'front_endwall'))
        result['sheets']['front_endwall']=sheet;result['checks']['front_endwall']=check
        print(f'{sample_dir.name} front_endwall: {check}',flush=True)
    if result['sheets']:
        schedule=next(iter(result['sheets'].values()))['schedule']
        result['checks']['schedule']=render_engineering_sheet(build_schedule_sheet(schedule),out_dir/'member_schedule')
    out_dir.mkdir(parents=True,exist_ok=True)
    (out_dir/'annotations.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    manifest={'input':str(sample_dir),'source_sha256':{name:hashlib.sha256((sample_dir/name).read_bytes()).hexdigest() for name in ('detail_model.json','views.json')},
              'annotations_sha256':hashlib.sha256((out_dir/'annotations.json').read_bytes()).hexdigest(),
              'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out_dir.glob('*.png')},'checks':result['checks']}
    (out_dir/'validation.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    return result


def export_preview(sample_dir,out_dir,views=('front','side','plan')):
    sample_dir,out_dir=Path(sample_dir),Path(out_dir)
    if out_dir.resolve()==sample_dir.resolve() or sample_dir.resolve() in out_dir.resolve().parents:
        raise ValueError('Preview output must be outside the original sample directory')
    return draw_engineering_all(sample_dir,out_dir,views)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--views',nargs='+',choices=tuple(FILES),default=list(FILES))
    args=parser.parse_args(argv)
    export_preview(args.sample,args.output,args.views)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
