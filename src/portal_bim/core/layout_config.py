"""Validated layout inputs. Metres for layout, millimetres in section names."""
import copy
import math
import re
import random
from dataclasses import replace

ROLES = {'main_column':'H', 'rafter':'H', 'roof_purlin':'C', 'wall_girt':'C',
         'gable_post':'RHS', 'door_jamb':'RHS', 'door_header':'RHS', 'gable_girt':'RHS'}

# 山墙柱/门框柱的底板比柱截面每侧再外扩这么多（见 layout_frame.py 与 detailed_frame.py
# 的 gable_base 模板：box(..., z-half-.08, z+half+.08, ...)，即 200 方柱对应 0.36 m 底板）。
# 所有"山墙柱/门框柱间距"检查都必须按底板尺寸算，否则间距落在
# (柱截面宽, 底板宽) 这个窗口里的布局能通过布局校验，却在节点处底板互相重叠。
BASE_PLATE_MARGIN_M = 0.08

def post_base_half(width_mm):
    """柱中心到其底板边缘的距离（m）：截面半宽 + 底板外扩。"""
    return width_mm / 2000 + BASE_PLATE_MARGIN_M

def sample_layout(p):
    """Seed-controlled topology/placement variation within the supported family."""
    from portal_bim.config import H_SECTION_TABLE,C_SECTION_TABLE
    h=p.span/2;xs=[0.]
    for _ in range(p.n_bays):xs.append(round(xs[-1]+random.uniform(4.,8.),2))
    intervals=random.randint(3,6)
    axes=[-h]+[round(-h+p.span*(i+random.uniform(-.12,.12))/intervals,3) for i in range(1,intervals)]+[h]
    doors=[]
    for wall in ('front','rear'):
        n=random.choice([0,1,2])
        centers=[] if n==0 else [random.choice([-.20,0.,.20])*p.span] if n==1 else [-.23*p.span,.23*p.span]
        for i,c in enumerate(centers):
            doors.append(dict(id=f'{wall}{i+1}',wall=wall,center_m=round(c,3),
                              width_m=round(random.uniform(2.4,min(4.2,p.span*.22)),2),height_m=round(random.uniform(2.7,min(4.8,p.eave_height-1.3)),2)))
    levels={}
    for side in ('left','right','front','rear'):
        n=random.randint(2,max(2,math.ceil(p.eave_height/1.8)))
        top=p.eave_height-1.4
        levels[side]=[round(1.1+(top-1.1)*i/(n-1),3) for i in range(n)]
    return dict(name='varied_layout',span_m=p.span,eave_height_m=p.eave_height,roof_slope=p.roof_slope,
                frame_positions_m=xs,transverse_axes_m=axes,doors=doors,wall_girt_levels_m=levels,
                sections=dict(main_column=random.choice(H_SECTION_TABLE)[0],rafter=random.choice(H_SECTION_TABLE)[0],
                              roof_purlin=random.choice(C_SECTION_TABLE)[0],wall_girt=random.choice(C_SECTION_TABLE)[0],
                              gable_post=random.choice(['RHS180x160x5','RHS200x200x6']),door_jamb='RHS200x200x6',
                              door_header=random.choice(['RHS100x200x5','RHS150x200x5']),gable_girt='RHS120x80x4'))

def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value):
        raise ValueError(name+' must be a finite number')
    return float(value)

def section(value, family):
    if not isinstance(value,str): raise ValueError('section must be a name string')
    match=re.fullmatch(r'(RHS|H|C)(\d+(?:\.\d+)?)[xX×](\d+(?:\.\d+)?)[xX×](\d+(?:\.\d+)?)(?:[xX×](\d+(?:\.\d+)?))?',value)
    if not match or match[1]!=family: raise ValueError('Expected '+family+' section: '+value)
    ds=[float(v) for v in match.groups()[1:] if v is not None]
    if len(ds)!=(3 if family=='RHS' else 4) or min(ds)<=0: raise ValueError('Invalid section dimensions: '+value)
    d,b=ds[:2]
    if family=='H': valid=2*ds[3]<d and ds[2]<b
    elif family=='C': valid=2*ds[2]<d and ds[3]<min(b/2,ds[2]/2)
    else: valid=2*ds[2]<min(d,b)
    if not valid or max(d,b)>1200: raise ValueError('Invalid or unsupported section: '+value)
    return (family+'x'.join(f'{v:g}' for v in ds),*ds)

def ordered(values, name, minimum_gap=.001):
    if not isinstance(values,list): raise ValueError(name+' must be a list')
    out=[number(v,name) for v in values]
    if any(b-a<minimum_gap-1e-8 for a,b in zip(out,out[1:])): raise ValueError(name+' must be ordered with sufficient separation')
    return out

def resolve_layout(p, config):
    if not isinstance(config,dict): raise ValueError('layout must be an object')
    cfg=copy.deepcopy(config)
    allowed={'name','span_m','eave_height_m','roof_slope','frame_positions_m','transverse_axes_m','gable_posts_m','doors','wall_girt_levels_m','sections'}
    if set(cfg)-allowed: raise ValueError('Unknown layout fields: '+str(sorted(set(cfg)-allowed)))
    span=number(cfg.get('span_m',p.span),'span_m'); e=number(cfg.get('eave_height_m',p.eave_height),'eave_height_m')
    slope=number(cfg.get('roof_slope',p.roof_slope),'roof_slope')
    if not 12<=span<=36 or not 4.5<=e<=12 or not .02<=slope<=.25: raise ValueError('Layout outside supported span/height/slope range')
    xs=ordered(cfg.get('frame_positions_m',[i*p.bay_spacing for i in range(p.n_bays+1)]),'frame_positions_m',2.)
    if not 2<=len(xs)<=9 or abs(xs[0])>1e-8 or any(b-a>12 for a,b in zip(xs,xs[1:])): raise ValueError('frame_positions_m: start at zero, 1..8 bays, each 2..12 m')
    h=span/2
    axes=ordered(cfg.get('transverse_axes_m',[-h,h]),'transverse_axes_m',.5)
    if len(axes)<2 or abs(axes[0]+h)>1e-7 or abs(axes[-1]-h)>1e-7: raise ValueError('Transverse axes must include both span boundaries')
    defaults={'main_column':p.column_section[0], 'rafter':p.rafter_section[0], 'roof_purlin':p.purlin_section[0],
              'wall_girt':p.purlin_section[0], 'gable_post':'RHS200x200x6', 'door_jamb':'RHS200x200x6',
              'door_header':'RHS100x200x5', 'gable_girt':'RHS120x80x4'}
    raw=cfg.get('sections',{})
    if not isinstance(raw,dict) or set(raw)-set(ROLES): raise ValueError('Unknown section group')
    defaults.update(raw); sections={k:section(v,ROLES[k]) for k,v in defaults.items()}
    p=replace(p,span=span,eave_height=e,roof_slope=slope,ridge_height=e+span*slope/2,
              n_bays=len(xs)-1,bay_spacing=xs[-1]/(len(xs)-1),column_section=sections['main_column'],
              rafter_section=sections['rafter'],purlin_section=sections['roof_purlin'])
    raw_levels=cfg.get('wall_girt_levels_m',{})
    if isinstance(raw_levels,list):raw_levels={side:raw_levels for side in ('left','right','front','rear')}
    if not isinstance(raw_levels,dict) or set(raw_levels)-{'left','right','front','rear'}:raise ValueError('Unknown wall face')
    count=max(2,math.ceil((e-.6)/1.6))
    usual=[1.4+(e-2.)*i/(count-1) for i in range(count)]
    levels={}
    for side in ('left','right','front','rear'):
        levels[side]=ordered(raw_levels.get(side,usual),'wall_girt_levels_m.'+side,.15)
        depth=sections['wall_girt' if side in ('left','right') else 'gable_girt'][1]/1000
        if any(v-depth/2<=0 or v+depth/2>=e for v in levels[side]):raise ValueError('Wall girts must remain above ground and below eaves')
        if any(b-a<depth+.01 for a,b in zip(levels[side],levels[side][1:])):raise ValueError('Wall girts overlap vertically')
    doors=cfg.get('doors',[dict(id=side+'_door',wall=side,center_m=0.,width_m=min(4.,span*.22),height_m=min(4.5,e-1)) for side in ('front','rear')])
    if not isinstance(doors,list):raise ValueError('doors must be a list; [] disables all doors')
    parsed=[];ids=set();jamb_half=sections['door_jamb'][1]/2000; header_half=sections['door_header'][1]/2000
    for door in doors:
        if not isinstance(door,dict) or set(door)-{'id','wall','center_m','width_m','height_m'}:raise ValueError('Unknown door fields')
        if not isinstance(door.get('id'),str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_-]*',door['id']) or door['id'] in ids:raise ValueError('Door IDs must be unique ASCII identifiers')
        ids.add(door['id'])
        if door.get('wall') not in ('front','rear'):raise ValueError('Doors currently supported on front/rear gables only')
        c,w,ht=[number(door.get(k),k) for k in ('center_m','width_m','height_m')]
        if w<=2*jamb_half+.4 or ht<=header_half+.5 or ht+header_half>=e-.2:raise ValueError('Invalid door width/height')
        if c-w/2+h<2*post_base_half(sections['door_jamb'][1]) or h-(c+w/2)<2*post_base_half(sections['door_jamb'][1]):raise ValueError('Door too close to gable boundary')
        parsed.append(dict(id=door['id'],wall=door['wall'],center_m=c,width_m=w,height_m=ht,
                           left_m=c-w/2,right_m=c+w/2,clear_width_m=w-2*jamb_half,clear_height_m=ht-header_half))
    for side in ('front','rear'):
        row=sorted((v for v in parsed if v['wall']==side),key=lambda v:v['left_m'])
        if any(b['left_m']-a['right_m']<2*jamb_half+.3 for a,b in zip(row,row[1:])):raise ValueError('Doors overlap or jambs are too close')
    raw_posts=cfg.get('gable_posts_m',{})
    if not isinstance(raw_posts,dict) or set(raw_posts)-{'front','rear'}:raise ValueError('Unknown gable_posts_m face')
    posts={}
    for side in ('front','rear'):
        ds=[v for v in parsed if v['wall']==side]
        # 端点必须精确落在 ±h：`-h+span*i/n` 逐点累加时最后一个点会差 1e-14 左右，
        # 既可能被下面的 "outside span" 判掉，也会跟显式加入的 ±h 形成近重合的"两根柱"，
        # 再被最后的重叠检查判成 "too close"。所以首尾直接取 ±h，只插值中间点。
        n=math.ceil(span/5)
        base=axes if 'transverse_axes_m' in cfg else [-h]+[-h+span*i/n for i in range(1,n)]+[h]
        positions=ordered(raw_posts.get(side,base),'gable_posts_m.'+side,.2)
        if any(v< -h or v>h for v in positions):raise ValueError('Gable post outside span')
        kept=[]
        for z in positions:
            obstruction=any(v['left_m']+1e-7<z<v['right_m']-1e-7 for v in ds)
            if obstruction and side in raw_posts:raise ValueError('Explicit gable post blocks door opening')
            close_to_jamb=any(1e-7<abs(z-v[k])<post_base_half(sections['door_jamb'][1])+post_base_half(sections['gable_post'][1])+.01 for v in ds for k in ('left_m','right_m'))
            if close_to_jamb and side in raw_posts:raise ValueError('Explicit gable post too close to a door jamb')
            if not obstruction and not close_to_jamb:kept.append(z)
        posts[side]=sorted(set([-h,h]+kept+[v[k] for v in ds for k in ('left_m','right_m')]))
        def half(z):
            role='door_jamb' if any(abs(z-v[k])<1e-7 for v in ds for k in ('left_m','right_m')) else 'gable_post'
            return post_base_half(sections[role][1])
        if any(b-a<=half(a)+half(b)+.01 for a,b in zip(posts[side],posts[side][1:])):raise ValueError('Gable posts/jambs too close; adjust explicit positions')
    return p,dict(schema_version='1.0',name=cfg.get('name','configured'),requested=cfg,frame_positions_m=xs,
                  transverse_axes_m=axes,gable_posts_m=posts,doors=parsed,wall_girt_levels_m=levels,
                  sections={k:list(v) for k,v in sections.items()},
                  conventions=dict(door_width='jamb axis spacing',door_height='header centre elevation',
                                   transverse_axes='reference axes; not automatic load-bearing columns'),
                  structural_design_verified=False)
