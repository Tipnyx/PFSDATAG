"""Checks the generated member graph against the explicit layout contract."""
import math

def validate_layout_sample(sample):
    layout=sample['layout'];members=sample['members'];p=sample['params']
    by_id={m['id']:m for m in members}
    def check(ok,message):
        if not ok:raise ValueError('Layout: '+message)
    def close(a,b):return math.isclose(a,b,abs_tol=1e-7)
    check(len(by_id)==len(members),'duplicate member ID')
    check(all(c['a'] in by_id and c['b'] in by_id for c in sample['connections']),'dangling connection')
    xs=layout['frame_positions_m']
    actual=sorted({m['start'][0] for m in members if m['role']=='main_column'})
    check(len(xs)==len(actual) and all(close(a,b) for a,b in zip(xs,actual)),'main columns differ from frame positions')
    check(p['n_bays']==len(xs)-1 and close(p['length_m'],xs[-1]-xs[0]),'length or bay count')
    check(all(close(a,b-a0) for a,a0,b in zip(p['bay_spacings_m'],xs,xs[1:])),'bay spacings')
    if p['bay_spacing'] is not None:check(all(close(v,p['bay_spacing']) for v in p['bay_spacings_m']),'uniform bay metadata')
    for m in members:
        if m['role'] in layout['sections']:
            expected=layout['sections'][m['role']][0]
            check(m['section']==expected or m['role']=='rafter' and m['section']==expected+'+加腋','section group '+m['id'])
        if m['role'] in ('roof_purlin','wall_girt'):
            bay=int(m['id'].split('_')[-1])
            gap=sample.get('joint_settings',{}).get('secondary_butt_gap_m',.02)/2
            check(close(m['start'][0],xs[bay]+gap) and close(m['end'][0],xs[bay+1]-gap),'secondary bay placement '+m['id'])
        if m['role'] in ('wall_girt','gable_girt'):
            check(any(close(m['start'][1],h) for h in layout['wall_girt_levels_m'][m['wall']]),'girt elevation '+m['id'])
    for wall in ('front','rear'):
        posts=sorted(m['start'][2] for m in members if m.get('wall')==wall and m['role'] in ('gable_post','door_jamb'))
        expected=layout['gable_posts_m'][wall]
        check(len(posts)==len(expected) and all(close(a,b) for a,b in zip(posts,expected)),'gable post positions '+wall)
    check(sum(m['role']=='door_header' for m in members)==len(layout['doors']),'door count')
    for door in layout['doors']:
        header=by_id[door['header_member_id']];a,b=[by_id[i] for i in door['jamb_member_ids']]
        check(close(a['start'][2],door['left_m']) and close(b['start'][2],door['right_m']),'door jamb positions')
        check(close(header['start'][1],door['height_m']),'door height')
        check(close(header['end'][2]-header['start'][2],door['clear_width_m']),'door clear width')
        check(close(door['clear_height_m'],door['height_m']-layout['sections']['door_header'][1]/2000),'door clear height')
        for m in members:
            if m.get('wall')!=door['wall'] or m['role']!='gable_girt':continue
            crossing=m['start'][2]<header['end'][2]-1e-7 and m['end'][2]>header['start'][2]+1e-7
            if crossing:
                lower=m['start'][1]-layout['sections']['gable_girt'][1]/2000
                check(lower>=door['height_m']+layout['sections']['door_header'][1]/2000+.01-1e-7,'girt crosses opening or header')
    return True
