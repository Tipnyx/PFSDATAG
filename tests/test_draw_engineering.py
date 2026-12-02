import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from portal_bim.drawing.draw_engineering import build_engineering_sheet, export_preview, validate_sheet, render_engineering_sheet, segments_hit_box
except ImportError:
    from draw_engineering import build_engineering_sheet, export_preview, validate_sheet, render_engineering_sheet, segments_hit_box


def fixture():
    members=[]
    def add(mid,role,start,end,wall=None):
        members.append(dict(id=mid,ifc_guid='guid_'+mid,role=role,type='column' if role.endswith('column') else 'beam',
                            section='H400x200x8x12',start=start,end=end,wall=wall,frame_index=None))
    for x in (0,10):
        for z in (-5,5):
            add(f'column_{x}_{z}','main_column',[x,0,z],[x,4.5,z])
        add(f'beam_left_{x}','rafter',[x,4.5,-5],[x,5.5,0])
        add(f'beam_right_{x}','rafter',[x,5.5,0],[x,4.5,5])
    for z in (-2,-1,1,2):
        add(f'front_post_{z}','door_jamb' if abs(z)==1 else 'gable_post',[-.2,0,z],[-.2,4.6,z],'front')
    for z in (-3,3):
        add(f'rear_post_{z}','gable_post',[10.2,0,z],[10.2,4.6,z],'rear')
    for h in (1.4,2.8,4.2,4.4):
        add(f'girt_{h}','gable_girt',[-.2,h,-5],[-.2,h,5],'front')
    sample=dict(sample_id=0,members=members,params=dict(span=10,eave_height=4.5,ridge_height=5.5,roof_slope=.2),
                layout=dict(transverse_axes_m=[-5,5],doors=[dict(id='front_door',wall='front',center_m=0,clear_width_m=1.8,clear_height_m=3)]))
    projected=[dict(member_id=m['id'],ifc_guid=m['ifc_guid'],edges=[dict(visibility='visible',points_m=[[m['start'][2],m['start'][1]],[m['end'][2],m['end'][1]]])]) for m in members]
    view=dict(view='front',members=projected,hidden_edges_drawn=False)
    return sample,view


class EngineeringDrawingTests(unittest.TestCase):
    def setUp(self):
        self.sample,self.view=fixture()

    def test_front_chain_uses_gable_and_jamb_positions_not_rear_wall(self):
        sheet=build_engineering_sheet(self.view,self.sample)
        chain=[d for d in sheet['dimensions'] if d['source'].startswith('front_post_spacing_')]
        self.assertEqual([d['displayed_text'] for d in chain],['3000','1000','2000','1000','3000'])
        self.assertAlmostEqual(sum(d['value_m'] for d in chain),10)
        self.assertNotIn(-3,[d['endpoints_view_m'][0][0] for d in chain])

    def test_close_levels_keep_true_height_and_common_symbol_column(self):
        sheet=build_engineering_sheet(self.view,self.sample)
        t=np.array(sheet['view_to_sheet'])
        wall_levels=[l for l in sheet['levels'] if l['source']!='rafter_ridge_axis']
        self.assertEqual(len({l['symbol_tip_sheet'][0] for l in wall_levels}),1)
        for l in wall_levels:
            self.assertAlmostEqual(l['symbol_tip_sheet'][1],(t@[*l['point_view_m'],1])[1])

    def test_clear_opening_is_not_axis_spacing(self):
        sheet=build_engineering_sheet(self.view,self.sample)
        clear=next(d for d in sheet['dimensions'] if d['source']=='front_door_clear_width')
        self.assertEqual(clear['displayed_text'],'1800')
        self.assertEqual(clear['reference'],'opening_clear_faces')

    def test_geometry_and_source_data_are_preserved(self):
        original=json.dumps([self.sample,self.view],sort_keys=True)
        sheet=build_engineering_sheet(self.view,self.sample)
        drawn=[p for p in sheet['primitives'] if p['layer']=='geometry']
        self.assertEqual(len(drawn),len(self.view['members']))
        inverse=np.linalg.inv(np.array(sheet['view_to_sheet']))
        for p,m in zip(drawn,self.view['members']):
            self.assertEqual(p['member_id'],m['member_id'])
            for actual,expected in zip(p['points'],m['edges'][0]['points_m']):
                np.testing.assert_allclose((inverse@[*actual,1])[:2],expected,atol=1e-10)
        self.assertEqual(original,json.dumps([self.sample,self.view],sort_keys=True))

    def test_wrong_identity_is_rejected(self):
        self.view['members'][0]['ifc_guid']='wrong'
        with self.assertRaisesRegex(ValueError,'identity'):
            build_engineering_sheet(self.view,self.sample)

    def test_corrupted_dimensions_and_levels_are_detected(self):
        sheet=build_engineering_sheet(self.view,self.sample)
        validate_sheet(sheet)
        corrupt=copy.deepcopy(sheet)
        corrupt['dimensions'][0]['displayed_text']='12345'
        with self.assertRaisesRegex(ValueError,'Dimension mismatch'):
            validate_sheet(corrupt)
        corrupt=copy.deepcopy(sheet)
        corrupt['levels'][0]['symbol_tip_sheet'][1]+=3
        with self.assertRaisesRegex(ValueError,'actual height'):
            validate_sheet(corrupt)

    def test_original_sample_and_existing_outputs_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample=Path(tmp)/'source';sample.mkdir()
            for out in (sample,sample/'annotated'):
                with self.assertRaisesRegex(ValueError,'outside'):
                    export_preview(sample,out)
            out=Path(tmp)/'preview';out.mkdir();(out/'existing.txt').write_text('keep')
            with self.assertRaisesRegex(ValueError,'empty'):
                export_preview(sample,out)
            self.assertEqual((out/'existing.txt').read_text(),'keep')

    def test_renderer_rejects_text_over_structural_line(self):
        sheet=build_engineering_sheet(self.view,self.sample)
        line=next(p for p in sheet['primitives'] if p['layer']=='geometry')
        midpoint=((np.array(line['points'][0])+line['points'][1])/2).tolist()
        sheet['primitives'].append(dict(kind='text',layer='annotation',point=midpoint,text='TEST',size=16,rotation=0,anchor='center'))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'geometry collisions'):
                render_engineering_sheet(sheet,Path(tmp)/'blocked')
            self.assertFalse((Path(tmp)/'blocked.png').exists())

    def test_level_symbols_stay_clear_of_structure(self):
        sheet=build_engineering_sheet(self.view,self.sample)
        geometry=np.array([[a,b] for p in sheet['primitives'] if p['kind']=='line' and p['layer']=='geometry' for a,b in zip(p['points'],p['points'][1:])])
        for p in sheet['primitives']:
            if p.get('annotation_kind')=='level_symbol':
                points=np.array(p['points'])
                self.assertFalse(segments_hit_box(geometry,[*points.min(0),*points.max(0)]))


if __name__=='__main__':
    unittest.main()


def test_short_on_sheet_doors_keep_width_and_height_legible(tmp_path):
    sample,_=fixture()
    sample['members']=[m for m in sample['members'] if m['role'] in ('main_column','rafter')]
    for m in sample['members']:
        for p in (m['start'],m['end']):
            p[2]*=3.53
            p[1]=7.0004 if p[2]==0 else (4.6 if p[1]>0 else 0)
    sample['params']=dict(span=35.3,eave_height=4.6,ridge_height=7.0004,roof_slope=.136)
    sample['layout']=dict(transverse_axes_m=[-17.65,17.65],doors=[
        dict(id='front1',wall='front',center_m=-8.119,clear_width_m=3.11,clear_height_m=2.77),
        dict(id='front2',wall='front',center_m=8.119,clear_width_m=2.87,clear_height_m=2.75)])
    projected=[dict(member_id=m['id'],ifc_guid=m['ifc_guid'],edges=[dict(visibility='visible',
                points_m=[[m['start'][2],m['start'][1]],[m['end'][2],m['end'][1]]])]) for m in sample['members']]
    view=dict(view='front',members=projected,hidden_edges_drawn=False)
    original=json.dumps([sample,view],sort_keys=True)
    sheet=build_engineering_sheet(view,sample)
    clear={d['source']:d['displayed_text'] for d in sheet['dimensions'] if d['reference']=='opening_clear_faces'}
    assert clear=={'front1_clear_width':'3110','front1_clear_height':'2770','front2_clear_width':'2870','front2_clear_height':'2750'}
    assert validate_sheet(sheet)['dimension_values_verified']
    assert render_engineering_sheet(sheet,tmp_path/'doors')['text_collisions']==0
    assert json.dumps([sample,view],sort_keys=True)==original


def test_adjacent_short_wall_dimensions_stagger_without_changing_values(tmp_path):
    sample,_=fixture()
    sample['members']=[m for m in sample['members'] if m['role'] in ('main_column','rafter')]
    for m in sample['members']:
        for p in (m['start'],m['end']):
            p[0]*=4.702
            p[2]*=3.51
            p[1]=6.5179 if p[2]==0 else (5.5 if p[1]>0 else 0)
    sample['params']=dict(span=35.1,eave_height=5.5,ridge_height=6.5179,roof_slope=.058)
    for i,h in enumerate((1.1,2.1,2.6,3.1,4.1)):
        sample['members'].append(dict(id=f'girt_{i}',ifc_guid=f'wall_{i}',role='wall_girt',section='C180x70x20x2.5',
                                     start=[0,h,-17.55],end=[47.02,h,-17.55]))
    projected=[dict(member_id=m['id'],ifc_guid=m['ifc_guid'],edges=[dict(visibility='visible',
                points_m=[[m['start'][0],m['start'][1]],[m['end'][0],m['end'][1]]])]) for m in sample['members']]
    view=dict(view='side',members=projected,hidden_edges_drawn=False)
    sheet=build_engineering_sheet(view,sample)
    short=[d for d in sheet['dimensions'] if d['source'].startswith('girt_level_gap') and d['displayed_text']=='500']
    assert len(short)==2 and short[0]['text_position_sheet'][0]!=short[1]['text_position_sheet'][0]
    assert sum(d['value_m'] for d in sheet['dimensions'] if d['source'].startswith('girt_level_gap'))==5.5
    assert render_engineering_sheet(sheet,tmp_path/'short_chain')['text_collisions']==0


def test_raster_size_matches_declared_pixels_for_fractional_inches(tmp_path):
    from PIL import Image
    sheet=dict(view='front',sheet_size=[1170,597],primitives=[dict(kind='text',layer='annotation',
              point=[500,300],text='1791',size=10,rotation=0,anchor='center')])
    render_engineering_sheet(sheet,tmp_path/'exact_size')
    with Image.open(tmp_path/'exact_size.png') as image:
        assert image.size==(3510,1791)


def test_door_width_label_avoids_superimposed_rear_post(tmp_path):
    sample,view=fixture()
    sample['members'].append(dict(id='rear_central_post',ifc_guid='rear_central_post_guid',
        role='gable_post',section='RHS200x100x6',wall='rear',frame_index=None,
        start=[10.2,0,0],end=[10.2,4.6,0]))
    view['members'].append(dict(member_id='rear_central_post',ifc_guid='rear_central_post_guid',
        edges=[dict(visibility='visible',points_m=[[0,0],[0,4.6]])]))
    original=json.dumps([sample,view],sort_keys=True)
    sheet=build_engineering_sheet(view,sample)
    dimension=next(d for d in sheet['dimensions'] if d['source']=='front_door_clear_width')
    assert dimension['displayed_text']=='1800'
    assert dimension['endpoints_view_m']==[[-.9,0],[.9,0]]
    assert dimension['reference']=='opening_clear_faces'
    centre=(np.array(sheet['view_to_sheet'])@[0,0,1])[0]
    assert abs(dimension['text_position_sheet'][0]-centre)>10
    assert validate_sheet(sheet)['dimension_values_verified']
    check=render_engineering_sheet(sheet,tmp_path/'door_rear_post')
    assert check['text_collisions']==check['text_geometry_collisions']==0
    assert json.dumps([sample,view],sort_keys=True)==original


def test_pitch_notes_move_clear_of_projected_purlins(tmp_path):
    sample,view=fixture()
    baseline=build_engineering_sheet(view,sample)
    inverse=np.linalg.inv(np.array(baseline['view_to_sheet']))
    notes=[p for p in baseline['primitives'] if p['kind']=='text' and p['text'].endswith('%')]
    for i,note in enumerate(notes):
        z,h=(inverse@[*note['point'],1])[:2]
        mid=f'tall_purlin_{i}'
        sample['members'].append(dict(id=mid,ifc_guid=mid,role='roof_purlin',section='C220x75x20x2.5',
            start=[0,h,z],end=[10,h,z]))
        view['members'].append(dict(member_id=mid,ifc_guid=mid,edges=[dict(visibility='visible',
            points_m=[[z-.03,h-.11],[z-.03,h+.11],[z+.03,h+.11],[z+.03,h-.11]])]))
    sheet=build_engineering_sheet(view,sample)
    moved=[p for p in sheet['primitives'] if p['kind']=='text' and p['text'].endswith('%')]
    assert [p['text'] for p in moved]==[p['text'] for p in notes]
    check=render_engineering_sheet(sheet,tmp_path/'pitch_purlins')
    assert check['text_geometry_collisions']==check['text_collisions']==0


def test_section_label_box_contains_rendered_multiplication_signs():
    from portal_bim.drawing.draw_engineering import Sheet
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.font_manager import FontProperties
    font_path=Path('C:/Windows/Fonts/simfang.ttf')
    if not font_path.exists():
        import pytest
        pytest.skip('Engineering drawing font is not installed')
    fig=Figure(figsize=(4,4),dpi=216)
    canvas=FigureCanvasAgg(fig)
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,288);ax.set_ylim(288,0)
    value='GJL1\nH350×250×8×12'
    artist=ax.text(144,144,value,fontproperties=FontProperties(fname=str(font_path)),
                   fontsize=10,ha='center',va='center',linespacing=1.25)
    canvas.draw()
    actual=artist.get_window_extent(canvas.get_renderer())
    estimated=Sheet(np.eye(3),288,288).text_box([144,144],value)
    assert estimated[0]<=actual.x0/3 and estimated[2]>=actual.x1/3
    assert estimated[1]<=288-actual.y1/3 and estimated[3]>=288-actual.y0/3
