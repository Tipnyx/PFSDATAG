"""Validate engineering annotation values independently against sample geometry."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image


def validate_annotations(sample_dir, sample):
    errors = []
    folder = Path(sample_dir) / 'annotated'
    try:
        data = json.loads((folder / 'annotations.json').read_text(encoding='utf-8'))
        assert data['sample_id'] == sample['sample_id'], 'sample identity'
        assert set(data['sheets']) == {'plan', 'front', 'side'}, 'view set'
        p = sample['params']
        expected = {k: p[k] for k in ('span', 'bay_spacing', 'eave_height', 'ridge_height')}
        expected['total_length'] = p['bay_spacing'] * p['n_bays']
        members = {m['id']: m for m in sample['members']}
        for name, stem in [('plan', 'plan'), ('front', 'front_elevation'), ('side', 'side_elevation')]:
            sheet = data['sheets'][name]
            with Image.open(folder / (stem + '.png')) as im:
                assert im.size == (2400, 1800), 'PNG size'
                im.verify()
            svg = ET.parse(folder / (stem + '.svg')).getroot()
            assert svg.tag.endswith('svg') and len(list(svg.iter())) > 20, 'SVG empty'
            dimensions = sheet['dimensions']
            assert len(dimensions) == (3 if name == 'front' else p['n_bays'] + (p['n_bays'] > 1) + (1 if name == 'plan' else 2)), 'dimension count'
            texts = [x['text'] for x in sheet['primitives'] if x['kind'] == 'text']
            for d in dimensions:
                a, b = d['endpoints_view_m']
                value = abs(b[d['axis']] - a[d['axis']])
                assert math.isclose(value, expected[d['source']], abs_tol=1e-7), 'dimension geometry'
                assert math.isclose(d['value_m'], value, abs_tol=1e-7), 'dimension value'
                assert abs(float(d['displayed_text']) - 1000 * value) <= .000501, 'dimension text'
                assert d['display_unit'] == 'mm' and d['displayed_text'] in texts, 'dimension primitive'
            heights = {0., p['eave_height'], p['ridge_height']}
            heights.update(m['start'][1] for m in members.values() if m['role'] == 'wall_girt')
            assert {x['value_m'] for x in sheet['levels']} == (set() if name == 'plan' else heights), 'level set'
            for level in sheet['levels']:
                assert abs(float(level['displayed_text']) - level['value_m']) <= .000501, 'level text'
                assert level['point_view_m'][1] == level['value_m'], 'level position'
            ids = []
            for group in sheet['schedule']:
                for mid in group['member_ids']:
                    assert members[mid]['section'] == group['section'] and members[mid]['type'] == group['type'], 'schedule membership'
                    ids.append(mid)
            assert len(ids) == len(set(ids)) and set(ids) == set(members), 'schedule coverage'
            for label in sheet['labels']:
                assert members[label['member_id']]['section'] == label['section'], 'label identity'
    except (OSError, ValueError, KeyError, TypeError, AssertionError, ET.ParseError) as exc:
        errors.append('Annotation audit: ' + str(exc))
    return errors
