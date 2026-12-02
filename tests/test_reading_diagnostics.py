import csv
import json

import pytest

from portal_bim.experiment import reading_baseline as rb
from portal_bim.experiment import reading_diagnostics as rd
from tests.test_reading_baseline import GEOMETRY, fixture_source, prediction


def diagnose(raw, version='2.0'):
    baseline = rb.score_case('case_0000', GEOMETRY, raw, expected_version=version)
    return rd.diagnose_case('case_0000', GEOMETRY, raw, baseline, expected_version=version)


@pytest.mark.parametrize('fence', ['json', 'JSON', ''])
def test_complete_outer_fence_is_removed_without_changing_values(fence):
    payload = prediction(protocol='compact')
    body = json.dumps(payload)
    raw = f'\ufeff  ```{fence}\r\n{body}\r\n```  '.encode('utf-8')
    parsed, status = rd.parse_response(raw)
    assert parsed == payload and status == 'markdown_fence_removed'
    result = diagnose(raw)
    assert not result['strict_protocol_valid']
    assert result['normalized_protocol_valid'] and result['all_core_correct']
    assert result['original_case_status'] == 'invalid'
    assert all(v['raw_prediction'] == GEOMETRY[f] for f, v in result['fields'].items())


@pytest.mark.parametrize('raw', [
    'Answer:\n```json\n{}\n```', '```json\n{}\n```\nExplanation',
    '```json\n{}\n```\n```json\n{}\n```', '```json\n{"prediction":',
    '{"a":1,"a":2}', '```json\n{"a":1,"a":2}\n```',
    '{"a":NaN}', '{"a":1e999}', b'{"a":"\xff"}',
])
def test_diagnostic_parser_does_not_repair_or_choose_between_answers(raw):
    with pytest.raises(ValueError):
        rd.parse_response(raw)


@pytest.mark.parametrize('protocol,version', [('compact', '2.0'), ('full', '1.0')])
def test_bad_axes_and_observations_do_not_hide_other_fields(protocol, version):
    axes = [i * 5000 for i in range(10)]
    payload = prediction(dict(GEOMETRY, eave_height_m=1.1, frame_positions_m=axes), protocol)
    payload['observations'] = [dict(view='plan', quantity='frame_positions_m', value=axes, evidence_text='test')]
    result = diagnose(json.dumps(payload), version)
    assert result['original_case_status'] == 'invalid'
    assert result['fields']['span_m']['status'] == 'correct'
    assert result['fields']['roof_slope']['status'] == 'correct'
    assert result['fields']['eave_height_m']['status'] == 'constraint_violation'
    assert result['fields']['eave_height_m']['raw_prediction'] == 1.1
    assert result['fields']['frame_positions_m']['raw_prediction'] == axes
    assert '10 items' in result['fields']['frame_positions_m']['errors'][0]
    assert '10 items' in result['observation_issues'][0]['error']
    assert not result['all_core_correct']


def test_null_missing_wrong_type_and_unparsed_have_distinct_statuses():
    payload = prediction(protocol='compact')
    del payload['prediction']['span_m']
    payload['prediction']['eave_height_m'] = None
    payload['prediction']['frame_positions_m'] = '0,5,11'
    payload['observations'] = [dict(view='front', quantity='eave_height_m', value=6, evidence_text='6000 mm')]
    result = diagnose(json.dumps(payload))
    assert result['fields']['span_m']['status'] == 'missing_field'
    assert not result['fields']['span_m']['prediction_present']
    assert result['fields']['eave_height_m']['status'] == 'unknown'
    assert result['fields']['eave_height_m']['prediction_present']
    assert result['fields']['frame_positions_m']['status'] == 'invalid_type'
    assert result['fields']['frame_positions_m']['raw_prediction'] == '0,5,11'
    assert result['fields']['roof_slope']['status'] == 'correct'
    assert all(f['status'] == 'unparsed' for f in diagnose('{')['fields'].values())
    assert all(f['status'] == 'missing_response' for f in diagnose(None)['fields'].values())


@pytest.mark.parametrize('value,status', [
    ('18', 'invalid_type'), (True, 'invalid_type'), (18000, 'constraint_violation'),
    (18.001, 'correct'), (19., 'error')])
def test_no_unit_conversion_type_coercion_or_tolerance_change(value, status):
    payload = prediction(dict(GEOMETRY, span_m=value), 'compact')
    result = diagnose(json.dumps(payload))
    field = result['fields']['span_m']
    assert field['status'] == status
    assert field['raw_prediction'] == value
    assert result['fields']['roof_slope']['status'] == 'correct'


def test_protocol_mismatch_is_not_silently_reinterpreted():
    result = diagnose(json.dumps(prediction(protocol='full')), '2.0')
    assert result['response_issues'] == ['Response schema version differs from experiment']
    assert all(v['status'] == 'unavailable' for v in result['fields'].values())
    assert not result['all_core_correct']


def test_score_writes_diagnostics_and_preserves_raw_data_and_original_scores(tmp_path):
    experiment, run, output = tmp_path/'experiment', tmp_path/'run', tmp_path/'score'
    rb.prepare(fixture_source(tmp_path/'source', 2), experiment)
    rb.init_run(experiment, run, 'synthetic', 'synthetic_test')
    payload = prediction(protocol='compact')
    raw = ('```json\n' + json.dumps(payload) + '\n```').encode('utf-8')
    raw_file = tmp_path/'raw.json'
    raw_file.write_bytes(raw)
    rb.submit(experiment, run, 'case_0000', raw_file)
    before = {p: rb.bp.sha(p) for p in experiment.rglob('*') if p.is_file()}
    before.update({p: rb.bp.sha(p) for p in run.rglob('*') if p.is_file()})
    expected = rb.aggregate([rb.score_case('case_0000', GEOMETRY, raw), rb.score_case('case_0001', GEOMETRY, None)])
    report = rb.score_run(experiment, run, output)
    assert report['summary'] == expected
    assert all(rb.bp.sha(p) == digest for p, digest in before.items())
    assert (run/'responses/case_0000.json').read_bytes() == raw
    diagnostic = rb.read(output/'diagnostics.json')
    assert diagnostic['status'] == 'synthetic_test_only'
    assert diagnostic['summary']['strict_protocol_valid_count'] == 0
    assert diagnostic['summary']['normalized_protocol_valid_count'] == 1
    assert diagnostic['summary']['fields']['span_m']['accuracy_all'] == .5
    assert diagnostic['cases'][0]['response_sha256'] == rb.bp.sha(raw_file)
    with (output/'field_diagnostics.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    span = rows[0]
    assert span['field_status'] == 'correct' and span['raw_prediction'] == '18.0'
    assert span['original_field_status'] == 'invalid'
    assert rows[4]['field_status'] == 'missing_response'
    assert (output/'DIAGNOSTICS.md').is_file()
