import copy
import json
from pathlib import Path

import pytest

import portal_bim.params.building_parameters as bp
import portal_bim.experiment.reading_baseline as rb

GEOMETRY = dict(span_m=18., eave_height_m=6., roof_slope=.08, frame_positions_m=[0., 5., 11.])


def prediction(geometry=GEOMETRY, protocol='full'):
    response = rb.response_template(protocol)
    if protocol == 'compact':
        response['prediction'] = copy.deepcopy(geometry)
        return response
    response['prediction']['parameters']['geometry'] = copy.deepcopy(geometry)
    for key, value in geometry.items():
        response['prediction']['provenance'][rb.PREFIX+key] = dict(
            source='unverified_prediction' if value is not None else 'unknown',
            references=['front: synthetic test value; not visually read'] if value is not None else [])
    return response


def fixture_source(root, count=2):
    """Tiny audited parameter package; uses real PNGs but no geometry generation."""
    from PIL import Image
    from tests.test_building_parameters import source
    root.mkdir()
    truth = bp.export_truth(source())
    manifest = dict(samples=[])
    hashes = {}
    for i in range(count):
        key = f'sample_{i:04d}'
        truth_path = root/key/'truth.json'
        bp.save(truth_path, truth)
        relative = truth_path.relative_to(root).as_posix()
        hashes[relative] = bp.sha(truth_path)
        images = []
        for view in rb.VIEWS:
            path = root/key/(view+'.png')
            Image.new('RGB', (20, 20), 'white').save(path)
            images.append(dict(view=view, variant='annotated', file=path.relative_to(root).as_posix(), sha256=bp.sha(path)))
        manifest['samples'].append(dict(sample_key=key, truth_file=relative, geometry_group_id='same-building', images=images))
    bp.save(root/'manifest.json', manifest)
    bp.save(root/'parameter_audit.json', dict(ok=True, manifest_sha256=bp.sha(root/'manifest.json'), truth_files_sha256=hashes))
    return root


def test_exact_unknown_missing_have_honest_denominators():
    exact = rb.score_case('case_0000', GEOMETRY, json.dumps(prediction()))
    unknown = rb.score_case('case_0001', GEOMETRY, json.dumps(rb.response_template()))
    missing = rb.score_case('case_0002', GEOMETRY, None)
    invalid = rb.score_case('case_0003', GEOMETRY, '{')
    summary = rb.aggregate([exact, unknown, missing, invalid])
    assert summary['all_core_accuracy'] == .25
    assert summary['field_accuracy_all'] == .25
    assert summary['submitted_count'] == 3
    assert summary['fields']['span_m']['accuracy_answered'] == 1.
    assert summary['fields']['span_m']['coverage'] == .25
    assert summary['fields']['span_m']['error_sample_count'] == 1
    assert rb.aggregate([unknown])['fields']['roof_slope']['mean_absolute_error'] is None
    assert exact['consistency']['status'] == 'not_checkable'


def test_prepare_prefers_engineering_and_rejects_incomplete_set(tmp_path):
    source=fixture_source(tmp_path/'source',count=1)
    manifest=bp.read(source/'manifest.json')
    images=manifest['samples'][0]['images']
    engineering=[]
    from PIL import Image
    for view in rb.VIEWS:
        path=source/'sample_0000'/f'engineering_{view}.png'
        Image.new('RGB',(30,20),'black').save(path)
        engineering.append(dict(view=view,variant='engineering',file=path.relative_to(source).as_posix(),sha256=bp.sha(path)))
    images.extend(engineering)
    def update_audit():
        bp.save(source/'manifest.json',manifest)
        audit=bp.read(source/'parameter_audit.json')
        audit['manifest_sha256']=bp.sha(source/'manifest.json')
        bp.save(source/'parameter_audit.json',audit)
    update_audit()
    rb.prepare(source,tmp_path/'experiment')
    for im in engineering:
        actual=tmp_path/'experiment/public/cases/case_0000'/f"{im['view']}.png"
        assert bp.sha(actual)==im['sha256']
    images.pop()
    update_audit()
    with pytest.raises(ValueError,match='three dimensioned views'):
        rb.prepare(source,tmp_path/'incomplete')


def test_axis_count_and_nonuniform_spacing_are_not_truncated_to_match():
    wrong = prediction()
    wrong['prediction']['parameters']['geometry']['frame_positions_m'] = [0., 5.5, 11.]
    field = rb.score_case('c', GEOMETRY, json.dumps(wrong))['fields']['frame_positions_m']
    assert field['frame_count_match'] and field['status'] == 'error'
    assert field['position_mae_m'] == pytest.approx(.5/3)
    assert field['bay_spacing_mae_m'] == .5
    wrong['prediction']['parameters']['geometry']['frame_positions_m'] = [0., 11.]
    field = rb.score_case('c', GEOMETRY, json.dumps(wrong))['fields']['frame_positions_m']
    assert not field['frame_count_match'] and field['absolute_error'] is None
    assert field['status'] == 'error'


def test_rounding_tolerance_and_percentage_units():
    response = prediction()
    response['prediction']['parameters']['geometry']['eave_height_m'] += .002
    response['prediction']['parameters']['geometry']['roof_slope'] += .0005
    assert rb.score_case('c', GEOMETRY, json.dumps(response))['all_core_correct']
    # 8 (800%) 远超坡度允许范围。core_geometry_v2 起，范围违反不再作废整份回复，
    # 而是把该字段记为 out_of_range：它不算正确，也不参与 MAE，但其余字段照常评分。
    response['prediction']['parameters']['geometry']['roof_slope'] = 8
    result = rb.score_case('c', GEOMETRY, json.dumps(response))
    assert result['format_valid'] and result['response_status'] == 'valid'
    assert result['fields']['roof_slope']['status'] == 'out_of_range'
    assert result['fields']['roof_slope']['prediction'] == 8
    assert result['fields']['roof_slope']['absolute_error'] is None
    assert result['fields']['roof_slope']['raw_deviation'] == pytest.approx(7.92)
    assert result['range_violations'][0]['field'] == 'roof_slope'
    assert result['range_violations'][0]['reason'] == 'above_supported_maximum'
    assert not result['all_core_correct']
    # 严格校验（提交与固定规则重建走这条路）仍然必须拒绝它。
    with pytest.raises(ValueError, match='outside supported range'):
        rb.validate_response(response)
    assert 'roof_slope' in str(rb.validate_response_with_violations(response)[1])


@pytest.mark.parametrize('text', ['{"a":1,"a":2}', '{"a":NaN}', '```json\n{}\n```', b'{"a":"\xff"}'])
def test_strict_json_does_not_repair_invalid_model_responses(text):
    with pytest.raises((ValueError, UnicodeError)):
        rb.strict_json(text)


def test_defaults_and_out_of_scope_predictions_cannot_be_scored():
    response = prediction()
    response['prediction']['parameters']['sections']['main_column'] = 'H400x200x8x12'
    response['prediction']['provenance']['/parameters/sections/main_column'] = dict(source='unverified_prediction', references=[])
    with pytest.raises(ValueError, match='Out-of-scope'):
        rb.validate_response(response)
    response = prediction()
    response['prediction']['provenance'][rb.PREFIX+'span_m']['source'] = 'template_default'
    with pytest.raises(ValueError, match='provenance'):
        rb.validate_response(response)


def test_observation_conflicts_are_detected_without_claiming_visual_validation():
    response = prediction()
    response['observations'] = [
        dict(view='front', quantity='ridge_height_m', value=6.72, evidence_text='synthetic elevation'),
        dict(view='plan', quantity='span_m', value=18., evidence_text='synthetic dimension'),
        dict(view='front', quantity='span_m', value=20., evidence_text='synthetic wrong dimension')]
    result = rb.score_case('c', GEOMETRY, json.dumps(response))
    assert result['all_core_correct']
    assert result['consistency']['status'] == 'conflict'
    assert {c['kind'] for c in result['consistency']['conflicts']} == {'observation_vs_prediction', 'observations_disagree'}
    assert result['consistency']['checked_observations'] == 3


def test_unknown_predictions_still_allow_conflicting_observations_to_be_reported():
    response = rb.response_template()
    response['observations'] = [dict(view=v, quantity='span_m', value=x, evidence_text='synthetic test')
                                for v, x in [('plan', 18.), ('front', 20.)]]
    result = rb.score_case('c', GEOMETRY, json.dumps(response))
    assert result['consistency']['status'] == 'conflict'
    assert result['consistency']['unchecked_observations'] == 2


@pytest.mark.parametrize('protocol', ['full', 'compact'])
def test_prepare_separates_answers_run_lifecycle_and_tamper_checks(tmp_path, protocol):
    source = fixture_source(tmp_path/'source')
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    rb.prepare(source, experiment, protocol)
    text = '\n'.join(p.read_text(encoding='utf-8') for p in (experiment/'public').rglob('*') if p.suffix in ('.json', '.md'))
    assert 'same-building' not in text and 'source_sample_key' not in text
    assert '"record_kind": "model_truth"' not in text and '"span_m": 18.0' not in text
    rb.init_run(experiment, run, 'synthetic-only', 'synthetic_test')
    raw = tmp_path/'raw.json'
    bp.save(raw, prediction(protocol=protocol))
    receipt = rb.submit(experiment, run, 'case_0000', raw)
    assert receipt['format_valid']
    with pytest.raises(ValueError, match='already recorded'):
        rb.submit(experiment, run, 'case_0000', raw)
    report = rb.score_run(experiment, run, tmp_path/'score')
    assert report['status'] == 'synthetic_test_only'
    assert report['summary']['all_core_accuracy'] == .5
    assert report['cases'][1]['response_status'] == 'missing'
    assert (tmp_path/'score/cases.csv').is_file()
    (run/'responses/case_0000.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='modified'):
        rb.score_run(experiment, run, tmp_path/'tamper-score')
    assert not (tmp_path/'tamper-score').exists()
    (experiment/'public/accidental_answer.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='added/missing'):
        rb.init_run(experiment, tmp_path/'leaky-run', 'test')


def test_invalid_submission_is_preserved_and_missing_runs_not_performance(tmp_path):
    source = fixture_source(tmp_path/'source', 1)
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    rb.prepare(source, experiment)
    rb.init_run(experiment, run, 'pending')
    assert rb.score_run(experiment, run, tmp_path/'pending')['status'] == 'awaiting_predictions'
    raw = tmp_path/'bad.json'
    raw.write_bytes(b'{"prediction": "\xff"}')
    receipt = rb.submit(experiment, run, 'case_0000', raw)
    assert not receipt['format_valid']
    assert (run/'responses/case_0000.json').read_bytes() == raw.read_bytes()
    assert rb.score_run(experiment, run, tmp_path/'score')['cases'][0]['response_status'] == 'invalid'


@pytest.mark.parametrize('protocol', ['full', 'compact'])
def test_reconstruction_uses_prediction_not_evaluator_answers(tmp_path, protocol):
    source = fixture_source(tmp_path/'source', 1)
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    rb.prepare(source, experiment, protocol)
    rb.init_run(experiment, run, 'synthetic', 'synthetic_test')
    response = prediction(dict(GEOMETRY, eave_height_m=6.5), protocol)
    raw = tmp_path/'response.json'
    bp.save(raw, response)
    rb.submit(experiment, run, 'case_0000', raw)
    # If reconstruction tries to use the answer file it will fail here.
    (experiment/'evaluator/answers.json').rename(experiment/'evaluator/answers.hidden')
    model = rb.rebuild_case(experiment, run, 'case_0000', tmp_path/'reconstructed')
    assert model['params']['eave_height'] == 6.5
    assert not model['layout']['doors']
    assert (tmp_path/'reconstructed/model.ifc').is_file()
    resolved = bp.read(tmp_path/'reconstructed/building_parameters.json')
    assert resolved['provenance'][rb.PREFIX+'eave_height_m']['source'] == 'unverified_prediction'
    assert resolved['provenance']['/parameters/sections/main_column']['source'] == 'template_default'
    with pytest.raises(ValueError, match='incomplete'):
        rb.resolved_for_preview(rb.response_template())
    bp.save(run/'responses/case_0000.json', prediction())
    with pytest.raises(ValueError, match='modified'):
        rb.rebuild_case(experiment, run, 'case_0000', tmp_path/'tampered-reconstruction')


def test_compact_expands_without_filling_unknowns_or_changing_observations():
    response = prediction(dict(GEOMETRY, eave_height_m=None), 'compact')
    response['observations'] = [
        dict(view='plan', quantity='span_m', value=18., evidence_text='transverse dimension: 18000 mm'),
        dict(view='front', quantity='eave_height_m', value=7., evidence_text='ambiguous elevation: 7.000'),
        dict(view='side', quantity='bay_spacings_m', value=[5., 6.], evidence_text='5000 / 6000 mm')]
    original = copy.deepcopy(response)
    doc = rb.validate_response(response)
    assert response == original
    assert doc['parameters']['geometry'] == response['prediction']
    assert doc['parameters']['sections'] == bp.empty_prediction()['parameters']['sections']
    assert doc['provenance'][rb.PREFIX+'eave_height_m'] == dict(source='unknown', references=[])
    assert doc['provenance'][rb.PREFIX+'span_m'] == dict(
        source='unverified_prediction', references=['plan: transverse dimension: 18000 mm'])
    assert doc['provenance'][rb.PREFIX+'frame_positions_m']['references'] == []
    assert rb.normalize_response(response)['observations'] == original['observations']


@pytest.mark.parametrize('geometry', [
    GEOMETRY, dict(GEOMETRY, roof_slope=8), dict(GEOMETRY, frame_positions_m=[0., 6., 11.]),
    dict(GEOMETRY, frame_positions_m=list(range(0, 30, 3))), dict.fromkeys(rb.FIELDS)])
def test_compact_and_full_have_same_numeric_scoring_and_conflict_checks(geometry):
    compact = prediction(geometry, 'compact')
    compact['observations'] = [dict(view='front', quantity='span_m', value=20., evidence_text='test dimension')]
    full = rb.normalize_response(compact)
    compact_score = rb.score_case('c', GEOMETRY, json.dumps(compact))
    full_score = rb.score_case('c', GEOMETRY, json.dumps(full))
    assert compact_score == full_score


@pytest.mark.parametrize('mutate', [
    lambda p: p['prediction'].pop('span_m'),
    lambda p: p['prediction'].update(sections={}),
    lambda p: p['prediction'].update(span_m='18'),
    lambda p: p['prediction'].update(span_m=True),
    lambda p: p['prediction'].update(frame_positions_m=[0, None, 11]),
    lambda p: p['prediction'].update(frame_positions_m=[]),
    lambda p: p['prediction'].update(frame_positions_m=[0, 6000]),
    lambda p: p.update(observations=[dict(view='front', quantity=[], value=18, evidence_text='x')]),
    lambda p: p.update(observations=[dict(view='front', quantity='span_m', value=18, evidence_text='')]),
    lambda p: p.update(schema_version='9.0'),
])
def test_compact_rejects_malformed_responses_without_repair(mutate):
    payload = prediction(protocol='compact')
    mutate(payload)
    original = copy.deepcopy(payload)
    with pytest.raises(ValueError):
        rb.validate_response(payload)
    assert payload == original


def test_protocol_mismatch_is_preserved_but_not_scored(tmp_path):
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    rb.prepare(fixture_source(tmp_path/'source', 1), experiment)
    assert rb.public_manifest(experiment)['response_schema_version'] == '2.0'
    assert not (experiment/'public/building_parameters.schema.json').exists()
    rb.init_run(experiment, run, 'synthetic', 'synthetic_test')
    raw = tmp_path/'legacy.json'
    bp.save(raw, prediction())
    receipt = rb.submit(experiment, run, 'case_0000', raw)
    assert not receipt['format_valid'] and 'version differs' in receipt['validation_error']
    assert (run/'responses/case_0000.json').read_bytes() == raw.read_bytes()
    report = rb.score_run(experiment, run, tmp_path/'score')
    assert report['cases'][0]['response_status'] == 'invalid'
    with pytest.raises(ValueError, match='version differs'):
        rb.rebuild_case(experiment, run, 'case_0000', tmp_path/'model')
