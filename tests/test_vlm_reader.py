import json

import pytest

from portal_bim.experiment import reading_baseline as rb
from portal_bim.experiment import vlm_reader as vr
from portal_bim.experiment import reading_diagnostics as rd
from tests.test_reading_baseline import fixture_source, prediction


@pytest.mark.parametrize('protocol', ['compact', 'full'])
def test_client_sends_selected_protocol_and_submits_reply(tmp_path, monkeypatch, protocol):
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    rb.prepare(fixture_source(tmp_path/'source', 1), experiment, protocol)
    # The API client can work with the public package alone.
    (experiment/'evaluator/answers.json').rename(experiment/'evaluator/answers.hidden')
    raw = json.dumps(prediction(protocol=protocol))
    calls = []

    def fake_chat(base_url, api_key, model, messages, *args):
        calls.append(messages)
        content = messages[0]['content']
        text = content[0]['text']
        assert len([part for part in content if part['type'] == 'image_url']) == 3
        if protocol == 'compact':
            assert 'provenance' not in text and 'sections' not in text
            assert 'schema_version="2.0"' in text
        else:
            assert '不要省略 provenance' in text
        return raw, 200, {}

    monkeypatch.setattr(vr, 'post_chat', fake_chat)
    args = ['run', str(experiment), str(run), '--base-url', 'http://localhost:8000/v1', '--model', 'test-model']
    assert vr.main(args) == 0
    assert len(calls) == 1
    assert (run/'responses/case_0000.json').read_text(encoding='utf-8') == raw
    assert rb.read(run/'receipts/case_0000.json')['format_valid']
    assert vr.main(args) == 0
    assert len(calls) == 1  # Resume does not overwrite an existing response.


def test_dry_run_needs_no_api_key_and_does_not_call_service(tmp_path, monkeypatch):
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    rb.prepare(fixture_source(tmp_path/'source', 1), experiment)
    monkeypatch.delenv('COMPACT_TEST_KEY', raising=False)

    def fail(*args):
        pytest.fail('dry-run must not call a model service')

    monkeypatch.setattr(vr, 'post_chat', fail)
    assert vr.main(['run', str(experiment), str(run), '--base-url', 'https://example.invalid/v1',
                    '--model', 'test-model', '--api-key-env', 'COMPACT_TEST_KEY', '--dry-run']) == 0
    assert not run.exists()


@pytest.mark.parametrize('mode', ['fenced', 'bad_axes', 'truncated', 'full_bad_structure'])
def test_run_processes_replies_without_reference_answers(tmp_path, monkeypatch, capsys, mode):
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    protocol = 'full' if mode == 'full_bad_structure' else 'compact'
    rb.prepare(fixture_source(tmp_path/'source', 1), experiment, protocol)
    (experiment/'evaluator/answers.json').rename(experiment/'evaluator/answers.hidden')
    payload = prediction(protocol=protocol)
    if mode == 'bad_axes':
        payload['prediction']['frame_positions_m'] = list(range(0, 50, 5))
        payload['prediction']['eave_height_m'] = 1.1
        payload['observations'] = [dict(view='plan', quantity='frame_positions_m',
                                        value=list(range(10)), evidence_text='test')]
    if mode == 'full_bad_structure':
        payload['prediction']['parameters']['geometry'] = None
    raw = '```json\n' + json.dumps(payload) + '\n```'
    if mode == 'truncated':
        raw = raw[:40]
    monkeypatch.setattr(vr, 'post_chat', lambda *a: (raw, 200, {}))
    assert vr.main(['run', str(experiment), str(run), '--base-url', 'http://localhost/v1', '--model', 'test']) == 0
    log = capsys.readouterr().out
    assert (run/'responses/case_0000.json').read_bytes() == raw.encode('utf-8')
    assert (run/'replies/case_0000.json').read_bytes() == raw.encode('utf-8')
    record = rb.read(run/'processing/case_0000.json')
    assert not record['strict_protocol_valid']
    assert 'target' not in json.dumps(record)
    if mode == 'truncated':
        assert 'JSON解析失败' in log
        assert not (run/'normalized/case_0000.json').exists()
    else:
        assert '已去除外层代码块' in log
        assert rb.read(run/'normalized/case_0000.json') == payload
        assert record['normalized_protocol_valid'] == (mode == 'fenced')
    if mode == 'bad_axes':
        assert '轴线列表10项' in log and '檐高违反取值约束' in log
        assert record['fields']['span_m']['status'] == 'valid'
        assert record['fields']['frame_positions_m']['raw_prediction'] == list(range(0, 50, 5))


def test_offline_processing_is_idempotent_and_agrees_with_scoring(tmp_path, monkeypatch, capsys):
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    rb.prepare(fixture_source(tmp_path/'source', 2), experiment)
    rb.init_run(experiment, run, 'test', 'synthetic_test')
    raw = '```json\n' + json.dumps(prediction(protocol='compact')) + '\n```'
    path = tmp_path/'response.json'
    path.write_text(raw, encoding='utf-8')
    rb.submit(experiment, run, 'case_0000', path)
    original = {p: rb.bp.sha(p) for p in experiment.rglob('*') if p.is_file()}
    original.update({p: rb.bp.sha(p) for p in run.rglob('*') if p.is_file()})
    (experiment/'evaluator/answers.json').rename(experiment/'evaluator/answers.hidden')
    def fail(*args):
        pytest.fail('Offline processing must not call the model or load an API key')
    monkeypatch.setattr(vr, 'post_chat', fail)
    monkeypatch.setattr(vr, 'load_api_key', fail)
    command = ['process', str(experiment), str(run)]
    assert vr.main(command) == 0
    assert '无回复 1' in capsys.readouterr().out
    first = (run/'processing/case_0000.json').read_bytes()
    assert vr.main(command) == 0
    assert (run/'processing/case_0000.json').read_bytes() == first
    assert not (run/'processing/case_0001.json').exists()
    (experiment/'evaluator/answers.hidden').rename(experiment/'evaluator/answers.json')
    assert all(rb.bp.sha(p) == digest for p, digest in original.items())
    report = rb.score_run(experiment, run, tmp_path/'scores')
    diag = rb.read(tmp_path/'scores/diagnostics.json')['cases'][0]
    inspected = rb.read(run/'processing/case_0000.json')
    assert diag['parse_status'] == inspected['parse_status']
    assert diag['strict_protocol_valid'] == inspected['strict_protocol_valid']
    for field in rb.FIELDS:
        assert diag['fields'][field]['raw_prediction'] == inspected['fields'][field]['raw_prediction']
        assert diag['fields'][field]['status'] == 'correct'
        assert inspected['fields'][field]['status'] == 'valid'
    assert report['summary']['format_valid_count'] == 0
    # Cached processing files cannot silently conceal modified normalized data.
    rb.bp.save(run/'normalized/case_0000.json', {})
    with pytest.raises(SystemExit):
        vr.main(command)


def test_no_submit_can_be_processed_and_later_submitted_without_a_second_call(tmp_path, monkeypatch):
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    rb.prepare(fixture_source(tmp_path/'source', 1), experiment)
    raw = '```json\n' + json.dumps(prediction(protocol='compact')) + '\n```'
    calls = []
    def fake(*args):
        calls.append(1)
        return raw, 200, {}
    monkeypatch.setattr(vr, 'post_chat', fake)
    args = ['run', str(experiment), str(run), '--base-url', 'http://localhost/v1', '--model', 'test']
    assert vr.main(args + ['--no-submit']) == 0
    assert (run/'normalized/case_0000.json').exists()
    assert not (run/'responses/case_0000.json').exists()
    assert vr.main(args) == 0
    assert len(calls) == 1
    assert (run/'responses/case_0000.json').read_text(encoding='utf-8') == raw


def test_rebuild_accepts_only_format_normalization_and_records_it(tmp_path):
    experiment, run = tmp_path/'experiment', tmp_path/'run'
    rb.prepare(fixture_source(tmp_path/'source', 1), experiment)
    rb.init_run(experiment, run, 'test', 'synthetic_test')
    raw = '```json\n' + json.dumps(prediction(protocol='compact')) + '\n```'
    path = tmp_path/'response.json'
    path.write_text(raw, encoding='utf-8')
    rb.submit(experiment, run, 'case_0000', path)
    (experiment/'evaluator/answers.json').rename(experiment/'evaluator/answers.hidden')
    model = rb.rebuild_case(experiment, run, 'case_0000', tmp_path/'model')
    assert model['params']['span'] == 18.
    provenance = rb.read(tmp_path/'model/baseline_provenance.json')
    assert provenance['response_normalization'] == 'markdown_fence_removed'
    assert provenance['raw_response_sha256'] == rb.bp.sha(path)
    invalid = prediction(protocol='compact')
    invalid['prediction']['eave_height_m'] = 1.1
    normalized, _ = rd.parse_response('```json\n' + json.dumps(invalid) + '\n```')
    with pytest.raises(ValueError, match='outside supported range'):
        rb.resolved_for_preview(normalized)
