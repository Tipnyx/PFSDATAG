import json

import pytest

from portal_bim.experiment import reading_baseline as rb
from portal_bim.experiment import vlm_reader as vr
from tests.test_reading_baseline import fixture_source, prediction


class FakeResponse:
    status = 200

    def __init__(self, payload):
        self.raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return self.raw


@pytest.mark.parametrize('flags,thinking,effort,temperature', [
    ([], 'enabled', 'high', None),
    (['--reasoning-effort', 'low'], 'enabled', 'low', None),
    (['--no-thinking'], 'disabled', None, 0.0),
])
def test_deepseek_wire_format_scoring_and_resume(tmp_path, monkeypatch, flags, thinking, effort, temperature):
    experiment, run = tmp_path / 'experiment', tmp_path / 'run'
    rb.prepare(fixture_source(tmp_path / 'source', 1), experiment)
    # The API client must continue to work without access to reference answers.
    (experiment / 'evaluator/answers.json').rename(experiment / 'evaluator/answers.hidden')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-deepseek-key')
    monkeypatch.setenv('VLM_API_KEY', 'wrong-provider-key')
    answer = '```json\n' + json.dumps(prediction(protocol='compact')) + '\n```'
    api_payload = dict(model='deepseek-v4.1-flash-1017',
                       choices=[dict(message=dict(content=answer, reasoning_content='Separate analysis, not JSON'),
                                     finish_reason='stop')],
                       usage=dict(prompt_tokens=1000, completion_tokens=200,
                                  completion_tokens_details=dict(reasoning_tokens=120)))
    calls = []

    def urlopen(request, timeout):
        body = json.loads(request.data)
        calls.append(body)
        assert request.full_url == 'https://api.deepseek.com/chat/completions'
        assert request.get_header('Authorization') == 'Bearer test-deepseek-key'
        assert body['model'] == 'deepseek-flash'
        assert body['thinking'] == {'type': thinking}
        assert body.get('reasoning_effort') == effort
        assert 'enable_thinking' not in body
        assert body['max_tokens'] == 16384
        if temperature is None:
            assert 'temperature' not in body
        else:
            assert body['temperature'] == temperature
        images = body['messages'][0]['content'][1:]
        assert len(images) == 3
        assert all(im['image_url']['detail'] == 'original' for im in images)
        assert all(im['image_url']['url'].startswith('data:image/png;base64,') for im in images)
        return FakeResponse(api_payload)

    monkeypatch.setattr(vr.urllib.request, 'urlopen', urlopen)
    command = ['run', str(experiment), str(run), '--provider', 'deepseek'] + flags
    assert vr.main(command) == 0
    assert (run / 'replies/case_0000.json').read_bytes() == answer.encode('utf-8')
    assert rb.read(run / 'normalized/case_0000.json') == prediction(protocol='compact')
    assert rb.read(run / 'api_responses/case_0000.json') == api_payload
    settings = rb.read(run / 'run.json')['settings']
    assert settings['temperature'] == temperature
    assert settings['extra_body']['thinking']['type'] == thinking
    assert settings['model'] == 'deepseek-flash'
    assert 'test-deepseek-key' not in json.dumps(settings)
    log = json.loads((run / 'replies/_log.jsonl').read_text(encoding='utf-8'))
    assert log['response_model'] == api_payload['model']
    assert log['usage'] == api_payload['usage']
    assert log['finish_reason'] == 'stop'
    assert vr.main(command) == 0
    assert len(calls) == 1
    with pytest.raises(SystemExit, match='max_tokens'):
        vr.main(command + ['--max-tokens', '32768'])
    assert len(calls) == 1
    (experiment / 'evaluator/answers.hidden').rename(experiment / 'evaluator/answers.json')
    rb.score_run(experiment, run, tmp_path / 'scores')
    fields = rb.read(tmp_path / 'scores/diagnostics.json')['cases'][0]['fields']
    assert all(entry['status'] == 'correct' for entry in fields.values())


def test_deepseek_check_and_probe_use_dedicated_key_and_small_non_thinking_request(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-deepseek-key')
    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        if request.get_method() == 'GET':
            assert request.full_url == 'https://api.deepseek.com/models'
            return FakeResponse(dict(data=[dict(id='deepseek-flash')]))
        body = json.loads(request.data)
        assert body['thinking'] == {'type': 'disabled'}
        assert 'reasoning_effort' not in body
        assert body['max_tokens'] == 64
        assert len(body['messages'][0]['content']) == 2
        return FakeResponse(dict(choices=[dict(message=dict(content='OK'), finish_reason='stop')]))

    monkeypatch.setattr(vr.urllib.request, 'urlopen', urlopen)
    assert vr.main(['check', '--provider', 'deepseek', '--probe']) == 0
    assert len(calls) == 2


def test_deepseek_dry_run_without_any_key_or_network(tmp_path, monkeypatch, capsys):
    experiment, run = tmp_path / 'experiment', tmp_path / 'run'
    rb.prepare(fixture_source(tmp_path / 'source', 1), experiment)
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    monkeypatch.setattr(vr.urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('No network in dry-run'))
    assert vr.main(['run', str(experiment), str(run), '--provider', 'deepseek', '--dry-run']) == 0
    output = capsys.readouterr().out
    assert 'deepseek-flash' in output and 'DEEPSEEK_API_KEY' in output and '16384' in output
    assert not run.exists()


def test_extra_body_bom_file_and_no_thinking_translation(tmp_path):
    path = tmp_path / 'extra.json'
    path.write_text(json.dumps(dict(thinking=dict(type='disabled'))), encoding='utf-8-sig')
    args = vr.build_check_parser().parse_args(['--provider', 'deepseek', '--extra-body-file', str(path)])
    assert vr.resolve_extra(args) == dict(thinking=dict(type='disabled'))
    args = vr.build_check_parser().parse_args(['--no-thinking'])
    assert vr.resolve_extra(args) == dict(enable_thinking=False)


@pytest.mark.parametrize('extra', ['[]', '{"messages": []}', '{"enable_thinking": false}',
                                  '{"thinking": null}', '{"reasoning_effort": "unknown"}'])
def test_invalid_deepseek_extra_body_fails_before_request(extra):
    args = vr.build_check_parser().parse_args(['--provider', 'deepseek', '--extra-body', extra])
    with pytest.raises(SystemExit):
        vr.resolve_extra(args)


def test_empty_reasoning_only_response_has_budget_hint(monkeypatch):
    payload = dict(choices=[dict(message=dict(content='', reasoning_content='Still reasoning'),
                                finish_reason='length')])
    monkeypatch.setattr(vr.urllib.request, 'urlopen', lambda *a, **kw: FakeResponse(payload))
    with pytest.raises(ValueError, match='max-tokens'):
        vr.post_chat('https://api.deepseek.com', 'test', 'deepseek-flash', [], None, 64, 30)


def test_generic_arguments_remain_required_and_defaults_unchanged():
    parser = vr.build_run_parser()
    with pytest.raises(SystemExit):
        vr.resolve_provider(parser.parse_args(['experiment', 'run']), parser, require_model=True)
    args = vr.resolve_provider(parser.parse_args(['experiment', 'run', '--model', 'test',
                                                  '--base-url', 'http://localhost/v1']),
                               parser, require_model=True)
    assert args.max_tokens == 2048 and args.api_key_env == 'VLM_API_KEY'
    assert vr.resolve_extra(args) is None
