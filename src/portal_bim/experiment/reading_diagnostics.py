"""Field-level diagnostics alongside the unchanged whole-response scoring policy."""
import copy
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from portal_bim.experiment import reading_baseline as rb

VERSION = 'field_diagnostics_v1'
PARSE_FAILURES = (ValueError, TypeError, KeyError, AttributeError)


def parse_response(raw):
    """Accept JSON or one complete outer code fence; never repair the JSON body."""
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8-sig')
    text = raw.lstrip('\ufeff').strip()
    fence = re.fullmatch(r'```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```', text, re.IGNORECASE)
    payload = rb.strict_json(fence[1] if fence else text)
    # JSON's 1e999 can overflow a float even though it is not the NaN literal.
    json.dumps(payload, allow_nan=False)
    return payload, 'markdown_fence_removed' if fence else 'json'


def _protocol_error(payload, expected_version):
    try:
        rb.validate_response(payload, expected_version)
    except PARSE_FAILURES as exc:
        return str(exc)
    return None


def _geometry(payload, expected_version):
    if not isinstance(payload, dict):
        raise ValueError('Response must be an object')
    version = payload.get('schema_version')
    if version not in rb.RESPONSE_VERSIONS.values():
        raise ValueError('Unknown or missing schema_version')
    if expected_version is not None and version != expected_version:
        raise ValueError('Response schema version differs from experiment')
    geometry = payload.get('prediction')
    if version == '1.0':
        if not isinstance(geometry, dict) or geometry.get('record_kind') != 'prediction':
            raise ValueError('Expected a raw prediction document')
        parameters = geometry.get('parameters')
        geometry = parameters.get('geometry') if isinstance(parameters, dict) else None
    if not isinstance(geometry, dict):
        raise ValueError('Missing or invalid prediction geometry object')
    return geometry


def _observation_issues(payload):
    observations = payload.get('observations')
    if not isinstance(observations, list):
        return [dict(index=None, error='observations is missing or is not a list')]
    issues = []
    if len(observations) > 100:
        issues.append(dict(index=None, error=f'observations has {len(observations)} records; maximum is 100'))
    for index, obs in enumerate(observations):
        try:
            rb._validate_observations([obs])
        except PARSE_FAILURES as exc:
            error = str(exc)
            if (isinstance(obs, dict) and obs.get('quantity') in ('frame_positions_m', 'bay_spacings_m')
                    and isinstance(obs.get('value'), list) and not 1 <= len(obs['value']) <= 9):
                error = f"Observation list has {len(obs['value'])} items; allowed length is 1..9"
            issues.append(dict(index=index, error=error))
    return issues


def inspect_field(field, geometry):
    """Check type and constraints without reading any reference answers."""
    present = field in geometry
    value = geometry.get(field)
    entry = dict(prediction_present=present, raw_prediction=copy.deepcopy(value),
                 status='missing_field', numeric_answer=False, errors=[])
    if not present:
        return entry
    if value is None:
        entry['status'] = 'unknown'
        return entry
    is_axes = field == 'frame_positions_m'
    numbers = value if is_axes and isinstance(value, list) else [value]
    if ((is_axes and not isinstance(value, list))
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in numbers)):
        entry.update(status='invalid_type', errors=['Expected finite numeric array' if is_axes else 'Expected a finite number'])
        return entry
    entry['numeric_answer'] = True
    if is_axes:
        entry['predicted_frame_count'] = len(value)
    # Validate this field alone, using the same schema and geometry constraints as reconstruction.
    doc = rb.bp.empty_prediction()
    doc['parameters']['geometry'][field] = copy.deepcopy(value)
    doc['provenance'][rb.PREFIX+field] = dict(source='unverified_prediction', references=[])
    try:
        rb.bp.validate(doc)
    except ValueError as exc:
        error = str(exc)
        if is_axes and not 2 <= len(value) <= 9:
            error = f'Axis list has {len(value)} items; allowed length is 2..9'
        entry.update(status='constraint_violation', errors=[error])
        return entry
    entry['status'] = 'valid'
    return entry


def inspect_response(raw, expected_version=None):
    """Shared, answer-free processing for API replies and offline diagnostics."""
    result = dict(strict_protocol_valid=False,
                  strict_protocol_error=None, normalized_protocol_valid=False,
                  normalized_protocol_error=None, parse_status='missing_response', parse_error=None,
                  response_issues=[], observation_issues=[], fields={})
    geometry, failure, payload = {}, 'missing_response', None
    if raw is not None:
        try:
            result['strict_protocol_error'] = _protocol_error(rb.strict_json(raw), expected_version)
        except PARSE_FAILURES as exc:
            result['strict_protocol_error'] = str(exc)
        result['strict_protocol_valid'] = result['strict_protocol_error'] is None
        try:
            payload, result['parse_status'] = parse_response(raw)
        except PARSE_FAILURES as exc:
            result.update(parse_status='invalid_json', parse_error=str(exc))
            failure = 'unparsed'
        else:
            result['normalized_protocol_error'] = _protocol_error(payload, expected_version)
            result['normalized_protocol_valid'] = result['normalized_protocol_error'] is None
            try:
                geometry = _geometry(payload, expected_version)
            except ValueError as exc:
                result['response_issues'].append(str(exc))
                failure = 'unavailable'
            else:
                failure = None
                if set(payload) != {'schema_version', 'prediction', 'observations'}:
                    result['response_issues'].append('Response envelope has missing or extra fields')
                if set(geometry) != set(rb.FIELDS):
                    result['response_issues'].append('Prediction has missing or extra geometry fields')
                result['observation_issues'] = _observation_issues(payload)
    for field in rb.FIELDS:
        entry = inspect_field(field, geometry)
        if failure:
            entry['status'] = failure
        result['fields'][field] = entry
    return result, payload


def diagnose_case(case_id, truth, raw, baseline, policy=rb.POLICY, expected_version=None):
    rb.validate_policy(policy)
    result, _ = inspect_response(raw, expected_version)
    result.update(case_id=case_id, original_case_status=baseline['response_status'], original_errors=baseline['errors'])
    for field, entry in result['fields'].items():
        entry.update(target=truth[field], raw_absolute_error=None, numeric_match=None,
                     original_field_status=baseline['fields'][field]['status'])
        if entry['numeric_answer']:
            delta = rb.deviation(entry['raw_prediction'], truth[field])
            entry['raw_absolute_error'] = delta
            entry['numeric_match'] = delta is not None and delta <= policy['tolerance'][field] + 1e-12
            if field == 'frame_positions_m':
                entry['true_frame_count'] = len(truth[field])
        if entry['status'] == 'valid':
            entry['status'] = 'correct' if entry['numeric_match'] else 'error'
    result['all_core_correct'] = all(v['status'] == 'correct' for v in result['fields'].values())
    return result


def summarize(cases):
    fields = {}
    for field in rb.FIELDS:
        items = [case['fields'][field] for case in cases]
        counts = Counter(item['status'] for item in items)
        fields[field] = dict(status_counts=dict(counts), total=len(cases),
                             numeric_answer_count=sum(item['numeric_answer'] for item in items),
                             correct_count=counts['correct'], unknown_count=counts['unknown'],
                             accuracy_all=counts['correct']/len(cases))
    return dict(sample_count=len(cases), strict_protocol_valid_count=sum(c['strict_protocol_valid'] for c in cases),
                normalized_protocol_valid_count=sum(c['normalized_protocol_valid'] for c in cases),
                parse_status_counts=dict(Counter(c['parse_status'] for c in cases)),
                observation_issue_case_count=sum(bool(c['observation_issues']) for c in cases),
                all_core_correct_count=sum(c['all_core_correct'] for c in cases), fields=fields)


def write_report(output, cases, baseline_report):
    output = Path(output)
    summary = summarize(cases)
    report = dict(version=VERSION, created_at=rb.now(), status=baseline_report['status'],
                  summary=summary, cases=cases, scoring_policy=baseline_report['policy'],
                  experiment_lock_sha256=baseline_report['experiment_lock_sha256'],
                  run_sha256=baseline_report['run_sha256'],
                  normalization='Only a complete outer Markdown code fence is removed; JSON values are unchanged.',
                  scope='Field diagnostics only; original whole-response scores and reconstruction validation are unchanged.')
    rb.bp.save(output/'diagnostics.json', report)
    with (output/'field_diagnostics.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['case_id', 'field', 'field_status', 'prediction_present', 'raw_prediction', 'target',
                         'raw_absolute_error', 'numeric_match', 'original_case_status', 'original_field_status',
                         'strict_protocol_valid', 'parse_status', 'field_error', 'response_error', 'observation_error',
                         'manual_error_cause', 'manual_notes'])
        for case in cases:
            for field, value in case['fields'].items():
                writer.writerow([case['case_id'], field, value['status'], value['prediction_present'],
                                 json.dumps(value['raw_prediction'], ensure_ascii=False), json.dumps(value['target']),
                                 value['raw_absolute_error'], value['numeric_match'], case['original_case_status'],
                                 value['original_field_status'], case['strict_protocol_valid'], case['parse_status'],
                                 ' | '.join(value['errors']),
                                 ' | '.join(case['response_issues'] + ([case['parse_error']] if case['parse_error'] else [])),
                                 ' | '.join(f"[{o['index']}] {o['error']}" for o in case['observation_issues']), '', ''])
    n = summary['sample_count']
    title = '合成预测自检：逐字段诊断' if baseline_report['status'] == 'synthetic_test_only' else '逐字段读图诊断'
    lines = [f'# {title}', '', f"运行：{baseline_report['run']['model_label']}。", '',
             f"原始回复通过严格校验 {summary['strict_protocol_valid_count']}/{n}；"
             f"仅去除外层代码块后通过严格校验 {summary['normalized_protocol_valid_count']}/{n}。", '',
             '本表逐字段核对原始数值；代码块、其他字段或证据记录错误不遮住可读的参数。'
             '原评分保存在 REPORT.md 和 cases.csv。', '',
             '| 参数 | 给出数值/列表 | 正确 | 主动留空 | 约束违反 |', '|---|---:|---:|---:|---:|']
    labels = dict(span_m='跨度', eave_height_m='檐口高度', roof_slope='屋面坡度', frame_positions_m='纵向轴线')
    for field, stats in summary['fields'].items():
        lines.append(f"| {labels[field]} | {stats['numeric_answer_count']}/{n} | {stats['correct_count']}/{n} | "
                     f"{stats['unknown_count']}/{n} | {stats['status_counts'].get('constraint_violation', 0)}/{n} |")
    lines += ['', f"四项全部正确：{summary['all_core_correct_count']}/{n}。", '',
              '查看 field_diagnostics.csv 中的 raw_prediction 与 field_status：', '',
              '- `correct` / `error`：字段合法，数值正确 / 错误。',
              '- `unknown`：模型明确填写 null；`missing_field`：模型遗漏了该键。',
              '- `constraint_violation`：数值越界或轴线数量、起点、间距不符合约束，保留原值。',
              '- `invalid_type`：字段类型错误；`unparsed`：JSON 未解析；`unavailable`：响应版本或结构不支持。',
              '- `missing_response`：该样本尚未提交。', '',
              '只去除单个完整的外层代码块；不补全截断 JSON，不修改数值，不换算单位，不从证据中代填答案。'
              'raw_absolute_error 是原值与真值的差，不沿用原评分的 MAE 统计。', '',
              '## 逐样本状态', '', '| 样本 | 解析方式 | 跨度 | 檐高 | 坡度 | 轴线 | 证据错误条数 |',
              '|---|---|---|---|---|---|---:|']
    for case in cases:
        cells = ' | '.join(case['fields'][f]['status'] for f in rb.FIELDS)
        lines.append(f"| {case['case_id']} | {case['parse_status']} | {cells} | {len(case['observation_issues'])} |")
    (output/'DIAGNOSTICS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
