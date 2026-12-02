"""Offline multi-view reading experiment, strict response validation and scoring.

No model service is called. The public input package contains no answer JSON.
Model identity, settings and raw responses are recorded in separate run folders.
"""
import argparse
import copy
import csv
import json
import math
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import portal_bim.params.building_parameters as bp

FIELDS = ('span_m', 'eave_height_m', 'roof_slope', 'frame_positions_m')
VIEWS = ('plan', 'front', 'side')
PREFIX = '/parameters/geometry/'
RESPONSE_VERSIONS = {'full': '1.0', 'compact': '2.0'}
POLICY = dict(version='core_geometry_v2',
              tolerance=dict(span_m=.002, eave_height_m=.002, roof_slope=.0005, frame_positions_m=.005),
              observation_length_tolerance_m=.005,
              # v2 变更：核心取值超出 schema 允许范围时，把该字段记为约束违反 out_of_range
              # 并照常评分其余字段。v1 把范围违反与协议错误同等对待，整份回复被丢弃，
              # 使 92% 的字段级观测（例如完全正确的轴线链）无法进入统计。
              range_violation_handling='record_violation_and_score_other_fields',
              scope='four nominal geometry fields only; not full BIM reconstruction accuracy')
RECONSTRUCTION_POLICY = dict(
    version='fixed_core_preview_v1',
    sections=dict(main_column='H400x200x8x12', rafter='H350x250x8x12',
                  roof_purlin='C200x70x20x2.5', wall_girt='C200x70x20x2.5',
                  gable_post='RHS200x200x6', door_jamb='RHS200x200x6',
                  door_header='RHS100x200x5', gable_girt='RHS120x80x4'),
    joint_overrides=dict(main_bolts=False, column_stiffeners=False),
    rule='No doors, wall girts or bracing. Boundary gable posts only. Roof rows use the existing fixed template.',
    purpose='visualize predicted core geometry; secondary members are defaults, never scored as recognized')

PROMPT = '''# 单跨门式钢架三视图读图实验 v1

你将收到同一栋建筑的三张原始工程标注图：plan（平面）、front（正立面）、side（侧立面）。
只根据这些图纸读取四项参数：跨度 span_m、檐口名义高度 eave_height_m、屋面坡度 roof_slope、
纵向主刚架轴线列表 frame_positions_m。使用 response_template.json 的完整结构返回一个 JSON 对象。
不要输出 Markdown 代码块、解释段落或程序代码，不要增加预测字段，不要调用生成器猜测答案。

单位：输入图尺寸线通常用 mm，标高通常用 m；务必核对图中说明，统一将长度输出为 m。
坡度是升高/水平距离的无量纲小数，5% 对应 0.05。双坡对称屋面可由
roof_slope = 2 * (屋脊名义高度 - 檐口名义高度) / 跨度推算；请保留足够小数位。
跨度是两侧主柱名义轴距；檐口高度是梁中心线在主柱轴线处的名义标高，不能用屋面外轮廓最高点代替。
X 为纵向，从第一榀主刚架轴线 0 开始，frame_positions_m 列出全部主刚架轴线并递增排列。
例如有 N 个柱间，则有 N+1 榀；不要把山墙柱、门框柱或横向参考轴线当成纵向主刚架。
优先使用尺寸文字、轴号与标高，图片经过缩放，不得直接把像素距离解释成米。

每个已知核心值保存在 prediction.parameters.geometry，并将相应 provenance.source 填为
drawing_observation，references 至少写一条“plan: 具体尺寸位置与读数”、“front: ...”或“side: ...”。
无法确定时填 null，对应 source=unknown，references=[]。数组要么给出完整列表，要么填 null，
不能用 [] 或局部猜测代替未知。其余 layout、sections、construction 参数保持空白模板不变，
即使图上有截面标注，本轮也不输出它们。prediction.record_kind 必须为 prediction。

observations 记录实际读到的独立尺寸证据，每条格式为：
{"view":"front","quantity":"ridge_height_m","value":数值,"evidence_text":"尺寸位置、原文读数及单位"}。
quantity 允许 span_m、eave_height_m、ridge_height_m、roof_slope、length_m、frame_positions_m、bay_spacings_m。
前五种 value 是有限数值，后两种是数值列表，全部长度换算为 m。看不到的证据不填写。
不同视图如出现相互冲突的读数，保留各条 observations，将不能消除歧义的预测参数设为 null。
references 和 observations 必须描述图中证据，不要将推测包装成已核实的事实。
'''

COMPACT_PROMPT = '''# 单跨门式钢架三视图读图实验：精简答题卡 v2

根据同一建筑的 plan（平面）、front（正立面）、side（侧立面）三张图，填写四项参数：
- span_m：两侧主柱的名义轴距，即横向跨度。
- eave_height_m：梁中心线在主柱轴线处的名义标高。
- roof_slope：屋面升高/水平距离，5% 写成 0.05。
- frame_positions_m：纵向全部主刚架轴线位置，从 0 开始递增；N 个柱间对应 N+1 榀。

尺寸线通常以 mm 标注，标高通常以 m 标注，核对单位后将所有长度输出为 m。
不要把屋面外轮廓最高点当作檐口名义标高，也不要把山墙柱、门框柱或横向参考轴线计入纵向主刚架。
双坡对称屋面可用 roof_slope = 2 * (屋脊名义高度 - 檐口名义高度) / span_m 推算，保留足够小数位。
优先读取尺寸文字、轴号与标高，不要将像素距离当作实际尺寸。无法确定的参数填 null；
轴线列表须完整，不能用 [] 或不完整列表代替未知。不要调用生成器猜测答案。

按答题卡返回 JSON：prediction 只包含上述四项参数，observations 记录图中独立尺寸证据。
每条证据格式为：
{"view":"front","quantity":"ridge_height_m","value":数值,"evidence_text":"尺寸位置、原文读数及单位"}。
view 为 plan、front 或 side；quantity 为 span_m、eave_height_m、ridge_height_m、roof_slope、
length_m、frame_positions_m 或 bay_spacings_m。前五种 value 为数值，后两种为完整数值列表。
证据中的长度也换算为 m。没有读到的证据不填写，observations 可为 []。
不同视图的读数存在冲突时保留各条证据，不能消除歧义的参数填 null。
只输出一个 JSON 对象，不要解释文字、Markdown 代码块或额外字段。
'''


def now():
    return datetime.now(timezone.utc).isoformat()


def strict_json(text):
    if isinstance(text, bytes):
        text = text.decode('utf-8-sig')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Non-finite JSON constant: ' + value)
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)


def read(path):
    return strict_json(Path(path).read_text(encoding='utf-8-sig'))


def local(root, relative):
    root = Path(root).resolve()
    result = (root/relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Path escapes package: ' + str(relative))
    return result


def fresh(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError('Use a new empty directory: ' + str(path))
    path.mkdir(parents=True, exist_ok=True)
    return path


def response_template(protocol='compact'):
    if protocol == 'compact':
        return dict(schema_version='2.0', prediction=dict.fromkeys(FIELDS), observations=[])
    if protocol != 'full':
        raise ValueError('Unknown response protocol: ' + str(protocol))
    return dict(schema_version='1.0', prediction=bp.empty_prediction(), observations=[])


def response_schema(protocol='compact'):
    """Machine-readable envelope retaining the existing building parameter schema."""
    if protocol == 'compact':
        result = response_schema('full')
        result['title'] = 'Portal core reading response v2 (compact)'
        result['properties']['schema_version'] = dict(const='2.0')
        result['properties']['prediction'] = copy.deepcopy(
            bp.schema()['properties']['parameters']['properties']['geometry'])
        result['properties']['prediction']['properties']['frame_positions_m']['items'] = dict(type='number')
        return result
    if protocol != 'full':
        raise ValueError('Unknown response protocol: ' + str(protocol))
    pred = bp.schema()
    blank = bp.empty_prediction()
    pred['properties']['record_kind'] = dict(const='prediction')
    for group in ('layout', 'sections', 'construction'):
        pred['properties']['parameters']['properties'][group] = dict(const=blank['parameters'][group])
    original_entry = pred['properties']['provenance']['additionalProperties']
    props = {}
    for path, entry in blank['provenance'].items():
        if path.startswith(PREFIX):
            spec = copy.deepcopy(original_entry)
            spec['properties']['source']['enum'] = ['unknown', 'drawing_observation', 'unverified_prediction']
            props[path] = spec
        else:
            props[path] = dict(const=entry)
    pred['properties']['provenance'] = dict(type='object', properties=props, required=list(props), additionalProperties=False)
    choices = []
    for quantities, value in [(['span_m', 'eave_height_m', 'ridge_height_m', 'roof_slope', 'length_m'], dict(type='number')),
                               (['frame_positions_m', 'bay_spacings_m'], dict(type='array', items=dict(type='number'), minItems=1, maxItems=9))]:
        properties = dict(view=dict(enum=list(VIEWS)), quantity=dict(enum=quantities), value=value,
                          evidence_text=dict(type='string', minLength=1))
        choices.append(dict(type='object', properties=properties, required=list(properties), additionalProperties=False))
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Portal core reading response v1',
            'type': 'object', 'properties': dict(schema_version=dict(const='1.0'), prediction=pred,
                                                observations=dict(type='array', maxItems=100, items=dict(oneOf=choices))),
            'required': ['schema_version', 'prediction', 'observations'], 'additionalProperties': False}


def response_error(message):
    raise ValueError(message)


_CORE_RANGES = None


def core_ranges():
    """核心几何字段在 building_schema 里的允许范围。"""
    global _CORE_RANGES
    if _CORE_RANGES is None:
        props = bp.schema()['properties']['parameters']['properties']['geometry']['properties']
        _CORE_RANGES = {name: (spec.get('minimum'), spec.get('maximum'))
                        for name, spec in props.items()}
    return _CORE_RANGES


def core_range_violations(doc):
    """找出核心字段中违反 schema 范围的取值。

    返回 (违规列表, 置空副本)。约束违反本身是实验结果：把违规字段置空后再跑严格校验，
    其余字段、provenance 与 observations 仍按原样检查；评分时违规字段单独记为
    out_of_range。超范围取值不能直接送进 bp.validate——它会抛错并丢掉整份回复。
    """
    ranges = core_ranges()
    violations, checkable = [], copy.deepcopy(doc)
    geometry = checkable['parameters']['geometry']
    for field in FIELDS:
        value = geometry.get(field)
        if value is None:
            continue
        low, high = ranges.get(field, (None, None))
        reason = None
        if field == 'frame_positions_m':
            if (not isinstance(value, list) or not value
                    or any(type(item) not in (int, float) or not math.isfinite(item)
                           for item in value)):
                reason = 'invalid_axis_list'
        elif type(value) not in (int, float) or not math.isfinite(value):
            reason = 'not_a_finite_number'
        elif low is not None and value > high:
            reason = 'above_supported_maximum'
        elif low is not None and value < low:
            reason = 'below_supported_minimum'
        if reason is None:
            continue
        violations.append(dict(field=field, value=value, reason=reason,
                               allowed=dict(minimum=low, maximum=high)))
        geometry[field] = None
        entry = checkable['provenance'][PREFIX + field]
        entry['source'] = 'unknown'
        entry['references'] = []
    return violations, checkable


def normalize_response(payload, expected_version=None):
    """Expand a compact response in memory; preserve values and the raw reply on disk."""
    if not isinstance(payload, dict) or set(payload) != {'schema_version', 'prediction', 'observations'}:
        response_error('Response must contain schema_version, prediction and observations only')
    version = payload['schema_version']
    if version not in RESPONSE_VERSIONS.values():
        response_error('Unsupported response schema version')
    if expected_version is not None and version != expected_version:
        response_error('Response schema version differs from experiment: expected ' + expected_version)
    if version == '1.0':
        return payload
    geometry = payload['prediction']
    if not isinstance(geometry, dict) or set(geometry) != set(FIELDS):
        response_error('Compact prediction must contain exactly the four core geometry fields')
    for field, value in geometry.items():
        if value is None:
            continue
        if field == 'frame_positions_m':
            if not isinstance(value, list):
                response_error('frame_positions_m must be a numeric list or null')
            numbers = value
        else:
            numbers = [value]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in numbers):
            response_error('Compact prediction values must be finite numbers or null')
    _validate_observations(payload['observations'])
    expanded = response_template('full')
    doc = expanded['prediction']
    doc['parameters']['geometry'] = copy.deepcopy(geometry)
    expanded['observations'] = copy.deepcopy(payload['observations'])
    for field, value in geometry.items():
        if value is not None:
            # References are model-supplied evidence, not a verified reading or derivation.
            refs = [f"{obs['view']}: {obs['evidence_text']}" for obs in payload['observations']
                    if obs['quantity'] == field]
            doc['provenance'][PREFIX+field] = dict(source='unverified_prediction', references=refs)
    return expanded


def _validate_response(payload, allow_range_violations, expected_version=None):
    payload = normalize_response(payload, expected_version)
    doc = payload['prediction']
    violations, checkable = core_range_violations(doc)
    if violations and not allow_range_violations:
        first = violations[0]
        response_error('{}: {} outside supported range [{}, {}]'.format(
            PREFIX + first['field'], first['value'],
            first['allowed']['minimum'], first['allowed']['maximum']))
    bp.validate(checkable)
    if doc['record_kind'] != 'prediction':
        response_error('Only raw predictions may be scored; resolved/default-filled answers are forbidden')
    # The complete building contract is retained, but this experiment predicts only four fields.
    stripped = copy.deepcopy(doc)
    blank = bp.empty_prediction()
    stripped['parameters']['geometry'] = blank['parameters']['geometry']
    for field in FIELDS:
        stripped['provenance'][PREFIX+field] = blank['provenance'][PREFIX+field]
    if stripped != blank:
        response_error('Out-of-scope fields changed; use the unchanged blank layout/section/construction fields')
    for field in FIELDS:
        entry = doc['provenance'][PREFIX+field]
        value = doc['parameters']['geometry'][field]
        if value is not None and entry['source'] not in ('drawing_observation', 'unverified_prediction'):
            response_error('Core prediction provenance must be drawing_observation or unverified_prediction')
    _validate_observations(payload['observations'])
    return doc, violations


def _validate_observations(observations):
    if not isinstance(observations, list) or len(observations) > 100:
        response_error('observations must be a list of at most 100 records')
    quantities = set(FIELDS) | {'ridge_height_m', 'length_m', 'bay_spacings_m'}
    for obs in observations:
        if not isinstance(obs, dict) or set(obs) != {'view', 'quantity', 'value', 'evidence_text'}:
            response_error('Invalid observation fields')
        if (not isinstance(obs['view'], str) or not isinstance(obs['quantity'], str)
                or obs['view'] not in VIEWS or obs['quantity'] not in quantities):
            response_error('Unknown observation view/quantity')
        if not isinstance(obs['evidence_text'], str) or not obs['evidence_text'].strip():
            response_error('Observation requires evidence_text')
        value = obs['value']
        if obs['quantity'] in ('frame_positions_m', 'bay_spacings_m'):
            if not isinstance(value, list) or not 1 <= len(value) <= 9:
                response_error('Observation requires a nonempty numeric list')
            numbers = value
        else:
            numbers = [value]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in numbers):
            response_error('Observation values must be finite numbers')


def validate_response(payload, expected_version=None):
    """严格校验：核心取值超范围即视为无效回复（提交校验与固定规则重建走这条路）。"""
    return _validate_response(payload, False, expected_version)[0]


def validate_response_with_violations(payload, expected_version=None):
    """评分用：容忍核心取值超范围，把它们作为约束违反随回复一起返回。"""
    return _validate_response(payload, True, expected_version)


def validate_policy(policy):
    if policy.get('version') != POLICY['version'] or set(policy.get('tolerance', {})) != set(FIELDS):
        raise ValueError('Unsupported scoring policy')
    for number in list(policy['tolerance'].values()) + [policy.get('observation_length_tolerance_m')]:
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
            raise ValueError('Tolerances must be finite and nonnegative')


def prepare(source, output, protocol='compact'):
    """Read an audited parameter dataset without modifying it."""
    template = response_template(protocol)
    source = Path(source)
    source_manifest = read(source/'manifest.json')
    audit = read(source/'parameter_audit.json')
    if not audit.get('ok') or audit['manifest_sha256'] != bp.sha(source/'manifest.json'):
        raise ValueError('Source parameter audit missing or stale')
    prepared = []
    for index, rec in enumerate(source_manifest['samples']):
        truth_path = local(source, rec['truth_file'])
        if audit['truth_files_sha256'].get(rec['truth_file']) != bp.sha(truth_path):
            raise ValueError('Source truth differs from audited hash')
        truth = read(truth_path)
        bp.validate(truth, require_complete=True)
        variant = 'engineering' if any(im['variant'] == 'engineering' for im in rec['images']) else 'annotated'
        selected = [im for im in rec['images'] if im['variant'] == variant]
        if len(selected) != 3 or {im['view'] for im in selected} != set(VIEWS):
            raise ValueError('Exactly three dimensioned views required for ' + variant)
        for im in selected:
            if bp.sha(local(source, im['file'])) != im['sha256']:
                raise ValueError('Input image differs from audited hash')
        prepared.append((f'case_{index:04d}', rec, truth, selected))
    if not prepared:
        raise ValueError('Empty source dataset')
    out = fresh(output)
    public = fresh(out/'public')
    (public/'prompt.md').write_text(COMPACT_PROMPT if protocol == 'compact' else PROMPT, encoding='utf-8')
    bp.save(public/'response_template.json', template)
    bp.save(public/'response.schema.json', response_schema(protocol))
    if protocol == 'full':
        bp.save(public/'building_parameters.schema.json', bp.schema())
    cases, answers = [], []
    for case_id, rec, truth, selected in prepared:
        folder = fresh(public/'cases'/case_id)
        images = []
        for view in VIEWS:
            im = next(im for im in selected if im['view'] == view)
            dest = folder/(view+'.png')
            shutil.copy2(local(source, im['file']), dest)
            images.append(dict(view=view, file=dest.relative_to(public).as_posix()))
        (folder/'request.md').write_text(
            f'# {case_id}\n\n请按 [统一提示词](../../prompt.md) 阅读以下三张图，'
            '返回 [响应答题卡](../../response_template.json)。\n\n'
            + '\n'.join(f'- {view}: [{view}.png]({view}.png)' for view in VIEWS)+'\n', encoding='utf-8')
        cases.append(dict(case_id=case_id, images=images, request_file=f'cases/{case_id}/request.md'))
        answers.append(dict(case_id=case_id, source_sample_key=rec['sample_key'],
                            geometry_group_id=rec['geometry_group_id'],
                            geometry=truth['parameters']['geometry'],
                            observability_status='nominal_dimensions_available_by_annotation_design; image_legibility_not_manually_reviewed'))
    resources = {p.relative_to(public).as_posix(): bp.sha(p) for p in sorted(public.rglob('*')) if p.is_file()}
    bp.save(public/'manifest.json', dict(version='1.0', task='core_geometry_v1',
                                        response_schema_version=template['schema_version'],
                                        cases=cases, resources_sha256=resources))
    bp.save(out/'evaluator/answers.json', answers)
    bp.save(out/'evaluator/policy.json', POLICY)
    bp.save(out/'reconstruction_policy.json', RECONSTRUCTION_POLICY)
    bp.save(out/'experiment.json', dict(version='1.0', created_at=now(), source_manifest_sha256=bp.sha(source/'manifest.json'),
                                       public_manifest_sha256=bp.sha(public/'manifest.json'),
                                       answers_sha256=bp.sha(out/'evaluator/answers.json'),
                                       policy_sha256=bp.sha(out/'evaluator/policy.json'),
                                       reconstruction_policy_sha256=bp.sha(out/'reconstruction_policy.json'),
                                       split='pilot only; no train/test split',
                                       isolation='public/ contains model inputs only; evaluator/ must not be given to the reading agent'))
    return cases


def public_manifest(experiment):
    public = Path(experiment)/'public'
    manifest = read(public/'manifest.json')
    actual_files = {p.relative_to(public).as_posix() for p in public.rglob('*') if p.is_file()}
    if actual_files != set(manifest['resources_sha256']) | {'manifest.json'}:
        raise ValueError('Public package has added/missing files; keep responses and answers outside public/')
    for name, expected in manifest['resources_sha256'].items():
        if bp.sha(local(public, name)) != expected:
            raise ValueError('Public resource changed: ' + name)
    ids = [case['case_id'] for case in manifest['cases']]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r'case_\d{4,}', c) for c in ids):
        raise ValueError('Invalid case identities')
    for case in manifest['cases']:
        if len(case['images']) != 3 or {im['view'] for im in case['images']} != set(VIEWS):
            raise ValueError('Incomplete input view set')
        for im in case['images']:
            if im['file'] not in manifest['resources_sha256']:
                raise ValueError('Input image missing hash')
    return manifest


def init_run(experiment, output, model_label, kind='manual', settings=None):
    public_manifest(experiment)
    if kind not in ('manual', 'model', 'synthetic_test') or not model_label.strip():
        raise ValueError('Specify run kind and a nonempty model label')
    if settings is not None and not isinstance(settings, dict):
        raise ValueError('Run settings must be an object')
    out = fresh(output)
    (out/'responses').mkdir()
    (out/'receipts').mkdir()
    bp.save(out/'run.json', dict(version='1.0', kind=kind, model_label=model_label, settings=settings or {}, created_at=now(),
                               public_manifest_sha256=bp.sha(Path(experiment)/'public/manifest.json')))


def check_run(experiment, run):
    manifest = public_manifest(experiment)
    config = read(Path(run)/'run.json')
    if config['public_manifest_sha256'] != bp.sha(Path(experiment)/'public/manifest.json'):
        raise ValueError('Run is bound to a different input/prompt package')
    if config.get('kind') not in ('manual', 'model', 'synthetic_test'):
        raise ValueError('Invalid run kind')
    return manifest, config


def submit(experiment, run, case_id, raw_path):
    manifest, _ = check_run(experiment, run)
    if case_id not in {c['case_id'] for c in manifest['cases']}:
        raise ValueError('Unknown case ID')
    out = Path(run)/'responses'/(case_id+'.json')
    if out.exists():
        raise ValueError('Response already recorded; use a new run for another attempt')
    raw = Path(raw_path).read_bytes()
    # Preserve invalid responses too: a formatting failure is an experimental outcome.
    error = None
    try:
        validate_response(strict_json(raw.decode('utf-8-sig')), manifest.get('response_schema_version', '1.0'))
    except (ValueError, KeyError, TypeError, UnicodeError, AttributeError, OverflowError) as exc:
        error = str(exc)
    out.write_bytes(raw)
    receipt = dict(case_id=case_id, submitted_at=now(), raw_sha256=bp.sha(out),
                   format_valid=error is None, validation_error=error)
    bp.save(Path(run)/'receipts'/(case_id+'.json'), receipt)
    return receipt


def expected_observations(g):
    result = {k: v for k, v in g.items() if v is not None}
    if all(g[k] is not None for k in ('span_m', 'eave_height_m', 'roof_slope')):
        result['ridge_height_m'] = g['eave_height_m']+g['span_m']*g['roof_slope']/2
    if g['frame_positions_m'] is not None:
        xs = g['frame_positions_m']
        result['length_m'] = xs[-1]-xs[0]
        result['bay_spacings_m'] = [b-a for a, b in zip(xs, xs[1:])]
    return result


def deviation(a, b):
    if isinstance(a, list) or isinstance(b, list):
        if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
            return None
        return max((abs(x-y) for x, y in zip(a, b)), default=0.)
    return abs(a-b)


def consistency(payload, policy):
    payload = normalize_response(payload)
    g = payload['prediction']['parameters']['geometry']
    expected = expected_observations(g)
    conflicts, checked, unchecked = [], 0, 0
    for i, obs in enumerate(payload['observations']):
        q = obs['quantity']
        tol = policy['tolerance']['roof_slope'] if q == 'roof_slope' else policy['observation_length_tolerance_m']
        if q not in expected:
            unchecked += 1
            continue
        checked += 1
        delta = deviation(obs['value'], expected[q])
        if delta is None or delta > tol+1e-12:
            conflicts.append(dict(kind='observation_vs_prediction', observation_index=i, quantity=q, max_error=delta))
    observations = payload['observations']
    pair_checks = 0
    for i, a in enumerate(observations):
        for j, b in enumerate(observations[i+1:], i+1):
            if a['quantity'] != b['quantity']:
                continue
            pair_checks += 1
            tol = policy['tolerance']['roof_slope'] if a['quantity'] == 'roof_slope' else policy['observation_length_tolerance_m']
            delta = deviation(a['value'], b['value'])
            if delta is None or delta > tol+1e-12:
                conflicts.append(dict(kind='observations_disagree', observation_indices=[i, j], quantity=a['quantity'], max_error=delta))
    return dict(checked_observations=checked, unchecked_observations=unchecked, repeated_quantity_checks=pair_checks,
                status='conflict' if conflicts else 'no_conflict_found' if checked or pair_checks else 'not_checkable',
                conflicts=conflicts, note='arithmetic consistency of supplied evidence; image evidence has not been verified')


def score_case(case_id, truth, raw_text, policy=POLICY, expected_version=None):
    validate_policy(policy)
    result = dict(case_id=case_id, format_valid=False, fields={}, errors=[], range_violations=[])
    if raw_text is None:
        failure = 'missing'
    else:
        try:
            payload = strict_json(raw_text)
            doc, violations = validate_response_with_violations(payload, expected_version)
            failure = None
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            failure = 'invalid'
            result['errors'].append(str(exc))
    if failure:
        result['response_status'] = failure
        result['fields'] = {f: dict(status=failure, prediction=None, target=truth[f], absolute_error=None,
                                   evidence_reference_present=False) for f in FIELDS}
        result['consistency'] = dict(status='not_checkable', conflicts=[])
        result['all_core_correct'] = False
        return result
    result['format_valid'] = True
    result['response_status'] = 'valid'
    result['range_violations'] = violations
    violating = {v['field']: v for v in violations}
    g = doc['parameters']['geometry']
    for field in FIELDS:
        value, target = g[field], truth[field]
        refs = doc['provenance'][PREFIX+field]['references']
        entry = dict(prediction=value, target=target, evidence_reference_present=any(re.match(r'^(plan|front|side):\s*\S', ref) for ref in refs),
                     provenance_source=doc['provenance'][PREFIX+field]['source'])
        if field in violating:
            # 约束违反单独记一种状态：它仍然是一个"给出了数值但错"的答案，
            # 计入覆盖率与错误率，同时保留违反了哪条约束。
            # absolute_error 保持 None：MAE 只在合法且可比较的数值上计算，
            # 否则 39.2 vs 27.3 这类超范围取值会把均值整体拉偏；偏差另存 raw_deviation。
            deviation = abs(value-target) if type(value) in (int, float) else None
            entry.update(status='out_of_range', absolute_error=None,
                         raw_deviation=deviation,
                         range_violation=violating[field], counts_as_error=True)
        elif value is None:
            entry.update(status='unknown', absolute_error=None)
        elif field == 'frame_positions_m':
            count_match = len(value) == len(target)
            errors = [abs(a-b) for a, b in zip(value, target)] if count_match else None
            bay_errors = [abs((b-a)-(d-c)) for a, b, c, d in zip(value, value[1:], target, target[1:])] if count_match else None
            entry.update(status='correct' if count_match and max(errors) <= policy['tolerance'][field]+1e-12 else 'error',
                         absolute_error=max(errors) if errors is not None else None,
                         frame_count_match=count_match, predicted_frame_count=len(value), true_frame_count=len(target),
                         position_mae_m=sum(errors)/len(errors) if errors is not None else None,
                         bay_spacing_mae_m=sum(bay_errors)/len(bay_errors) if bay_errors else None,
                         length_error_m=abs(value[-1]-target[-1]))
        else:
            error = abs(value-target)
            entry.update(status='correct' if error <= policy['tolerance'][field]+1e-12 else 'error',
                         absolute_error=error, relative_error=error/abs(target) if target else None)
        result['fields'][field] = entry
    result['consistency'] = consistency(payload, policy)
    result['all_core_correct'] = all(v['status'] == 'correct' for v in result['fields'].values())
    return result


def aggregate(results):
    n = len(results)
    if not n:
        raise ValueError('Cannot score an empty benchmark')
    fields = {}
    for field in FIELDS:
        items = [r['fields'][field] for r in results]
        counts = Counter(v['status'] for v in items)
        # out_of_range 也是"给出了数值但错"，计入覆盖与错误样本；它同时是一种约束违反。
        known = counts['correct']+counts['error']+counts['out_of_range']
        errors = [v['absolute_error'] for v in items if v['absolute_error'] is not None]
        fields[field] = dict(total=n, status_counts=dict(counts), coverage=known/n,
                             accuracy_all=counts['correct']/n, accuracy_answered=counts['correct']/known if known else None,
                             range_violation_count=counts['out_of_range'],
                             mean_absolute_error=sum(errors)/len(errors) if errors else None,
                             error_sample_count=len(errors), evidence_reference_count=sum(v['evidence_reference_present'] for v in items))
        if field == 'frame_positions_m':
            matches = [v for v in items if v.get('frame_count_match')]
            fields[field].update(frame_count_correct=sum(bool(v.get('frame_count_match')) for v in items),
                                 position_mae_m=sum(v['position_mae_m'] for v in matches)/len(matches) if matches else None,
                                 bay_spacing_mae_m=sum(v['bay_spacing_mae_m'] for v in matches)/len(matches) if matches else None)
    return dict(sample_count=n, submitted_count=sum(r['response_status'] != 'missing' for r in results),
                format_valid_count=sum(r['format_valid'] for r in results),
                scored_field_count=sum(len(FIELDS) for r in results if r['format_valid']),
                range_violation_count=sum(len(r.get('range_violations') or []) for r in results),
                all_core_correct_count=sum(r['all_core_correct'] for r in results),
                all_core_accuracy=sum(r['all_core_correct'] for r in results)/n,
                field_accuracy_all=sum(v['status_counts'].get('correct', 0) for v in fields.values())/(n*len(FIELDS)),
                consistency_status_counts=dict(Counter(r['consistency']['status'] for r in results)), fields=fields)


def score_run(experiment, run, output):
    from portal_bim.experiment import reading_diagnostics

    experiment, run = Path(experiment), Path(run)
    public, config = check_run(experiment, run)
    lock = read(experiment/'experiment.json')
    for name, expected in [('public/manifest.json', lock['public_manifest_sha256']),
                            ('evaluator/answers.json', lock['answers_sha256']), ('evaluator/policy.json', lock['policy_sha256'])]:
        if bp.sha(experiment/name) != expected:
            raise ValueError('Experiment reference changed: ' + name)
    policy = read(experiment/'evaluator/policy.json')
    validate_policy(policy)
    answers = read(experiment/'evaluator/answers.json')
    ids = [c['case_id'] for c in public['cases']]
    if len(answers) != len(ids) or {a['case_id'] for a in answers} != set(ids):
        raise ValueError('Answer identities differ from public cases')
    extra = [p.name for p in (run/'responses').iterdir() if not p.is_file() or p.name not in {c+'.json' for c in ids}]
    if extra:
        raise ValueError('Unexpected response files: ' + ', '.join(extra))
    by_id = {a['case_id']: a for a in answers}
    results, diagnostics = [], []
    for case in ids:
        path = run/'responses'/(case+'.json')
        raw = path.read_bytes() if path.exists() else None
        result = score_case(case, by_id[case]['geometry'], raw, policy,
                            public.get('response_schema_version', '1.0'))
        result['geometry_group_id'] = by_id[case]['geometry_group_id']
        result['response_sha256'] = bp.sha(path) if path.exists() else None
        receipt = run/'receipts'/(case+'.json')
        result['submitted_via_cli'] = receipt.exists()
        if receipt.exists() and read(receipt)['raw_sha256'] != result['response_sha256']:
            raise ValueError('Submitted raw response was modified: ' + case)
        results.append(result)
        diagnostic = reading_diagnostics.diagnose_case(
            case, by_id[case]['geometry'], raw, result, policy, public.get('response_schema_version', '1.0'))
        diagnostic['response_sha256'] = result['response_sha256']
        diagnostics.append(diagnostic)
    summary = aggregate(results)
    report = dict(version='1.0', created_at=now(), run=config, policy=policy,
                  status='synthetic_test_only' if config['kind'] == 'synthetic_test' else
                         'awaiting_predictions' if summary['submitted_count'] == 0 else 'scored',
                  summary=summary, cases=results,
                  experiment_lock_sha256=bp.sha(experiment/'experiment.json'), run_sha256=bp.sha(run/'run.json'),
                  note='Missing/unknown/invalid cases stay in the denominator. MAE only uses valid numeric answers. Evidence text is not visually verified.')
    out = fresh(output)
    bp.save(out/'scores.json', report)
    with (out/'cases.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['case_id', 'field', 'status', 'prediction', 'target', 'absolute_error', 'evidence_reference_present',
                         'consistency', 'validation_error', 'manual_error_cause', 'manual_notes'])
        for r in results:
            for field, v in r['fields'].items():
                writer.writerow([r['case_id'], field, v['status'], json.dumps(v.get('prediction')), json.dumps(v.get('target')),
                                 v['absolute_error'], v['evidence_reference_present'], r['consistency']['status'],
                                 ' | '.join(r['errors']), '', ''])
    title = '合成预测自检：不是模型读图成绩' if config['kind'] == 'synthetic_test' else '读图基线评分'
    lines = [f'# {title}', '', f'运行：{config["model_label"]}；状态：{report["status"]}。', '',
             f'提交 {summary["submitted_count"]}/{summary["sample_count"]}；协议合法 {summary["format_valid_count"]}'
             f'（可评分字段 {summary["scored_field_count"]} 个）；'
             f'约束违反 {summary["range_violation_count"]} 次；'
             f'四项全部正确 {summary["all_core_correct_count"]}/{summary["sample_count"]}。', '',
             '| 字段 | 填写覆盖率 | 全样本正确率 | 已回答正确率 | MAE | 误差样本数 |',
             '|---|---:|---:|---:|---:|---:|']
    def fmt(value):
        return '—' if value is None else f'{value:.6g}'
    for name, f in summary['fields'].items():
        lines.append(f'| {name} | {f["coverage"]:.1%} | {f["accuracy_all"]:.1%} | {fmt(f["accuracy_answered"])} | '
                     f'{fmt(f["mean_absolute_error"])} | {f["error_sample_count"]} |')
    lines += ['', '长度单位 m，坡度误差为无量纲小数。轴网字段 MAE 为每栋最大轴线位置误差的均值；'
              '仅在轴线数量匹配时计算，另见 JSON 中的 position_mae_m 与 bay_spacing_mae_m。', '',
              '未提交、未知和非法输出均保留在全样本正确率分母中；MAE 不用零代替缺失误差。'
              'out_of_range 表示取值超出该字段的物理允许范围，属于约束违反，仍计入覆盖率与错误样本。'
              '全部未提交时不应将此表解释为模型表现。', '',
              '证据引用数量与算术一致性不代表证据已在图中核实。错误归因需要人工检查，程序不自动断言是 OCR 或空间推理错误。', '',
              '## 逐栋状态', '', '| 样本 | 格式 | 四项正确 | 一致性 | 需复核 |', '|---|---|---|---|---|']
    for r in results:
        issues = ', '.join(f'{k}: {v["status"]}' for k, v in r['fields'].items() if v['status'] != 'correct')
        lines.append(f'| {r["case_id"]} | {r["response_status"]} | {r["all_core_correct"]} | {r["consistency"]["status"]} | {issues} |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    reading_diagnostics.write_report(out, diagnostics, report)
    return report


def resolved_for_preview(payload, policy=RECONSTRUCTION_POLICY, expected_version=None):
    doc = validate_response(payload, expected_version)
    g = doc['parameters']['geometry']
    if any(g[field] is None for field in FIELDS):
        raise ValueError('Core geometry is incomplete; no true dimensions or default geometry will be substituted')
    from portal_bim.core.joint_detail import settings
    h = g['span_m']/2
    parameters = dict(geometry=copy.deepcopy(g),
                      layout=dict(transverse_axes_m=[-h, h], gable_posts_m=dict(front=[-h, h], rear=[-h, h]),
                                  doors=[], wall_girt_levels_m={wall: [] for wall in ('left', 'right', 'front', 'rear')}),
                      sections=copy.deepcopy(policy['sections']),
                      construction=dict(template_id='configured_portal_v1', joint_mode='refined',
                                        joint_settings=settings(policy['joint_overrides']), bracing_mode='none', bracing_settings=None))
    resolved = bp.document(parameters, 'resolved')
    resolved['provenance'] = bp.evidence(parameters, 'template_default')
    for path, entry in resolved['provenance'].items():
        if entry['source'] == 'template_default':
            entry['references'] = ['fixed_core_preview_v1; layout boundaries derived from predicted span']
    for field in FIELDS:
        resolved['provenance'][PREFIX+field] = copy.deepcopy(doc['provenance'][PREFIX+field])
    bp.validate(resolved, require_complete=True)
    bp.rebuild_sample(resolved)
    return resolved


def rebuild_case(experiment, run, case_id, output, render=False):
    """This function never opens evaluator/answers.json."""
    from portal_bim.experiment.reading_diagnostics import parse_response

    manifest, _ = check_run(experiment, run)
    if case_id not in {c['case_id'] for c in manifest['cases']}:
        raise ValueError('Unknown case ID')
    experiment, run = Path(experiment), Path(run)
    lock = read(experiment/'experiment.json')
    if bp.sha(experiment/'reconstruction_policy.json') != lock['reconstruction_policy_sha256']:
        raise ValueError('Fixed reconstruction policy changed')
    receipt = run/'receipts'/(case_id+'.json')
    if receipt.exists() and read(receipt)['raw_sha256'] != bp.sha(run/'responses'/(case_id+'.json')):
        raise ValueError('Submitted raw response was modified: ' + case_id)
    payload, normalization = parse_response((run/'responses'/(case_id+'.json')).read_bytes())
    resolved = resolved_for_preview(payload, read(experiment/'reconstruction_policy.json'),
                                    manifest.get('response_schema_version', '1.0'))
    result = bp.reconstruct(resolved, output, render=render)
    bp.save(Path(output)/'baseline_provenance.json', dict(case_id=case_id,
             raw_response_sha256=bp.sha(run/'responses'/(case_id+'.json')),
             response_normalization=normalization,
             reconstruction_policy_sha256=lock['reconstruction_policy_sha256'],
             note='Core geometry from prediction; secondary geometry from fixed rules. No reference answer read.'))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--protocol', choices=tuple(RESPONSE_VERSIONS), default='compact',
                   help='response format: compact (default) or full (legacy comparison)')
    p = commands.add_parser('init-run')
    p.add_argument('experiment', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--model-label', required=True)
    p.add_argument('--kind', choices=('manual', 'model', 'synthetic_test'), default='manual')
    p.add_argument('--settings', type=Path, help='optional JSON object recording inference settings')
    p = commands.add_parser('submit')
    p.add_argument('experiment', type=Path)
    p.add_argument('run', type=Path)
    p.add_argument('case_id')
    p.add_argument('response', type=Path)
    p = commands.add_parser('score')
    p.add_argument('experiment', type=Path)
    p.add_argument('run', type=Path)
    p.add_argument('output', type=Path)
    p = commands.add_parser('validate')
    p.add_argument('response', type=Path)
    p = commands.add_parser('rebuild')
    p.add_argument('experiment', type=Path)
    p.add_argument('run', type=Path)
    p.add_argument('case_id')
    p.add_argument('output', type=Path)
    p.add_argument('--render', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            print(f'Prepared {len(prepare(args.source, args.output, args.protocol))} cases ({args.protocol})')
        elif args.command == 'init-run':
            init_run(args.experiment, args.output, args.model_label, args.kind, read(args.settings) if args.settings else None)
            print('Run initialized; no predictions submitted')
        elif args.command == 'submit':
            print(json.dumps(submit(args.experiment, args.run, args.case_id, args.response), ensure_ascii=False, indent=2))
        elif args.command == 'score':
            report = score_run(args.experiment, args.run, args.output)
            print(json.dumps(dict(status=report['status'], summary=report['summary']), ensure_ascii=False, indent=2))
            print('逐字段诊断：' + str((args.output/'field_diagnostics.csv').resolve()))
        elif args.command == 'validate':
            payload = read(args.response)
            validate_response(payload)
            print(json.dumps(dict(format_valid=True, consistency=consistency(payload, POLICY)), ensure_ascii=False, indent=2))
        elif args.command == 'rebuild':
            result = rebuild_case(args.experiment, args.run, args.case_id, args.output, args.render)
            print(f'Reconstructed {len(result["members"])} members with fixed secondary rules')
    except (ValueError, OSError, KeyError, TypeError, UnicodeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
