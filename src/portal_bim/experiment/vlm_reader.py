# -*- coding: utf-8 -*-
"""VLM 读图客户端：把 ``public/`` 里的题目发给 OpenAI 兼容的多模态接口，原样落盘并登记。

设计约束（与 reading_baseline 的隔离协议一致）：

* **只读** ``<experiment>/public/`` 下的文件；本模块不导入、不打开 ``evaluator/``。
  每次读取都经 :func:`_public_path` 断言路径仍在 public 之下。
* 模型的原始回复**逐字节**保存到 ``<run>/replies/<case_id>.json``，再交给
  ``reading_baseline.submit()`` 入库（由它校验格式、记录指纹）。
* 未提交的 case 保持缺失状态，评分时照常计入分母。

同一个客户端同时支持两种部署，因为两者都是 OpenAI 兼容接口：

* 本地：``vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8000``
  → ``--base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct``
* 云端：阿里云百炼 / 硅基流动 / OpenRouter 等
  → ``--base-url https://dashscope.aliyuncs.com/compatible-mode/v1 --model qwen3-vl-8b-instruct``
* DeepSeek Flash：``--provider deepseek``，密钥使用 ``DEEPSEEK_API_KEY``。
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

from portal_bim.experiment import reading_baseline as rb

DEFAULT_API_KEY_ENV = 'VLM_API_KEY'
PROCESSING_VERSION = 'runtime_response_v1'


def resolve_provider(args, parser, *, require_model=False):
    """Apply provider defaults without changing the existing generic endpoint mode."""
    deepseek = args.provider == 'deepseek'
    args.base_url = args.base_url or ('https://api.deepseek.com' if deepseek else None)
    args.model = args.model or ('deepseek-flash' if deepseek else None)
    args.api_key_env = args.api_key_env or ('DEEPSEEK_API_KEY' if deepseek else DEFAULT_API_KEY_ENV)
    if not args.base_url:
        parser.error('请指定 --base-url，或使用 --provider deepseek')
    if require_model and not args.model:
        parser.error('请指定 --model，或使用 --provider deepseek')
    if hasattr(args, 'max_tokens') and args.max_tokens is None:
        args.max_tokens = 16384 if deepseek else 2048
    if args.reasoning_effort and not deepseek:
        parser.error('--reasoning-effort 请与 --provider deepseek 一起使用')
    return args


def _public_path(public_root: pathlib.Path, relative: str) -> pathlib.Path:
    """解析 public 下的相对路径，并断言没有逃出 public。"""
    root = public_root.resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError('Path escapes public/: ' + relative)
    if not target.is_file():
        raise ValueError('Missing file under public/: ' + relative)
    return target


def load_case_inputs(experiment: pathlib.Path):
    """读出提示词、空答题卡与每个 case 的三张图；只访问 public/。

    模板随请求发送；协议版本由实验包决定，兼容精简答题卡与已有完整答题卡。
    """
    public = (experiment / 'public').resolve()
    manifest = json.loads(_public_path(public, 'manifest.json').read_text(encoding='utf-8'))
    prompt = _public_path(public, 'prompt.md').read_text(encoding='utf-8')
    template = _public_path(public, 'response_template.json').read_text(encoding='utf-8')
    cases = []
    for case in manifest['cases']:
        images = []
        for entry in case['images']:
            path = _public_path(public, entry['file'])
            mime = mimetypes.guess_type(path.name)[0] or 'image/png'
            images.append(dict(view=entry['view'], path=path, mime=mime))
        cases.append(dict(case_id=case['case_id'], images=images))
    return prompt, template, cases


def build_messages(prompt: str, template: str, case, with_template=True, image_detail=None) -> list:
    order = '、'.join(f'{i+1}) {im["view"]}' for i, im in enumerate(case['images']))
    parts = [prompt.rstrip(),
             f"\n\n本次任务：{case['case_id']}。按上面的顺序附上三张图：{order}。"]
    if with_template:
        version = rb.strict_json(template)['schema_version']
        if version == '2.0':
            parts.append('\n按下面的答题卡填写 prediction 中的四项参数，并在 observations 中添加证据。'
                         '保留 schema_version="2.0" 和所有参数键；无法确定的值填 null：\n\n')
        elif version == '1.0':
            parts.append('\n必须严格保持下面这张空答题卡（response_template.json）的**全部字段与'
                         '嵌套结构**，只填入四项几何数值；顶层只能有 schema_version、prediction、'
                         'observations 三个键，不要增加或删除任何键，也不要省略 provenance：\n\n')
        else:
            raise ValueError('Unsupported response schema version')
        parts.append(template.strip())
    parts.append('\n只输出一个 JSON 对象，不要 Markdown 代码块、不要解释文字。')
    content = [dict(type='text', text=''.join(parts))]
    for im in case['images']:
        data = base64.b64encode(im['path'].read_bytes()).decode('ascii')
        image = dict(url=f'data:{im["mime"]};base64,{data}')
        if image_detail:
            image['detail'] = image_detail
        content.append(dict(type='image_url', image_url=image))
    return [dict(role='user', content=content)]


def resolve_extra(args):
    """合并厂商透传参数：--extra-body-file / --extra-body / --no-thinking。

    PowerShell 传参时会吃掉内层双引号（``'{"a": 1}'`` 变成 ``{a: 1}``），所以
    JSON 直传并不可靠；优先用 --no-thinking 或 --extra-body-file。
    """
    deepseek = getattr(args, 'provider', 'generic') == 'deepseek'
    extra = dict(thinking=dict(type='enabled'), reasoning_effort='high') if deepseek else {}

    def merge(value):
        if not isinstance(value, dict):
            raise SystemExit('厂商透传参数必须是 JSON 对象')
        reserved = set(value) & {'model', 'messages', 'stream', 'temperature', 'max_tokens'}
        if reserved:
            raise SystemExit('透传参数不能覆盖 ' + ', '.join(sorted(reserved)) + '；请使用对应命令行选项')
        extra.update(value)

    path = getattr(args, 'extra_body_file', None)
    if path:
        merge(json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig')))
    raw = getattr(args, 'extra_body', None)
    if raw:
        try:
            merge(json.loads(raw))
        except json.JSONDecodeError as exc:
            raise SystemExit(
                f'× --extra-body 不是合法 JSON：{exc}\n'
                f'  实际收到的值：{raw!r}\n'
                '  多半是 PowerShell 吃掉了内层双引号。三种可靠写法：\n'
                '    1) --no-thinking                      （按 provider 关闭思考）\n'
                '    2) --extra-body-file params.json      （把 JSON 写进文件）\n'
                "    3) --extra-body '{\\\"enable_thinking\\\": false}'   （手工转义，不推荐）")
    if getattr(args, 'no_thinking', False):
        if deepseek:
            extra['thinking'] = dict(type='disabled')
        else:
            extra['enable_thinking'] = False
    if deepseek:
        if 'enable_thinking' in extra:
            raise SystemExit('DeepSeek 使用 thinking.type；请改用 --no-thinking')
        thinking = extra.get('thinking')
        if not isinstance(thinking, dict) or thinking.get('type') not in ('enabled', 'disabled'):
            raise SystemExit('DeepSeek thinking.type 必须是 enabled 或 disabled')
        if thinking['type'] == 'disabled':
            extra.pop('reasoning_effort', None)
        else:
            if getattr(args, 'reasoning_effort', None):
                extra['reasoning_effort'] = args.reasoning_effort
            if extra.get('reasoning_effort') not in ('low', 'high', 'max'):
                raise SystemExit('DeepSeek reasoning_effort 必须是 low、high 或 max')
    return extra or None


def post_chat(base_url, api_key, model, messages, temperature, max_tokens, timeout, extra=None):
    """一次 /chat/completions 调用，返回 (原始文本, http 状态, 原始响应体)。"""
    body = dict(model=model, messages=messages, max_tokens=max_tokens, stream=False)
    if temperature is not None:
        body['temperature'] = temperature
    if extra:
        body.update(extra)              # 透传厂商特有参数，如 {"enable_thinking": false}
    body = json.dumps(body).encode('utf-8')
    request = urllib.request.Request(base_url.rstrip('/') + '/chat/completions', data=body, method='POST')
    request.add_header('Content-Type', 'application/json')
    if api_key:
        request.add_header('Authorization', 'Bearer ' + api_key)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode('utf-8')
        status = response.status
    payload = json.loads(raw)
    message = payload['choices'][0]['message']
    content = message.get('content')
    if isinstance(content, list):                     # 少数实现返回分段内容
        content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        reason = payload['choices'][0].get('finish_reason')
        hint = '；请提高 --max-tokens，或使用 --no-thinking' if reason == 'length' else ''
        raise ValueError(f'Empty response content (finish_reason={reason}){hint}')
    return content, status, raw


TIMEOUT_HINT = ('  VL 模型首次调用可能冷启动，或默认开启了 thinking。'
                '加大 --timeout，或用 --no-thinking 关闭思考。')


def probe_png(size=64):
    """生成一张 size×size 的纯白 PNG（stdlib，无依赖）。

    不能再用 1×1：Qwen3-VL 系列要求边长 > 28，否则返回
    ``20015 height(1) or width(1) must be larger than 28``。
    """
    import struct
    import zlib
    raw = b''.join(b'\x00' + b'\xff\xff\xff' * size for _ in range(size))

    def chunk(tag, data):
        return (struct.pack('>I', len(data)) + tag + data
                + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff))

    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 9))
            + chunk(b'IEND', b''))


def load_api_key(args):
    """取 key 并做基本清洗；返回 (清洗后的 key, 来源说明, 原始值)。"""
    source = '--api-key' if getattr(args, 'api_key', None) else f'环境变量 {args.api_key_env}'
    raw = (args.api_key or os.environ.get(args.api_key_env, '')) or ''
    key = raw.strip().strip('"').strip("'").strip()
    if not key:
        raise SystemExit(f'缺少 API key：加 --api-key，或设置环境变量 {args.api_key_env}')
    return key, source, raw


def key_hint(key, source, raw) -> str:
    """把 key 的可疑之处直接说出来，省得对着 401 猜。"""
    bits = [f'来源：{source}', f'清洗后长度 {len(key)}']
    if raw != key:
        bits.append('已自动去掉首尾空白或引号')
    bits.append(f'前缀 {key[:6]}… 尾部 …{key[-4:]}')
    if len(key) < 20:
        bits.append('⚠ 长度明显偏短，很可能没复制全')
    if any(ch.isspace() for ch in key):
        bits.append('⚠ 中间夹了空白字符')
    if any(ord(ch) > 0x7F for ch in key):
        bits.append('⚠ 含非 ASCII 字符（可能是中文输入法全角符号）')
    if not key.startswith('sk-'):
        bits.append('⚠ 硅基流动的 key 通常以 sk- 开头')
    return '  key 体检 → ' + '；'.join(bits)


def http_get_json(url, api_key, timeout=30.0):
    request = urllib.request.Request(url, method='GET')
    if api_key:
        request.add_header('Authorization', 'Bearer ' + api_key)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def explain_http_error(exc) -> str:
    """把 HTTP 错误翻译成可操作的提示，省得对着 401 猜。"""
    code = getattr(exc, 'code', None)
    detail = ''
    try:
        detail = exc.read().decode('utf-8', 'replace')[:300].replace('\n', ' ')
    except Exception:
        pass
    hints = {
        400: '请求被拒：模型名不对、图片过大，或参数不被支持',
        401: 'key 无效，或 key 与服务地域不匹配（阿里云国内站/国际站端点不同）',
        402: '余额不足，请到当前 API 服务平台检查余额和计费状态',
        403: 'key 有效但无权限：模型未开通/未授权，或余额不足',
        404: '路径或模型名不存在：按厂商文档确认 base_url 和完整模型名',
        429: '触发限流或额度用尽，稍后重试',
        500: '平台内部错误，稍后重试',
        502: '网关错误，通常是平台侧问题或模型冷启动失败，稍后重试',
        503: '服务暂不可用（模型可能正在冷启动），稍后重试',
        504: '网关超时，稍后重试或减小图片尺寸',
    }
    head = f'HTTP {code}' if code else type(exc).__name__
    text = f'{head}: {hints.get(code, "见平台错误码文档")}'
    return f'{text}｜{detail}' if detail else text


def _probe(base, api_key, args, extra=None) -> int:
    """发一张 64×64 小图，验证 key + 模型名 + 视觉链路真的通。"""
    probe_url = 'data:image/png;base64,' + base64.b64encode(probe_png()).decode('ascii')
    messages = [dict(role='user', content=[
        dict(type='text', text='只回复两个字：OK'),
        dict(type='image_url', image_url=dict(url=probe_url))])]
    if args.provider == 'deepseek':
        # This is a connectivity check; 64 tokens must not be consumed by reasoning.
        extra = dict(extra or {}, thinking=dict(type='disabled'))
        extra.pop('reasoning_effort', None)
        print('  DeepSeek 视觉探测使用非思考模式；正式运行配置保持不变')
    try:
        content, status, _ = post_chat(base, api_key, args.model, messages, 0.0, 64,
                                       args.timeout, extra)
    except urllib.error.HTTPError as exc:
        print('× 视觉探测失败 —— ' + explain_http_error(exc))
        return 1
    except urllib.error.URLError as exc:
        # URLError 是 OSError 的子类，必须排在 (TimeoutError, OSError) 之前，
        # 否则连接被拒、DNS 失败都会被误报成超时。
        if isinstance(exc.reason, TimeoutError) or 'timed out' in str(exc.reason):
            print(f'× 视觉探测超时（{args.timeout:.0f}s 内没有响应）')
            print(TIMEOUT_HINT)
        else:
            print(f'× 视觉探测失败（网络不通）：{exc.reason}')
        return 1
    except TimeoutError as exc:                     # 已建连后读取超时，会以裸异常抛出
        print(f'× 视觉探测超时（{args.timeout:.0f}s 内没有响应）：{exc}')
        print(TIMEOUT_HINT)
        return 1
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f'× 视觉探测失败：{type(exc).__name__}: {exc}')
        return 1
    print(f'√ 视觉链路通（HTTP {status}），模型回复：{content.strip()[:60]!r}')
    return 0


def command_check(args) -> int:
    """验证 key / 端点 / 模型名，可选发一张 64×64 图探测视觉链路。"""
    base = args.base_url.rstrip('/')
    extra = resolve_extra(args)
    api_key, source, raw_key = load_api_key(args)
    if args.skip_models:
        if not args.model:
            raise SystemExit('--skip-models 需要同时给 --model')
        return _probe(base, api_key, args, extra)
    try:
        payload = http_get_json(base + '/models', api_key, args.timeout)
    except urllib.error.HTTPError as exc:
        print('× 取模型列表失败 —— ' + explain_http_error(exc))
        print(key_hint(api_key, source, raw_key))
        print('  可加 --skip-models 直接发探测请求，绕开模型列表接口')
        return 1
    except urllib.error.URLError as exc:
        raise SystemExit(f'× 连不上 {base}：{exc.reason}')
    ids = [m.get('id', '') for m in payload.get('data', []) if m.get('id')]
    print(f'√ 端点可达：{base}/models 返回 {len(ids)} 个模型')
    if not args.model:
        print('  未指定 --model，前 25 个可用模型：')
        for mid in ids[:25]:
            print('   ', mid)
        if len(ids) > 25:
            print(f'    ... 其余 {len(ids) - 25} 个省略；可用 --model 关键字过滤')
        return 0
    want = args.model.lower()
    if any(m.lower() == want for m in ids):
        print(f'√ 模型名精确匹配：{args.model}')
    else:
        fuzzy = [m for m in ids if want in m.lower() or m.lower().split('/')[-1].startswith(want)]
        if fuzzy:
            print(f'× 列表里没有与 "{args.model}" 完全一致的 id。相近的有：')
            for m in fuzzy[:10]:
                print('   ', m)
        else:
            print(f'× 列表里找不到 "{args.model}"。前 25 个可用：')
            for m in ids[:25]:
                print('   ', mid if False else m)
        print('  提示：把 --model 换成上面某一个"完整 id"（注意大小写和厂商前缀）')
        return 1
    if args.probe:
        return _probe(base, api_key, args, extra)
    print('  （加 --probe 可以再发一张 64×64 小图，验证视觉链路真的通）')
    return 0


def guard_run_settings(run_dir, model_label, kind, settings):
    """已存在的 run 目录必须与本次设置一致，否则拒绝写入。

    否则"改了模型/参数却写进同一个 run"会让 run.json 与实际请求不符，
    评分报告也就说不清这份成绩到底是用什么设置跑出来的。
    """
    path = pathlib.Path(run_dir) / 'run.json'
    if not path.exists():
        return
    existing = json.loads(path.read_text(encoding='utf-8'))
    old_settings = existing.get('settings') or {}
    checks = [('model_label', existing.get('model_label'), model_label),
              ('kind', existing.get('kind'), kind),
              ('extra_body', old_settings.get('extra_body'), settings.get('extra_body')),
              ('base_url', old_settings.get('base_url'), settings.get('base_url'))]
    for name in ('model', 'temperature', 'max_tokens', 'image_detail', 'with_template'):
        if name in old_settings:
            checks.append((name, old_settings[name], settings.get(name)))
    diffs = [c for c in checks if c[1] != c[2]]
    if diffs:
        lines = '\n'.join(f'    {name}: 已记录 {old!r}  ≠  本次 {new!r}' for name, old, new in diffs)
        raise SystemExit(
            f'× 目标 run 目录已存在，但设置与本次不一致：\n{lines}\n'
            '  请使用新的 run 目录保存另一组模型或参数的结果。')


def process_saved_case(run_dir, case_id, expected_version):
    """Process saved raw bytes; no API call and no evaluator/reference access."""
    from portal_bim.experiment import reading_diagnostics as rd

    run_dir = pathlib.Path(run_dir)
    if not rb.re.fullmatch(r'case_\d{4,}', case_id):
        raise ValueError('Invalid case ID')
    raw_path = run_dir/'responses'/(case_id+'.json')
    if not raw_path.exists():
        raw_path = run_dir/'replies'/(case_id+'.json')
    if not raw_path.exists():
        return None
    raw_sha = rb.bp.sha(raw_path)
    receipt_path = run_dir/'receipts'/(case_id+'.json')
    if receipt_path.exists() and rb.read(receipt_path)['raw_sha256'] != raw_sha:
        raise ValueError('Submitted raw response was modified: ' + case_id)
    record_path = run_dir/'processing'/(case_id+'.json')
    normalized_path = run_dir/'normalized'/(case_id+'.json')
    if record_path.exists():
        record = rb.read(record_path)
        if (record.get('processing_version') != PROCESSING_VERSION
                or record.get('raw_sha256') != raw_sha
                or record.get('response_schema_version') != expected_version):
            raise ValueError('Processing record differs from current response/protocol: ' + case_id)
        if record.get('normalized_sha256'):
            if not normalized_path.is_file() or rb.bp.sha(normalized_path) != record['normalized_sha256']:
                raise ValueError('Normalized response was modified or removed: ' + case_id)
        elif normalized_path.exists():
            raise ValueError('Unexpected normalized response: ' + case_id)
        return record
    record, payload = rd.inspect_response(raw_path.read_bytes(), expected_version)
    record.update(processing_version=PROCESSING_VERSION, case_id=case_id, processed_at=rb.now(),
                  response_schema_version=expected_version, raw_file=raw_path.relative_to(run_dir).as_posix(),
                  raw_sha256=raw_sha, normalized_file=None, normalized_sha256=None)
    if record['parse_status'] in ('json', 'markdown_fence_removed'):
        # A parseable payload is saved even if individual fields fail validation.
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        if normalized_path.exists() and normalized_path.read_bytes() != text.encode('utf-8'):
            raise ValueError('Existing normalized response differs from raw reply: ' + case_id)
        if not normalized_path.exists():
            rb.bp.save(normalized_path, payload)
        record.update(normalized_file=normalized_path.relative_to(run_dir).as_posix(),
                      normalized_sha256=rb.bp.sha(normalized_path))
    elif normalized_path.exists():
        raise ValueError('Unexpected normalized response for unparseable reply: ' + case_id)
    rb.bp.save(record_path, record)
    return record


def processing_message(record):
    if record['parse_status'] == 'invalid_json':
        return 'JSON解析失败 — ' + record['parse_error']
    parts = ['JSON解析成功' + ('（已去除外层代码块）' if record['parse_status'] == 'markdown_fence_removed' else '')]
    if record['response_issues']:
        parts.append('响应结构问题：' + ' | '.join(record['response_issues']))
    labels = dict(span_m='跨度', eave_height_m='檐高', roof_slope='坡度', frame_positions_m='纵向轴线')
    unknown = sum(v['status'] == 'unknown' for v in record['fields'].values())
    valid = sum(v['status'] == 'valid' for v in record['fields'].values())
    if valid:
        parts.append(f'{valid}项参数通过校验')
    if unknown:
        parts.append(f'{unknown}项参数未知')
    statuses = dict(missing_field='字段缺失', invalid_type='类型错误', constraint_violation='违反取值约束')
    for field, entry in record['fields'].items():
        status = entry['status']
        if field == 'frame_positions_m' and status == 'constraint_violation' and not 2 <= entry['predicted_frame_count'] <= 9:
            parts.append(f"轴线列表{entry['predicted_frame_count']}项（允许2～9项）")
        elif status in statuses:
            parts.append(labels[field] + statuses[status])
    if record['observation_issues']:
        parts.append(f"{len(record['observation_issues'])}条证据格式问题")
    if not record['normalized_protocol_valid'] and not (record['response_issues'] or record['observation_issues']
            or any(v['status'] in statuses for v in record['fields'].values())):
        parts.append('协议校验未通过：' + str(record['normalized_protocol_error']))
    return '；'.join(parts)


def process_existing(args):
    manifest, _ = rb.check_run(args.experiment, args.run_dir)
    cases = [case['case_id'] for case in manifest['cases']]
    if args.only:
        wanted = {case.strip() for case in args.only.split(',') if case.strip()}
        if not wanted or wanted - set(cases):
            raise ValueError('Unknown or empty case selection')
        cases = [case for case in cases if case in wanted]
    processed = missing = 0
    for case_id in cases:
        record = process_saved_case(args.run_dir, case_id, manifest.get('response_schema_version', '1.0'))
        if record is None:
            print(f'  {case_id}: 尚无回复，跳过')
            missing += 1
        else:
            print(f'  {case_id}: {processing_message(record)}')
            processed += 1
    print(f'离线处理 {processed}，无回复 {missing}；结果在 {args.run_dir.resolve()/"processing"}；未调用模型。')
    return 0


def save_api_response(run_dir, case_id, raw):
    """Keep API metadata separate from the final answer used for scoring."""
    payload = json.loads(raw) if isinstance(raw, str) else raw
    path = run_dir / 'api_responses' / f'{case_id}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)).encode('utf-8'))
    choices = payload.get('choices') or [{}]
    return dict(api_response_file=path.relative_to(run_dir).as_posix(),
                response_model=payload.get('model'), usage=payload.get('usage'),
                finish_reason=choices[0].get('finish_reason'))


def run(args) -> int:
    experiment = pathlib.Path(args.experiment).resolve()
    run_dir = pathlib.Path(args.run_dir).resolve()
    prompt, template, cases = load_case_inputs(experiment)
    if args.only:
        wanted = {c.strip() for c in args.only.split(',') if c.strip()}
        cases = [c for c in cases if c['case_id'] in wanted]
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit('No cases selected')

    local = any(host in args.base_url for host in ('127.0.0.1', 'localhost'))
    api_key = (load_api_key(args)[0] if not local and not args.dry_run
               else (args.api_key or os.environ.get(args.api_key_env, '')))
    if not api_key and not local and not args.dry_run:
        raise SystemExit(f'缺少 API key：请设置环境变量 {args.api_key_env}，'
                         f'或用 --api-key-env 指定别的变量名')

    extra = resolve_extra(args)
    deepseek = args.provider == 'deepseek'
    image_detail = 'original' if deepseek else None
    temperature = args.temperature
    if deepseek and extra['thinking']['type'] == 'enabled':
        # DeepSeek ignores temperature in thinking mode; do not record it as applied.
        temperature = None
        print(f'DeepSeek Flash：思考模式（{extra["reasoning_effort"]}），不发送 temperature；'
              f'max_tokens={args.max_tokens}')
    settings = {}
    if args.settings_json:
        settings.update(json.loads(pathlib.Path(args.settings_json).read_text(encoding='utf-8')))
    settings.update(client='portal_bim.experiment.vlm_reader', base_url=args.base_url,
                    model=args.model, temperature=temperature, max_tokens=args.max_tokens,
                    with_template=not args.no_template, extra_body=extra,
                    prompt_sha256=rb.bp.sha((experiment / 'public' / 'prompt.md')))
    if deepseek:
        settings.update(provider=args.provider, image_detail=image_detail)

    if args.dry_run:
        print(f'[dry-run] {len(cases)} 个 case，模型 {args.model}，端点 {args.base_url}')
        print(f'  密钥变量 {args.api_key_env}；max_tokens={args.max_tokens}；透传参数 {extra}')
        print(f'  提示词 {len(prompt)} 字 + {"答题卡 " + str(len(template)) + " 字" if not args.no_template else "（未附答题卡）"}')
        for case in cases[:3]:
            messages = build_messages(prompt, template, case, with_template=not args.no_template,
                                      image_detail=image_detail)
            images = [p for p in messages[0]['content'] if p['type'] == 'image_url']
            print(f'  {case["case_id"]}: 文本 {len(messages[0]["content"][0]["text"])} 字，'
                  f'图片 {len(images)} 张，base64 合计 '
                  f'{sum(len(p["image_url"]["url"]) for p in images)//1024} KB')
        if len(cases) > 3:
            print(f'  ... 其余 {len(cases)-3} 个省略')
        return 0

    guard_run_settings(run_dir, args.model_label or args.model, args.kind, settings)
    if not (run_dir / 'run.json').exists():
        rb.init_run(experiment, run_dir, args.model_label or args.model, args.kind, settings)
        print(f'已开运行 {run_dir.name}（kind={args.kind}）')
    manifest, _ = rb.check_run(experiment, run_dir)
    expected_version = manifest.get('response_schema_version', '1.0')

    replies = run_dir / 'replies'
    replies.mkdir(parents=True, exist_ok=True)
    log = (replies / '_log.jsonl').open('a', encoding='utf-8')
    done = skipped = failed = 0
    for case in cases:
        case_id = case['case_id']
        if (run_dir / 'responses' / f'{case_id}.json').exists():
            processed = process_saved_case(run_dir, case_id, expected_version)
            print(f'  {case_id}: 已提交，跳过模型请求；{processing_message(processed)}')
            skipped += 1
            continue
        saved_reply = replies / f'{case_id}.json'
        if saved_reply.exists():
            if not args.no_submit:
                rb.submit(experiment, run_dir, case_id, saved_reply)
            processed = process_saved_case(run_dir, case_id, expected_version)
            print(f'  {case_id}: 使用已保存回复，跳过模型请求；{processing_message(processed)}'
                  + ('；未提交' if args.no_submit else '；已登记'))
            skipped += 1
            continue
        messages = build_messages(prompt, template, case, with_template=not args.no_template,
                                  image_detail=image_detail)
        error = None
        content = None
        status = None
        raw_response = None
        started = time.perf_counter()
        for attempt in range(args.retries + 1):
            try:
                content, status, raw_response = post_chat(args.base_url, api_key, args.model, messages,
                                                          temperature, args.max_tokens, args.timeout, extra)
                error = None
                break
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError,
                    ValueError, KeyError, json.JSONDecodeError) as exc:
                # HTTP 错误必须带上响应体：400/422 这类是服务器在说明原因，
                # 只报 "Bad Request" 等于把最有用的信息丢了。
                error = (explain_http_error(exc) if isinstance(exc, urllib.error.HTTPError)
                         else f'{type(exc).__name__}: {exc}')
                if attempt < args.retries:
                    time.sleep(2 * (attempt + 1))
        elapsed = time.perf_counter() - started
        record = dict(case_id=case_id, model=args.model, base_url=args.base_url,
                      http_status=status, seconds=round(elapsed, 2), error=error)
        if content is None:
            print(f'  {case_id}: 请求失败 {error}')
            failed += 1
        else:
            record.update(save_api_response(run_dir, case_id, raw_response))
            reply = replies / f'{case_id}.json'
            reply.write_bytes(content.encode('utf-8'))      # Preserve API text, including original line endings.
            record['raw_sha256'] = rb.bp.sha(reply)
            if not args.no_submit:
                receipt = rb.submit(experiment, run_dir, case_id, reply)
                record['format_valid'] = receipt['format_valid']
                record['validation_error'] = receipt['validation_error']
            processed = process_saved_case(run_dir, case_id, expected_version)
            record.update(parse_status=processed['parse_status'],
                          normalized_protocol_valid=processed['normalized_protocol_valid'],
                          field_statuses={f: v['status'] for f, v in processed['fields'].items()},
                          processing_file=f'processing/{case_id}.json', normalized_file=processed['normalized_file'])
            print(f'  {case_id}: {processing_message(processed)}' + ('；已保存，未提交' if args.no_submit else ''))
            if record['finish_reason'] == 'length':
                print('    模型达到输出预算，回复可能被截断；查看 api_responses，调整 --max-tokens 后另建 run')
            done += 1
        log.write(json.dumps(record, ensure_ascii=False) + '\n')
        log.flush()
    log.close()
    print(f'\n完成 {done}，跳过 {skipped}，失败 {failed}；回复与日志在 {replies}')
    if failed:
        print('失败的 case 未提交，评分时会计入分母（缺失）。可重跑本命令续传。')
    return 0


def build_run_parser():
    parser = argparse.ArgumentParser(prog='vlm_reader run', description=__doc__.splitlines()[0])
    parser.add_argument('experiment', type=pathlib.Path, help='实验目录（要用里面的 public/）')
    parser.add_argument('run_dir', type=pathlib.Path, help='本次运行的目录（不存在则自动 init-run）')
    parser.add_argument('--provider', choices=('generic', 'deepseek'), default='generic',
                        help='deepseek 自动配置官方 Flash；默认 generic 沿用手动端点')
    parser.add_argument('--model', help='模型名；DeepSeek 默认 deepseek-flash')
    parser.add_argument('--base-url', help='OpenAI 兼容端点；DeepSeek 默认 https://api.deepseek.com')
    parser.add_argument('--api-key', help='直接给 key（不如环境变量安全，临时用）')
    parser.add_argument('--api-key-env',
                        help='密钥变量：DeepSeek 默认 DEEPSEEK_API_KEY，其他默认 VLM_API_KEY')
    parser.add_argument('--model-label', help='写进 run.json 的标签，默认用 --model')
    parser.add_argument('--kind', choices=('manual', 'model', 'synthetic_test'), default='model',
                        help='running 类型；真模型用 model（默认）')
    parser.add_argument('--settings-json', type=pathlib.Path, help='额外记录的推理设置（JSON 对象）')
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--max-tokens', type=int, help='输出预算；DeepSeek 默认 16384，其他默认 2048')
    parser.add_argument('--timeout', type=float, default=300.0,
                        help='单次请求超时秒数（VL 模型可能冷启动或开 thinking，默认 300）')
    parser.add_argument('--extra-body', help='透传厂商参数（JSON 字符串）；'
                        'PowerShell 会吃掉内层双引号，建议改用 --no-thinking 或 --extra-body-file')
    parser.add_argument('--extra-body-file', help='从 JSON 文件读取透传参数（避免命令行引号问题）')
    parser.add_argument('--no-thinking', action='store_true',
                        help='关闭思考；DeepSeek 使用 thinking.type=disabled，其他使用 enable_thinking=false')
    parser.add_argument('--reasoning-effort', choices=('low', 'high', 'max'),
                        help='DeepSeek 思考强度，默认 high')
    parser.add_argument('--retries', type=int, default=1)
    parser.add_argument('--limit', type=int, help='只跑前 N 个 case')
    parser.add_argument('--only', help='只跑指定 case，逗号分隔')
    parser.add_argument('--dry-run', action='store_true', help='不联网、不提交，只检查会发什么')
    parser.add_argument('--no-submit', action='store_true', help='保存回复但不 submit')
    parser.add_argument('--no-template', action='store_true',
                        help='不附 response_template.json（仅用于复现早期缺模板的失败批次）')
    return parser


def build_check_parser():
    parser = argparse.ArgumentParser(prog='vlm_reader check',
                                     description='验证 key / 端点 / 模型名，并列出平台可用模型')
    parser.add_argument('--provider', choices=('generic', 'deepseek'), default='generic')
    parser.add_argument('--base-url', help='DeepSeek 默认 https://api.deepseek.com')
    parser.add_argument('--model', help='要核对的模型 id；不给则列出可用模型')
    parser.add_argument('--api-key')
    parser.add_argument('--api-key-env', help='DeepSeek 默认 DEEPSEEK_API_KEY，其他默认 VLM_API_KEY')
    parser.add_argument('--timeout', type=float, default=120.0,
                        help='单次请求超时秒数（默认 120；冷启动或 thinking 可加大）')
    parser.add_argument('--extra-body', help='透传厂商参数（JSON 字符串）；'
                        'PowerShell 会吃掉内层双引号，建议改用 --no-thinking 或 --extra-body-file')
    parser.add_argument('--extra-body-file', help='从 JSON 文件读取透传参数（避免命令行引号问题）')
    parser.add_argument('--no-thinking', action='store_true', help='按 provider 的格式关闭思考')
    parser.add_argument('--reasoning-effort', choices=('low', 'high', 'max'), help='DeepSeek 默认 high')
    parser.add_argument('--probe', action='store_true', help='再发一张 64×64 小图，验证视觉链路')
    parser.add_argument('--skip-models', action='store_true',
                        help='跳过 GET /models，直接用 --model 发探测请求')
    return parser


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('check', 'run', 'process'):
        command, argv = argv[0], argv[1:]
    else:
        command = 'run'                     # 兼容省略子命令的旧写法
    if command == 'check':
        parser = build_check_parser()
        return command_check(resolve_provider(parser.parse_args(argv), parser))
    if command == 'process':
        parser = argparse.ArgumentParser(prog='vlm_reader process', description='离线解析已有回复；不调用模型、不读取评分答案')
        parser.add_argument('experiment', type=pathlib.Path)
        parser.add_argument('run_dir', type=pathlib.Path)
        parser.add_argument('--only', help='指定 case，逗号分隔')
        try:
            return process_existing(parser.parse_args(argv))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    parser = build_run_parser()
    return run(resolve_provider(parser.parse_args(argv), parser, require_model=True))


if __name__ == '__main__':
    raise SystemExit(main())
