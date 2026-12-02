"""Building-level truth, nullable reading results and deterministic IFC reconstruction.

This contract supports configured detailed single-span portals. It does not ask
the reader to predict B-reps, IFC GUIDs or arbitrary Python. No random sampling
is used in reconstruction. The geometry template supplies fixed detailing.
"""
import argparse
import copy
import hashlib
import json
import math
import shutil
from numbers import Real
from pathlib import Path

from portal_bim.params.building_schema import check, schema

TOLERANCE = 1e-9
TEMPLATE_FILES = ('building_parameters.py', 'building_schema.py', 'config.py', 'layout_config.py',
                  'layout_frame.py', 'detailed_frame.py', 'joint_detail.py', 'bracing.py', 'ifc_writer.py')
# 源码迁到 src/portal_bim 后这些模块不再同目录，按包内相对路径解析；
# manifest 的键仍是裸文件名，保持与既有数据集清单的兼容。
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATHS = {
    'building_parameters.py': 'params/building_parameters.py',
    'building_schema.py': 'params/building_schema.py',
    'config.py': 'config.py',
    'layout_config.py': 'core/layout_config.py',
    'layout_frame.py': 'core/layout_frame.py',
    'detailed_frame.py': 'core/detailed_frame.py',
    'joint_detail.py': 'core/joint_detail.py',
    'bracing.py': 'core/bracing.py',
    'ifc_writer.py': 'core/ifc_writer.py',
}


def template_path(name):
    """模板文件的真实路径（包内相对路径）。"""
    return PACKAGE_ROOT / TEMPLATE_PATHS[name]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atoms(value, path='/parameters'):
    """Arrays are atomic to preserve indexing, emptiness and provenance on completion."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from atoms(item, path + '/' + key)
    else:
        yield path, value


def has_null(value):
    if value is None:
        return True
    if isinstance(value, (list, dict)):
        return any(has_null(v) for v in (value.values() if isinstance(value, dict) else value))
    return False


def inactive(path, parameters):
    c = parameters['construction']
    return ((path == '/parameters/construction/joint_settings' and c['joint_mode'] == 'simple') or
            (path == '/parameters/construction/bracing_settings' and c['bracing_mode'] == 'none'))


def evidence(parameters, source):
    return {path: dict(source='not_applicable' if inactive(path, parameters) else
                        'unknown' if has_null(value) else source, references=[])
            for path, value in atoms(parameters)}


def document(parameters, kind='model_truth'):
    result = dict(schema_version='1.0', building_type='single_span_dual_slope_portal_frame',
                  units='m', section_dimension_units='mm',
                  coordinate_system='IFC_X_longitudinal_Y_transverse_Z_up',
                  record_kind=kind, parameters=parameters,
                  provenance=evidence(parameters, 'source_model' if kind == 'model_truth' else 'unverified_prediction'))
    validate(result)
    return result


def export_truth(sample):
    if sample.get('structure_mode') != 'detailed' or 'layout' not in sample:
        raise ValueError('v1 requires a configured detailed layout; legacy basic/unconfigured samples are unsupported')
    p, layout = sample['params'], sample['layout']
    parameters = dict(
        geometry=dict(span_m=p['span'], eave_height_m=p['eave_height'], roof_slope=p['roof_slope'],
                      frame_positions_m=copy.deepcopy(layout['frame_positions_m'])),
        layout=dict(transverse_axes_m=copy.deepcopy(layout['transverse_axes_m']),
                    gable_posts_m=copy.deepcopy(layout['gable_posts_m']),
                    doors=[{k: d[k] for k in ('id', 'wall', 'center_m', 'width_m', 'height_m')} for d in layout['doors']],
                    wall_girt_levels_m=copy.deepcopy(layout['wall_girt_levels_m'])),
        sections={role: v[0] for role, v in layout['sections'].items()},
        construction=dict(template_id='configured_portal_v1', joint_mode=sample.get('joint_mode', 'simple'),
                          joint_settings=copy.deepcopy(sample.get('joint_settings')),
                          bracing_mode='standard' if 'bracing' in sample else 'none',
                          bracing_settings=copy.deepcopy(sample.get('bracing', {}).get('settings'))))
    return document(parameters)


def empty_prediction():
    """A schema-shaped blank, independent of any sample or answer."""
    def blank(spec):
        if 'const' in spec:
            return spec['const']
        if spec.get('type') == 'object':
            return {k: blank(v) for k, v in spec['properties'].items()}
        return None
    return document(blank(schema()['properties']['parameters']), 'prediction')


def validate(doc, require_complete=False):
    check(doc, schema())
    p = doc['parameters']
    values = dict(atoms(p))
    if set(values) != set(doc['provenance']):
        raise ValueError('provenance paths must exactly match parameter atoms')
    unknown = []
    for path, value in values.items():
        source = doc['provenance'][path]['source']
        if isinstance(value, list) and has_null(value):
            raise ValueError(path + ': arrays are atomic; use a complete array or null')
        if inactive(path, p):
            if value is not None or source != 'not_applicable':
                raise ValueError(path + ': inactive settings must be null/not_applicable')
        elif has_null(value):
            if source != 'unknown':
                raise ValueError(path + ': null must be marked unknown')
            unknown.append(path)
        elif source in ('unknown', 'not_applicable'):
            raise ValueError(path + ': known value has incompatible provenance')
        if source == 'drawing_observation' and not doc['provenance'][path]['references']:
            raise ValueError(path + ': drawing observation requires evidence references')
        if source == 'constraint_derived':
            derivation = doc['provenance'][path].get('derivation')
            if not isinstance(derivation, dict) or not derivation.get('formula') or not derivation.get('inputs'):
                raise ValueError(path + ': constraint-derived values require derivation formula and inputs')
        if doc['record_kind'] == 'model_truth' and source not in ('source_model', 'not_applicable'):
            raise ValueError('model truth may only contain source_model/not_applicable provenance')
        if doc['record_kind'] != 'model_truth' and source == 'source_model':
            raise ValueError('reading/resolved results must not claim source-model truth')
    if unknown and (require_complete or doc['record_kind'] != 'prediction'):
        raise ValueError('Unresolved parameters: ' + ', '.join(unknown))
    # Validate known section strings even in partial predictions.
    from portal_bim.core.layout_config import ROLES, section, ordered
    for role, value in p['sections'].items():
        if value is not None:
            section(value, ROLES[role])
    g, c = p['geometry'], p['construction']
    xs = g['frame_positions_m']
    if xs is not None and not has_null(xs):
        ordered(xs, 'frame_positions_m', 2.)
        if abs(xs[0]) > 1e-8 or any(b-a > 12 for a, b in zip(xs, xs[1:])):
            raise ValueError('frame_positions_m must start at zero; bay spacing 2..12 m')
    if c['bracing_mode'] == 'standard' and c['joint_mode'] == 'simple':
        raise ValueError('standard bracing requires refined joints')
    for mode, settings, off in (('joint_mode', 'joint_settings', 'simple'),
                                ('bracing_mode', 'bracing_settings', 'none')):
        if c[mode] == off and c[settings] is not None:
            raise ValueError(settings + ' must be null when disabled')
    return dict(ok=True, complete=not unknown, unknown_paths=unknown)


def rebuild_sample(doc):
    validate(doc, require_complete=True)
    from portal_bim.config import PortalFrameParams
    from portal_bim.core.layout_config import section, ROLES
    from portal_bim.core.layout_frame import build_layout_frame
    p = doc['parameters']
    g, c = p['geometry'], p['construction']
    xs = g['frame_positions_m']
    sections = {role: section(value, ROLES[role]) for role, value in p['sections'].items()}
    # The template derives roof-row count from its fixed 1.5 m maximum spacing.
    # n_purlins_per_slope is legacy metadata, not an effective construction input.
    rows = max(2, math.ceil((g['span_m']/2-.6)/1.5)+1)
    params = PortalFrameParams(span=g['span_m'], eave_height=g['eave_height_m'],
                               ridge_height=g['eave_height_m']+g['span_m']*g['roof_slope']/2,
                               roof_slope=g['roof_slope'], bay_spacing=xs[-1]/(len(xs)-1), n_bays=len(xs)-1,
                               column_section=sections['main_column'], rafter_section=sections['rafter'],
                               purlin_section=sections['roof_purlin'], n_purlins_per_slope=rows)
    config = copy.deepcopy(g) | copy.deepcopy(p['layout']) | dict(sections=copy.deepcopy(p['sections']))
    sample = build_layout_frame(params, config)
    if c['joint_mode'] == 'refined':
        from portal_bim.core.joint_detail import refine_joints
        sample = refine_joints(sample, c['joint_settings'])
    if c['bracing_mode'] == 'standard':
        from portal_bim.core.bracing import add_bracing
        sample = add_bracing(sample, c['bracing_settings'])
    return sample


def complete(prediction, defaults):
    """Explicit defaults document only; never consult a sample's truth implicitly."""
    validate(prediction)
    validate(defaults, require_complete=True)
    if prediction['record_kind'] != 'prediction':
        raise ValueError('completion input must have record_kind prediction')
    result = copy.deepcopy(prediction)
    changed = []
    def fill(value, fallback, path):
        if has_null(value) and not isinstance(value, dict):
            changed.append(path)
            return copy.deepcopy(fallback)
        if isinstance(value, dict):
            return {k: fill(v, fallback[k] if isinstance(fallback, dict) else None, path+'/'+k)
                    for k, v in value.items()}
        return value
    result['parameters'] = fill(result['parameters'], defaults['parameters'], '/parameters')
    # Explicitly disabled settings are inactive, rather than copied from defaults.
    c = result['parameters']['construction']
    for mode, setting, off in (('joint_mode', 'joint_settings', 'simple'), ('bracing_mode', 'bracing_settings', 'none')):
        if c[mode] == off:
            c[setting] = None
    result['provenance'] = {}
    for path, value in atoms(result['parameters']):
        if inactive(path, result['parameters']):
            entry = dict(source='not_applicable', references=[])
        elif any(path == root or path.startswith(root+'/') for root in changed):
            entry = dict(source='template_default', references=['explicit_defaults_document'])
        else:
            entry = copy.deepcopy(prediction['provenance'][path])
        result['provenance'][path] = entry
    result['record_kind'] = 'resolved'
    validate(result, require_complete=True)
    rebuild_sample(result)  # Check cross-field and geometric template constraints.
    return result


def comparable(sample):
    return dict(members=sorted(({k: v for k, v in m.items() if k != 'ifc_guid'}
                                for m in sample['members']), key=lambda m: m['id']),
                connections=sorted(sample['connections'], key=lambda c: (c['a'], c['b'], c['kind'])),
                detail_rules=sample['detail_rules'])


def differences(a, b, path='$', limit=20):
    result = []
    def walk(x, y, key):
        if len(result) >= limit:
            return
        if isinstance(x, Real) and isinstance(y, Real) and not isinstance(x, bool) and not isinstance(y, bool):
            if not math.isclose(x, y, rel_tol=0., abs_tol=TOLERANCE):
                result.append(key)
        elif isinstance(x, dict) and isinstance(y, dict):
            if x.keys() != y.keys():
                result.append(key + ': keys differ')
            for k in sorted(x.keys() & y.keys()):
                walk(x[k], y[k], key+'/'+k)
        elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
            if len(x) != len(y):
                result.append(key + ': lengths differ')
            for i, (xx, yy) in enumerate(zip(x, y)):
                walk(xx, yy, f'{key}/{i}')
        elif type(x) is not type(y) or x != y:
            result.append(key)
    walk(a, b, path)
    return result


def roundtrip(sample, truth):
    rebuilt = rebuild_sample(truth)
    errors = differences(comparable(sample), comparable(rebuilt))
    if errors:
        raise ValueError('Reconstruction mismatch: ' + ', '.join(errors))
    return dict(ok=True, member_count=len(rebuilt['members']), connection_count=len(rebuilt['connections']),
                numeric_absolute_tolerance=TOLERANCE,
                compared='member IDs/roles/sections, all primitive/cut/clip records, connection graph and detail rules; IFC GUIDs excluded')


def reconstruct(doc, output, *, render=False, sample_id=0):
    from portal_bim.core.detailed_frame import write_detailed_ifc
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Reconstruction requires a new empty output directory')
    sample = rebuild_sample(doc)
    sample.update(sample_id=sample_id, drawing_mode='solid', annotated=False, show_hidden=False)
    out.mkdir(parents=True, exist_ok=True)
    write_detailed_ifc(sample, out/'model.ifc')
    save(out/'detail_model.json', sample)
    save(out/'building_parameters.json', doc)
    if render:
        from portal_bim.core.generate_detailed import export_detailed_views
        from portal_bim.drawing.draw_engineering import draw_engineering_all
        export_detailed_views(sample, out, False, False)
        draw_engineering_all(out, out/'engineering')
    save(out/'reconstruction.json', dict(ok=True, rendered=render, member_count=len(sample['members']),
                                       input_sha256=sha(out/'building_parameters.json'), ifc_sha256=sha(out/'model.ifc')))
    return sample


def compare_ifc(source, rebuilt):
    """Independent IFC B-rep validity, volume and bounds check per stable member ID."""
    from portal_bim.drawing.draw_ifc import load_solids
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepBndLib import brepbndlib
    def measure(path):
        result = {}
        for solid in load_solids(path):
            props = GProp_GProps()
            brepgprop.VolumeProperties(solid.shape, props)
            box = Bnd_Box()
            brepbndlib.Add(solid.shape, box)
            if not BRepCheck_Analyzer(solid.shape).IsValid() or props.Mass() <= 1e-10:
                raise ValueError('Invalid IFC solid: ' + solid.member_id)
            if solid.member_id in result:
                raise ValueError('Duplicate IFC member ID')
            result[solid.member_id] = dict(volume_m3=props.Mass(), bounds_m=list(box.Get()), role=solid.role)
        return result
    a, b = measure(source), measure(rebuilt)
    errors = differences(a, b)
    if errors:
        raise ValueError('IFC measurement mismatch: ' + ', '.join(errors))
    return dict(ok=True, member_count=len(a), absolute_tolerance=TOLERANCE,
                compared='IFC B-rep validity, per-member role, volume and axis-aligned bounds; not a shape-equivalence proof',
                source_ifc_sha256=sha(source), rebuilt_ifc_sha256=sha(rebuilt))


def pair_rows(records):
    return [dict(sample_key=r['sample_key'], geometry_group_id=r['geometry_group_id'],
                 input_view_sets={variant: [im['file'] for im in r['images'] if im['variant'] == variant]
                                  for variant in ('engineering', 'clean', 'annotated')
                                  if any(im['variant'] == variant for im in r['images'])}, target_file=r['truth_file'],
                 target_status='model_truth_observability_not_reviewed') for r in records]


def export_dataset(source, output, *, write_ifc=False, verify_ifc=False, engineering_root=None, sample_ids=None):
    from portal_bim.params.export_training_labels import geometry_group
    from portal_bim.audit.audit_dataset import audit_dataset
    source, out = Path(source).resolve(), Path(output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Parameter export requires a new empty output directory')
    samples = read(source/'metadata.json')
    source_count=len(samples)
    if sample_ids is not None:
        requested=set(sample_ids)
        if not requested or requested-{s['sample_id'] for s in samples}:raise ValueError('Unknown/empty sample selection')
        samples=[s for s in samples if s['sample_id'] in requested]
    # Validate every sample and deterministic replay before publishing any output.
    prepared = [(s, export_truth(s)) for s in samples]
    checks = [roundtrip(s, truth) for s, truth in prepared]
    audit = audit_dataset(source, expected_count=source_count)
    if not audit.ok:
        raise ValueError('Source dataset audit failed: ' + str(audit))
    engineering_paths={}
    for sample in samples:
        key=f'sample_{sample["sample_id"]:04d}'
        engineering=Path(engineering_root)/key if engineering_root is not None else source/key/'engineering'
        if engineering_root is not None and not (engineering/'annotations.json').exists():raise ValueError('Missing engineering preview for '+key)
        if (engineering/'annotations.json').exists():
            from portal_bim.params.export_training_labels import engineering_annotations
            engineering_annotations(sample,source/key,engineering,verify_images=True)
            engineering_paths[key]=engineering
    out.mkdir(parents=True, exist_ok=True)
    save(out/'parameter_audit.json', dict(ok=False, status='in_progress'))
    save(out/'building_parameters.schema.json', schema())
    save(out/'prediction_template.json', empty_prediction())
    records = []
    for (sample, truth), checked in zip(prepared, checks):
        key = f'sample_{sample["sample_id"]:04d}'
        print('Exporting building parameters: ' + key, flush=True)
        folder, target = source/key, out/'samples'/key
        save(target/'model_truth.json', truth)
        save(target/'roundtrip.json', checked)
        target.mkdir(parents=True, exist_ok=True)
        sources = {}
        for name in ('detail_model.json', 'model.ifc'):
            dest = target/'source'/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder/name, dest)
            sources[str(dest.relative_to(out)).replace('\\', '/')] = sha(dest)
        images = []
        engineering=engineering_paths.get(key)
        has_engineering=engineering is not None
        for variant in (('clean','annotated','engineering') if has_engineering else ('clean','annotated')):
            if variant == 'annotated' and not sample.get('annotated'):
                continue
            for view, stem in (('plan', 'plan'), ('front', 'front_elevation'), ('side', 'side_elevation')):
                src = engineering/(stem+'.png') if variant=='engineering' else folder/(('annotated/' if variant == 'annotated' else '') + stem + '.png')
                dest = target/'images'/f'{variant}_{view}.png'
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                images.append(dict(view=view, variant=variant, file=dest.relative_to(out).as_posix(), sha256=sha(dest)))
        rec = dict(sample_key=key, geometry_group_id=geometry_group(sample),
                   truth_file=(target/'model_truth.json').relative_to(out).as_posix(),
                   images=images, source_files_sha256=sources, roundtrip=checked)
        if has_engineering:rec['engineering_style']='engineering_compact_v1'
        if write_ifc or verify_ifc:
            reconstruct(truth, target/'reconstructed', sample_id=sample['sample_id'])
            rec['reconstructed_files_sha256'] = {
                path.relative_to(out).as_posix(): sha(path) for path in sorted((target/'reconstructed').iterdir())}
            if verify_ifc:
                rec['ifc_check'] = compare_ifc(folder/'model.ifc', target/'reconstructed/model.ifc')
        records.append(rec)
    manifest = dict(schema_version='1.0', sample_count=len(records), source_dataset=str(source),
                    template_files_sha256={name: sha(template_path(name)) for name in TEMPLATE_FILES},
                    split_policy='Group by geometry_group_id; keep all views/variants of each building together. No split assigned.',
                    supervision_note='Full model truth, NOT automatically a drawing-observable training target. Review observability before supervised training.',
                    clean_image_note='Clean orthographic images lack metric annotations; absolute size cannot in general be recovered without a scale reference.',
                    samples=records)
    save(out/'manifest.json', manifest)
    # One JSONL row per building, separate inputs from answers and diagnostics.
    rows = pair_rows(records)
    (out/'pairs.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    validate_export(out)
    return manifest


def validate_export(output):
    out = Path(output)
    save(out/'parameter_audit.json', dict(ok=False, status='in_progress'))
    manifest = read(out/'manifest.json')
    if read(out/'building_parameters.schema.json') != schema():
        raise ValueError('Exported schema differs from current contract')
    if read(out/'prediction_template.json') != empty_prediction():
        raise ValueError('Prediction template differs from blank contract')
    for name, expected in manifest['template_files_sha256'].items():
        if name not in TEMPLATE_FILES or sha(template_path(name)) != expected:
            raise ValueError('Template source changed: ' + name + '; re-export with the current template')
    if set(manifest['template_files_sha256']) != set(TEMPLATE_FILES):
        raise ValueError('Incomplete template fingerprint')
    if [json.loads(line) for line in (out/'pairs.jsonl').read_text(encoding='utf-8').splitlines()] != pair_rows(manifest['samples']):
        raise ValueError('Input/target pair index differs from manifest')
    if manifest['sample_count'] != len(manifest['samples']) or not manifest['samples']:
        raise ValueError('Invalid manifest sample count')
    def local(relative):
        path = (out/relative).resolve()
        if not path.is_relative_to(out.resolve()):
            raise ValueError('Manifest path escapes dataset')
        return path
    seen, counts, truth_hashes = set(), [], {}
    for rec in manifest['samples']:
        key = rec['sample_key']
        if key in seen or not key.startswith('sample_') or not key[7:].isdigit():
            raise ValueError('Invalid/duplicate sample key')
        seen.add(key)
        expected_source_names = {f'samples/{key}/source/{name}' for name in ('model.ifc', 'detail_model.json')}
        if set(rec['source_files_sha256']) != expected_source_names or rec['truth_file'] != f'samples/{key}/model_truth.json':
            raise ValueError('Source/truth paths differ from sample identity')
        for name, expected in (rec['source_files_sha256'] | rec.get('reconstructed_files_sha256', {})).items():
            if sha(local(name)) != expected:
                raise ValueError('Source hash mismatch: ' + name)
        for image in rec['images']:
            if sha(local(image['file'])) != image['sha256']:
                raise ValueError('Image hash mismatch')
        sample = read(out/'samples'/key/'source/detail_model.json')
        required_views = {(variant, view) for variant in (('clean', 'annotated') if sample.get('annotated') else ('clean',))
                          for view in ('plan', 'front', 'side')}
        if rec.get('engineering_style'):
            if rec['engineering_style']!='engineering_compact_v1':raise ValueError('Unknown engineering drawing style')
            required_views.update(('engineering',view) for view in ('plan','front','side'))
        if len(rec['images']) != len(required_views) or {(im['variant'], im['view']) for im in rec['images']} != required_views:
            raise ValueError('Incomplete or duplicated input view sets')
        truth = read(local(rec['truth_file']))
        if differences(export_truth(sample), truth):
            raise ValueError('Truth differs from source parameters: ' + key)
        from portal_bim.params.export_training_labels import geometry_group
        if rec['geometry_group_id'] != geometry_group(sample):
            raise ValueError('Geometry group mismatch')
        report = roundtrip(sample, truth)
        if report != rec['roundtrip'] or report != read(out/'samples'/key/'roundtrip.json'):
            raise ValueError('Roundtrip report mismatch')
        if 'ifc_check' in rec:
            check_record = rec['ifc_check']
            if (not check_record['ok'] or check_record['source_ifc_sha256'] != sha(out/'samples'/key/'source/model.ifc') or
                    check_record['rebuilt_ifc_sha256'] != sha(out/'samples'/key/'reconstructed/model.ifc')):
                raise ValueError('IFC check hashes differ; rerun geometric verification')
        truth_hashes[rec['truth_file']] = sha(local(rec['truth_file']))
        counts.append(report['member_count'])
    result = dict(ok=True, sample_count=len(counts), member_count=sum(counts),
                  manifest_sha256=sha(out/'manifest.json'), truth_files_sha256=truth_hashes,
                  pairs_sha256=sha(out/'pairs.jsonl'), schema_sha256=sha(out/'building_parameters.schema.json'),
                  scope='source/image hashes, truth provenance, deterministic geometry replay; saved IFC checks bound to hashes')
    save(out/'parameter_audit.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export', help='export truth and building-level input/target pairs')
    export.add_argument('source', type=Path)
    export.add_argument('output', type=Path)
    export.add_argument('--write-ifc', action='store_true')
    export.add_argument('--verify-ifc', action='store_true', help='write IFC and compare source/rebuilt B-rep measurements')
    export.add_argument('--engineering-root',type=Path,help='external sample_XXXX engineering preview root')
    export.add_argument('--sample-ids',type=int,nargs='+',help='export selected source sample IDs')
    rebuild = commands.add_parser('rebuild', help='reconstruct a complete JSON document')
    rebuild.add_argument('input', type=Path)
    rebuild.add_argument('output', type=Path)
    rebuild.add_argument('--render', action='store_true', help='also export IFC-derived views and engineering annotations')
    audit = commands.add_parser('audit')
    audit.add_argument('dataset', type=Path)
    validate_cmd = commands.add_parser('validate')
    validate_cmd.add_argument('input', type=Path)
    validate_cmd.add_argument('--complete', action='store_true')
    complete_cmd = commands.add_parser('complete', help='fill unknowns from explicitly supplied defaults')
    complete_cmd.add_argument('prediction', type=Path)
    complete_cmd.add_argument('defaults', type=Path)
    complete_cmd.add_argument('output', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'export':
            result = export_dataset(args.source, args.output, write_ifc=args.write_ifc, verify_ifc=args.verify_ifc,
                                    engineering_root=args.engineering_root,sample_ids=args.sample_ids)
            print(f'Exported {result["sample_count"]} building parameter records')
        elif args.command == 'rebuild':
            sample = reconstruct(read(args.input), args.output, render=args.render)
            print(f'Reconstructed {len(sample["members"])} members')
        elif args.command == 'audit':
            print(json.dumps(validate_export(args.dataset), ensure_ascii=False, indent=2))
        elif args.command == 'validate':
            doc = read(args.input)
            result = validate(doc, require_complete=args.complete)
            if result['complete']:
                rebuild_sample(doc)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == 'complete':
            if args.output.exists():
                raise ValueError('Completion output already exists')
            save(args.output, complete(read(args.prediction), read(args.defaults)))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
