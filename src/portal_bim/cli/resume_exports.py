"""Resume engineering sheets and learning packages from saved IFC/HLR outputs."""
import argparse
import json
from pathlib import Path
import uuid

from portal_bim.drawing.draw_engineering import FILES, draw_engineering_all
from portal_bim.params.export_training_labels import read, sha, engineering_annotations


def confined(root, path):
    root, path = Path(root).resolve(), Path(path)
    resolved = path.resolve()
    if resolved == root or not resolved.is_relative_to(root) or path.is_symlink():
        raise ValueError('Export path is not a regular child of the dataset: ' + str(path))
    return resolved


def ensure_export(root, target, build, verify):
    """Keep complete outputs; publish a verified replacement without deleting files."""
    target = confined(root, target)
    if target.is_dir():
        try:
            verify(target)
            print('Keep verified export: ' + str(target), flush=True)
            return 'kept'
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print('Incomplete/stale export: ' + str(target) + ' (' + str(exc) + ')', flush=True)
    pending = None
    for candidate in sorted(target.parent.glob('.' + target.name + '.pending-*')):
        candidate = confined(root, candidate)
        if not candidate.is_dir():
            continue
        try:
            print('Check interrupted export: ' + str(candidate), flush=True)
            verify(candidate)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print('Pending export incomplete: ' + str(exc), flush=True)
            continue
        pending = candidate
        print('Reuse verified pending export: ' + str(candidate), flush=True)
        break
    if pending is None:
        pending = confined(root, target.with_name('.' + target.name + '.pending-' + uuid.uuid4().hex))
        print('Continue export: ' + str(target), flush=True)
        build(pending)
        verify(pending)
    backup = None
    if target.exists():
        relative = target.relative_to(Path(root).resolve())
        backup = confined(root, Path(root)/'.resume_backups'/relative.parent/(relative.name + '-' + uuid.uuid4().hex))
        backup.parent.mkdir(parents=True, exist_ok=True)
        target.rename(backup)
    try:
        pending.rename(target)
    except OSError:
        if backup is not None and not target.exists():
            backup.rename(target)
        raise
    return 'generated'


def verify_engineering(sample, folder, output):
    from PIL import Image
    sheets = engineering_annotations(sample, folder, output, verify_images=True)
    report = read(output/'validation.json')
    expected = set(FILES.values()) | {'member_schedule'}
    if (folder/'endwalls/front.json').exists():
        expected.add('front_endwall')
    for stem in expected:
        for suffix in ('.png', '.svg'):
            if not (output/(stem+suffix)).is_file():
                raise ValueError('Missing sheet: ' + stem + suffix)
        if report['outputs'].get(stem+'.png') != sha(output/(stem+'.png')):
            raise ValueError('Sheet image hash mismatch: ' + stem)
        if stem != 'member_schedule':
            key = next((name for name, value in FILES.items() if value == stem), stem)
            with Image.open(output/(stem+'.png')) as image:
                if list(image.size) != sheets[key]['image_size_px']:
                    raise ValueError('Sheet pixel dimensions differ from annotation metadata: ' + stem)
    required_checks = set(FILES) | {'schedule'}
    if 'front_endwall' in expected:
        required_checks.add('front_endwall')
    for key in required_checks:
        check = report['checks'][key]
        if any(check.get(field) != 0 for field in ('text_collisions','text_geometry_collisions','outside_page')):
            raise ValueError('Sheet layout validation incomplete: ' + key)
        if key != 'schedule' and not (check.get('dimension_values_verified') and check.get('all_level_tips_aligned')):
            raise ValueError('Dimension validation incomplete: ' + key)


def verify_labels(root, samples, output):
    from portal_bim.params.export_training_labels import validate_export, sample_labels
    validate_export(output)
    manifest = read(output/'manifest.json')
    if manifest['source_metadata_sha256'] != sha(root/'metadata.json'):
        raise ValueError('Label package belongs to different source metadata')
    keys = {f'sample_{s["sample_id"]:04d}': s for s in samples}
    if {r['sample_key'] for r in manifest['samples']} != set(keys):
        raise ValueError('Label sample selection differs')
    for record in manifest['samples']:
        key = record['sample_key']
        actual = read(output/record['labels_file'])
        expected, images = sample_labels(keys[key], root/key,
            manifest['thresholds']['min_visible_length_px'], manifest['thresholds']['min_box_side_px'])
        # The exporter adds image hashes after projection labels are prepared.
        # validate_export and the image comparison below verify these separately.
        actual_views = [{k: v for k, v in view.items() if k != 'image_sha256'} for view in actual['views']]
        if actual_views != expected['views'] or actual['geometry_group_id'] != expected['geometry_group_id']:
            raise ValueError('Label package differs from current source: ' + key)
        if sha(output/actual['model_file']) != sha(root/key/'model.ifc'):
            raise ValueError('Label IFC differs from current source: ' + key)
        for view, image in zip(actual['views'], images):
            if sha(output/view['image_file']) != sha(image):
                raise ValueError('Label input image differs from current source')


def verify_parameters(root, samples, output):
    from portal_bim.params.building_parameters import validate_export
    validate_export(output)
    manifest = read(output/'manifest.json')
    keys = {f'sample_{s["sample_id"]:04d}' for s in samples}
    if {r['sample_key'] for r in manifest['samples']} != keys:
        raise ValueError('Parameter sample selection differs')
    for record in manifest['samples']:
        key = record['sample_key']
        for name in ('model.ifc','detail_model.json'):
            if sha(output/'samples'/key/'source'/name) != sha(root/key/name):
                raise ValueError('Parameter source differs: ' + key)
        for image in record['images']:
            variant = image['variant']
            folder = root/key if variant == 'clean' else root/key/('engineering' if variant == 'engineering' else 'annotated')
            if sha(output/image['file']) != sha(folder/(FILES[image['view']]+'.png')):
                raise ValueError('Parameter input image differs from source')
        if record.get('engineering_style') != 'engineering_compact_v1':
            raise ValueError('Parameter package lacks engineering inputs')


def resume_dataset(dataset, *, export_labels=False, export_parameters=False):
    root = Path(dataset).resolve()
    samples = read(root/'metadata.json')
    if not isinstance(samples, list) or not samples:
        raise ValueError('A completed metadata.json is required; model generation is not resumed here')
    seen = set()
    original = {str(root/'metadata.json'): sha(root/'metadata.json')}
    for sample in samples:
        sid = sample['sample_id']
        if type(sid) is not int or sid < 0 or sid in seen:
            raise ValueError('Invalid/duplicate sample ID')
        seen.add(sid)
        folder = confined(root, root/f'sample_{sid:04d}')
        if sample.get('structure_mode') != 'detailed' or sample.get('drawing_mode') != 'solid':
            raise ValueError('Resume requires saved detailed solid samples')
        if read(folder/'detail_model.json') != sample:
            raise ValueError('Sample metadata differs: ' + folder.name)
        for name in ('model.ifc','views.json','detail_model.json','geometry_check.json'):
            original[str(folder/name)] = sha(folder/name)
        if read(folder/'geometry_check.json')['source_ifc_sha256'] != original[str(folder/'model.ifc')]:
            raise ValueError('IFC differs from its saved geometry check: ' + folder.name)
        for path in folder.rglob('*'):
            if path.is_file() and not any(p == 'engineering' or p.startswith('.engineering.pending-') for p in path.relative_to(folder).parts):
                original[str(path)] = sha(path)
    print(f'Resuming exports from {len(samples)} saved models; IFC generation and HLR projection are skipped.', flush=True)
    result = dict(samples={}, packages={})
    for sample in samples:
        folder = root/f'sample_{sample["sample_id"]:04d}'
        result['samples'][folder.name] = ensure_export(root, folder/'engineering',
            lambda output, folder=folder: draw_engineering_all(folder, output),
            lambda output, folder=folder, sample=sample: verify_engineering(sample, folder, output))
    if export_labels:
        from portal_bim.params.export_training_labels import export_dataset
        result['packages']['training_labels'] = ensure_export(root, root/'training_labels',
            lambda output: export_dataset(root, output), lambda output: verify_labels(root, samples, output))
    if export_parameters:
        from portal_bim.params.building_parameters import export_dataset
        result['packages']['building_parameters'] = ensure_export(root, root/'building_parameters',
            lambda output: export_dataset(root, output), lambda output: verify_parameters(root, samples, output))
    if any(sha(path) != digest for path, digest in original.items()):
        raise ValueError('Original model/projection files changed during export')
    result.update(ok=True, source_files_unchanged=True, checked_source_file_count=len(original))
    report = root/'resume_exports_report.json'
    temporary = report.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(report)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--export-labels', action='store_true')
    parser.add_argument('--export-parameters', action='store_true')
    args = parser.parse_args(argv)
    resume_dataset(args.dataset, export_labels=args.export_labels, export_parameters=args.export_parameters)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
