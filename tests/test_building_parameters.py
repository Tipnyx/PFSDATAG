import copy
import json
import random

import pytest

from portal_bim.params.building_parameters import (complete, document, empty_prediction, evidence, export_truth,
                                export_dataset, read, reconstruct, rebuild_sample, roundtrip,
                                save, validate, validate_export, compare_ifc)


def source(*, refined=True, braced=True, doors=True):
    from portal_bim.config import PortalFrameParams
    from portal_bim.core.layout_frame import build_layout_frame
    from portal_bim.core.joint_detail import refine_joints
    from portal_bim.core.bracing import add_bracing
    p = PortalFrameParams(18., 6., 6.72, .08, 5.5, 2, ('H400x200x8x12', 400, 200, 8, 12),
                          ('H350x250x8x12', 350, 250, 8, 12), ('C200x70x20x2.5', 200, 70, 20, 2.5), 4)
    config = dict(frame_positions_m=[0, 5, 11], transverse_axes_m=[-9, -4, 0, 4, 9],
                  wall_girt_levels_m=[1.4, 3., 4.5],
                  doors=[dict(id='entry', wall='front', center_m=0., width_m=3., height_m=4.)] if doors else [])
    sample = build_layout_frame(p, config)
    if refined:
        sample = refine_joints(sample, dict(main_bolts=False, purlin_roof_clearance_m=.016))
    if braced:
        sample = add_bracing(sample, dict(bays=[1], ridge_strut=False, bar_width_m=.05))
    sample.update(sample_id=0, drawing_mode='solid', annotated=False, show_hidden=False)
    return sample


@pytest.mark.parametrize('refined,braced,doors', [(True, True, True), (True, False, False), (False, False, True)])
def test_replay_effective_parameters_without_seed(refined, braced, doors):
    sample = source(refined=refined, braced=braced, doors=doors)
    truth = export_truth(sample)
    state = random.getstate()
    assert roundtrip(sample, truth)['ok']
    assert random.getstate() == state
    assert truth['parameters']['geometry']['frame_positions_m'] == [0., 5., 11.]
    assert 'members' not in json.dumps(truth)
    assert 'ifc_guid' not in json.dumps(truth)
    assert 'n_purlins_per_slope' not in json.dumps(truth)


def test_roundtrip_detects_real_clipping_and_connection_changes():
    sample = source()
    truth = export_truth(sample)
    next(m for m in sample['members'] if m.get('clips'))['clips'][0]['depth'] += .01
    with pytest.raises(ValueError, match='Reconstruction mismatch'):
        roundtrip(sample, truth)
    sample = source()
    sample['connections'].pop()
    with pytest.raises(ValueError, match='Reconstruction mismatch'):
        roundtrip(sample, truth)


def test_unknown_never_silently_becomes_geometry_and_defaults_are_tracked():
    blank = empty_prediction()
    assert not validate(blank)['complete']
    with pytest.raises(ValueError, match='Unresolved'):
        rebuild_sample(blank)
    # A drawing observation stays intact; only unknown atoms are filled.
    blank['parameters']['geometry']['eave_height_m'] = 6.2
    path = '/parameters/geometry/eave_height_m'
    blank['provenance'][path] = dict(source='drawing_observation', references=['front: elevation mark 6.200'])
    truth = export_truth(source())
    resolved = complete(blank, truth)
    assert resolved['parameters']['geometry']['eave_height_m'] == 6.2
    assert resolved['provenance'][path]['source'] == 'drawing_observation'
    assert resolved['provenance']['/parameters/sections/main_column']['source'] == 'template_default'
    assert truth['record_kind'] == 'model_truth' and blank['record_kind'] == 'prediction'
    assert all(v['source'] != 'source_model' for v in resolved['provenance'].values())


@pytest.mark.parametrize('mutate', [
    lambda d: d.update(units='mm'),
    lambda d: d['parameters']['geometry'].update(span_m=True),
    lambda d: d['parameters']['geometry'].update(roof_slope=float('nan')),
    lambda d: d['parameters']['geometry'].update(frame_positions_m=[0, 7, 6]),
    lambda d: d['parameters']['geometry'].update(frame_positions_m=[0, None, 12]),
    lambda d: d['parameters']['sections'].update(main_column='H400x200x300x12'),
    lambda d: d['parameters']['geometry'].update(span_mm=18000),
    lambda d: d['provenance'].pop('/parameters/geometry/span_m'),
])
def test_reject_ambiguous_or_invalid_inputs(mutate):
    truth = export_truth(source())
    mutate(truth)
    with pytest.raises(ValueError):
        rebuild_sample(truth)


def test_prediction_provenance_and_cross_field_constraints():
    truth = export_truth(source())
    pred = copy.deepcopy(truth)
    pred['record_kind'] = 'prediction'
    with pytest.raises(ValueError, match='source-model'):
        validate(pred)
    pred['provenance'] = evidence(pred['parameters'], 'unverified_prediction')
    pred['parameters']['layout']['doors'][0]['center_m'] = 100.
    with pytest.raises(ValueError, match='boundary'):
        rebuild_sample(pred)
    pred = empty_prediction()
    pred['parameters']['geometry']['span_m'] = 18
    pred['provenance']['/parameters/geometry/span_m'] = dict(source='drawing_observation', references=[])
    with pytest.raises(ValueError, match='evidence references'):
        validate(pred)


def test_generation_export_ifc_roundtrip_and_tamper_audit(tmp_path):
    from portal_bim.cli.generate_data import main
    layout = tmp_path/'layout.json'
    save(layout, dict(span_m=12, eave_height_m=5, roof_slope=.1, frame_positions_m=[0, 5],
                      doors=[], wall_girt_levels_m=[1.4, 3.]))
    root = tmp_path/'generated'
    assert main(['1', str(root), '--structure-mode', 'detailed', '--drawing-mode', 'solid',
                 '--layout-config', str(layout), '--export-parameters']) == 0
    exported = root/'building_parameters'
    assert validate_export(exported)['ok']
    truth = read(exported/'samples/sample_0000/model_truth.json')
    rebuilt = tmp_path/'rebuilt'
    reconstruct(truth, rebuilt)
    assert compare_ifc(root/'sample_0000/model.ifc', rebuilt/'model.ifc')['ok']
    original = (exported/'pairs.jsonl').read_bytes()
    (exported/'pairs.jsonl').write_text('{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='pair index'):
        validate_export(exported)
    assert not read(exported/'parameter_audit.json')['ok']
    (exported/'pairs.jsonl').write_bytes(original)
    truth['parameters']['geometry']['eave_height_m'] += .1
    save(exported/'samples/sample_0000/model_truth.json', truth)
    with pytest.raises(ValueError, match='Truth differs'):
        validate_export(exported)
    assert not read(exported/'parameter_audit.json')['ok']


def test_export_flag_requires_supported_mode_before_generation(tmp_path):
    from portal_bim.cli.generate_data import main
    with pytest.raises(SystemExit):
        main(['1', str(tmp_path/'bad'), '--export-parameters'])
    assert not (tmp_path/'bad').exists()
