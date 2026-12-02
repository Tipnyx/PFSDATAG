import json
import pytest
from portal_bim.cli.generate_data import generate_dataset, main
from portal_bim.audit.annotation_audit import validate_annotations


def test_annotation_requires_solid_before_writes(tmp_path):
    out = tmp_path / 'absent'
    with pytest.raises(ValueError, match='annotate requires'):
        generate_dataset(1, out, annotate=True)
    assert not out.exists()
    with pytest.raises(SystemExit):
        main(['1', str(out), '--annotate', '--clean'])
    assert not out.exists()


def test_annotation_outputs_and_corruption(tmp_path):
    sample = generate_dataset(1, tmp_path, seed=42, drawing_mode='solid', annotate=True)[0]
    folder = tmp_path / 'sample_0000'
    assert validate_annotations(folder, sample) == []
    path = folder / 'annotated/annotations.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    front = data['sheets']['front']
    span = next(d for d in front['dimensions'] if d['source'] == 'span')
    assert float(span['displayed_text']) == pytest.approx(sample['params']['span'] * 1000, abs=.001)
    span['displayed_text'] = '999999'
    path.write_text(json.dumps(data), encoding='utf-8')
    assert 'dimension text' in validate_annotations(folder, sample)[0]
