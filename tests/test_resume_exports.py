import pytest
from portal_bim.cli.resume_exports import ensure_export, confined


def verify(output):
    if (output/'complete.txt').read_text()!='complete':
        raise ValueError('incomplete')


def test_verified_export_skips_work(tmp_path):
    target=tmp_path/'engineering'
    target.mkdir();(target/'complete.txt').write_text('complete')
    result=ensure_export(tmp_path,target,lambda output:pytest.fail('Complete output was rebuilt'),verify)
    assert result=='kept'
    assert not list(tmp_path.glob('.*.pending-*'))


def test_interrupted_export_replaced_only_after_success_and_backed_up(tmp_path):
    target=tmp_path/'sample_0000/engineering'
    target.mkdir(parents=True);(target/'partial.png').write_bytes(b'keep original')
    def build(output):
        output.mkdir();(output/'complete.txt').write_text('complete')
        assert (target/'partial.png').read_bytes()==b'keep original'
    assert ensure_export(tmp_path,target,build,verify)=='generated'
    verify(target)
    backups=list((tmp_path/'.resume_backups').rglob('partial.png'))
    assert len(backups)==1 and backups[0].read_bytes()==b'keep original'


def test_failed_replacement_preserves_previous_files(tmp_path):
    target=tmp_path/'engineering'
    target.mkdir();(target/'partial.png').write_bytes(b'original')
    def build(output):
        output.mkdir();(output/'complete.txt').write_text('incomplete')
    with pytest.raises(ValueError,match='incomplete'):
        ensure_export(tmp_path,target,build,verify)
    assert (target/'partial.png').read_bytes()==b'original'
    assert not (tmp_path/'.resume_backups').exists()


def test_resume_paths_cannot_move_dataset_or_escape_it(tmp_path):
    for path in (tmp_path,tmp_path.parent/'outside'):
        with pytest.raises(ValueError,match='regular child'):
            confined(tmp_path,path)


def test_verified_pending_export_is_published_without_rebuilding(tmp_path):
    target=tmp_path/'training_labels'
    pending=tmp_path/'.training_labels.pending-interrupted'
    pending.mkdir();(pending/'complete.txt').write_text('complete')
    assert ensure_export(tmp_path,target,lambda output:pytest.fail('Verified pending package was rebuilt'),verify)=='generated'
    verify(target)
    assert not pending.exists()


def test_invalid_pending_export_is_preserved_and_rebuilt(tmp_path):
    target=tmp_path/'training_labels'
    pending=tmp_path/'.training_labels.pending-interrupted'
    pending.mkdir();(pending/'complete.txt').write_text('incomplete')
    def build(output):
        output.mkdir();(output/'complete.txt').write_text('complete')
    assert ensure_export(tmp_path,target,build,verify)=='generated'
    verify(target)
    assert (pending/'complete.txt').read_text()=='incomplete'


@pytest.mark.parametrize('changed', [None, 'view', 'image'])
def test_resume_labels_separately_checks_export_image_hash(tmp_path,monkeypatch,changed):
    import copy
    from portal_bim.cli import resume_exports as resume
    from portal_bim.params import export_training_labels as labels
    source=tmp_path/'source';output=tmp_path/'labels';key='sample_0000'
    sample=dict(sample_id=0)
    labels.save(source/'metadata.json',[sample])
    (source/key).mkdir()
    (source/key/'model.ifc').write_bytes(b'IFC')
    image=source/key/'front.png';image.write_bytes(b'original image')
    expected=dict(geometry_group_id='group',views=[dict(name='engineering_front',image_file='front.png',components=[dict(member_id='column')])])
    actual=copy.deepcopy(expected);actual['views'][0]['image_sha256']=labels.sha(image)
    actual['model_file']='model.ifc'
    if changed=='view':actual['views'][0]['components'][0]['member_id']='different'
    labels.save(output/'sample.json',actual)
    (output/'model.ifc').write_bytes(b'IFC')
    (output/'front.png').write_bytes(b'changed' if changed=='image' else image.read_bytes())
    labels.save(output/'manifest.json',dict(source_metadata_sha256=labels.sha(source/'metadata.json'),
        samples=[dict(sample_key=key,labels_file='sample.json')],thresholds=dict(min_visible_length_px=2,min_box_side_px=1)))
    monkeypatch.setattr(labels,'validate_export',lambda output:None)
    monkeypatch.setattr(labels,'sample_labels',lambda *args,**kwargs:(expected,[image]))
    if changed:
        with pytest.raises(ValueError,match='differs from current source'):
            resume.verify_labels(source,[sample],output)
    else:
        resume.verify_labels(source,[sample],output)


def test_resume_rejects_valid_hash_with_wrong_pixel_dimensions(tmp_path,monkeypatch):
    import json
    from PIL import Image
    from portal_bim.cli import resume_exports as resume
    output=tmp_path/'engineering';output.mkdir()
    sheets={key:dict(image_size_px=[10,21]) for key in resume.FILES}
    monkeypatch.setattr(resume,'engineering_annotations',lambda *args,**kwargs:sheets)
    report=dict(outputs={},checks={})
    for stem in [*resume.FILES.values(),'member_schedule']:
        Image.new('RGB',(10,20),'white').save(output/(stem+'.png'))
        (output/(stem+'.svg')).write_text('<svg/>')
        report['outputs'][stem+'.png']=resume.sha(output/(stem+'.png'))
    (output/'validation.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='pixel dimensions'):
        resume.verify_engineering({},tmp_path,output)
