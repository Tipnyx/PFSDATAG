"""Export IFC-linked component annotations from existing HLR projections."""
import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

# Append new categories; never renumber existing IDs according to a batch.
ROLE_NAMES = [
    ('main_column','主柱'),('rafter','屋面梁'),('roof_purlin','屋面檩条'),
    ('wall_girt','墙梁'),('gable_post','山墙柱'),('gable_girt','山墙横梁'),
    ('door_jamb','门框柱'),('door_header','门楣梁'),('base_plate','柱脚底板'),
    ('purlin_cleat','檩托板'),('wall_cleat','墙梁连接板'),('gable_top_tie','山墙柱顶连接件'),
    ('eaves_end_plate','梁柱端板'),('apex_end_plate','屋脊端板'),('column_stiffener','柱加劲板'),
    ('bolt','螺栓'),('wall_brace','柱间支撑'),('roof_brace','屋面支撑'),
    ('eave_strut','檐口系杆'),('ridge_strut','屋脊系杆'),('fly_brace','隅撑'),
    ('brace_gusset','支撑节点板'),('eave_purlin','檐口檩条'),('ridge_purlin','屋脊檩条')]
CATEGORIES=[dict(id=i+1,name=role,name_zh=zh,supercategory='building_component') for i,(role,zh) in enumerate(ROLE_NAMES)]
CATEGORY_ID={c['name']:c['id'] for c in CATEGORIES}
FILES=dict(plan='plan',front='front_elevation',side='side_elevation')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def geometry_group(sample):
    parts=sorted(({k:v for k,v in m.items() if k!='ifc_guid'} for m in sample['members']),key=lambda m:m['id'])
    links=sorted(sample.get('connections',[]),key=lambda c:(c['a'],c['b'],c['kind']))
    return canonical_sha(dict(members=parts,connections=links))


def path_length(paths):
    return float(sum(np.linalg.norm(np.diff(np.asarray(p),axis=0),axis=1).sum() for p in paths))


def bbox(paths,size,padding=0.):
    if not paths:return None
    pts=np.concatenate(paths);lo=pts.min(0)-padding;hi=pts.max(0)+padding
    lo=np.maximum(lo,[0,0]);hi=np.minimum(hi,size)
    return [round(float(v),6) for v in [*lo,*(hi-lo)]]


def make_view(sample,source_view,name,image_file,matrix=None,size=None,stroke_width=1.,min_length=2.,min_side=1.,stroke_widths=None):
    by_id={m['id']:m for m in sample['members']}
    if len(by_id)!=len(sample['members']):raise ValueError('Duplicate model member IDs')
    projected=source_view['members']
    if len(projected)!=len(by_id) or {m['member_id']:m['ifc_guid'] for m in projected}!={i:m['ifc_guid'] for i,m in by_id.items()}:
        raise ValueError('Projection/model identity mismatch')
    M=np.array(source_view['view_to_pixel'] if matrix is None else matrix,float)
    size=source_view['image_size_px'] if size is None else size
    if M.shape!=(3,3) or not np.isfinite(M).all() or not np.allclose(M[2],[0,0,1]):raise ValueError('Invalid pixel transform')
    if len(size)!=2 or any(type(v) is not int or v<=0 for v in size):raise ValueError('Invalid image size')
    if not all(math.isfinite(v) and v>=0 for v in (min_length,min_side,stroke_width)):raise ValueError('Invalid label thresholds')
    if stroke_widths is not None and (set(stroke_widths)!=set(by_id) or any(not math.isfinite(v) or v<0 for v in stroke_widths.values())):
        raise ValueError('Invalid per-member stroke widths')
    labels=[]
    for m in projected:
        model=by_id[m['member_id']];role=model['role']
        if role not in CATEGORY_ID:raise ValueError('Register a stable category ID for role: '+role)
        paths=dict(visible=[],hidden=[])
        for edge in m['edges']:
            raw=np.asarray(edge['points_m'],float);visibility=edge['visibility']
            if visibility not in paths or raw.ndim!=2 or raw.shape[1]!=2 or len(raw)<2 or not np.isfinite(raw).all():raise ValueError('Invalid HLR edge')
            points=(np.column_stack((raw,np.ones(len(raw))))@M.T)[:,:2]
            if (points<-.001).any() or (points>np.array(size)+.001).any():raise ValueError('Projected edge outside image')
            paths[visibility].append(np.round(points,6).tolist())
        length=path_length(paths['visible']);hidden_length=path_length(paths['hidden'])
        state='visible' if paths['visible'] else 'hidden_only' if paths['hidden'] else 'no_projected_edges'
        member_stroke=stroke_width if stroke_widths is None else stroke_widths[m['member_id']]
        bounds=bbox(paths['visible'],size,member_stroke/2)
        reason='no_visible_edges' if bounds is None else 'below_min_visible_length' if length<min_length else 'below_min_box_side' if min(bounds[2:])<min_side else None
        labels.append(dict(member_id=m['member_id'],ifc_guid=m['ifc_guid'],category_id=CATEGORY_ID[role],role=role,
                           section=model['section'],visibility=state,visible_paths_px=paths['visible'],hidden_paths_px=paths['hidden'],
                           bbox_visible_xywh=bounds,bbox_projected_edges_xywh=bbox(paths['visible']+paths['hidden'],size),
                           visible_edge_length_px=round(length,6),hidden_edge_length_px=round(hidden_length,6),
                           detection_eligible=reason is None,ignore_reason=reason))
    plane=np.zeros((3,4));plane[:2,:3]=source_view['world_to_view'];plane[2,3]=1
    result=dict(name=name,source_view=source_view['view'],image_file=image_file,image_size_px=size,
                view_to_pixel=M.tolist(),ifc_world_to_pixel=(M@plane).tolist(),hidden_edges_drawn=source_view['hidden_edges_drawn'],
                stroke_width_px=stroke_width,visibility_basis='OpenCASCADE HLR edges, not pixel ownership or visible surface area',
                thresholds=dict(min_visible_length_px=min_length,min_box_side_px=min_side),components=labels)
    if stroke_widths is not None:result['stroke_width_by_member_px']=stroke_widths
    return result


def engineering_annotations(sample,folder,engineering_dir,*,verify_images=False):
    """Bind a new drawing layout to the exact source geometry and PNG files."""
    folder,engineering_dir=Path(folder),Path(engineering_dir)
    payload=read(engineering_dir/'annotations.json');check=read(engineering_dir/'validation.json')
    if payload['sample_id']!=sample['sample_id'] or payload.get('style')!='engineering_compact_v1':
        raise ValueError('Engineering sheet identity/style mismatch')
    if sha(engineering_dir/'annotations.json')!=check['annotations_sha256']:
        raise ValueError('Engineering annotation metadata changed')
    for rel in ('views.json','detail_model.json'):
        if sha(folder/rel)!=check['source_sha256'][rel]:raise ValueError('Engineering view source changed: '+rel)
    ids={m['id'] for m in sample['members']}
    for name,stem in FILES.items():
        sheet=payload['sheets'][name]
        if sheet['view']!=name or set(sheet['included_member_ids'])!=ids:raise ValueError('Engineering sheet selection mismatch')
        if verify_images and sha(engineering_dir/(stem+'.png'))!=check['outputs'][stem+'.png']:
            raise ValueError('Engineering image changed: '+name)
    return payload['sheets']


def sample_labels(sample,folder,min_length=2.,min_side=1.,*,engineering_dir=None):
    folder=Path(folder);sid=f'sample_{sample["sample_id"]:04d}';source=read(folder/'views.json')['views']
    views=[];inputs=[]
    for name,stem in FILES.items():
        src=folder/(stem+'.png');key='clean_'+name
        views.append(make_view(sample,source[name],key,f'images/{sid}/{key}.png',min_length=min_length,min_side=min_side))
        inputs.append(src)
    if sample.get('annotated'):
        sheets=read(folder/'annotated/annotations.json')['sheets']
        for name,stem in FILES.items():
            sheet=sheets[name];key='annotated_'+name
            if set(sheet['included_member_ids'])!={m['id'] for m in sample['members']}:raise ValueError('Annotated sheet selection mismatch')
            views.append(make_view(sample,source[name],key,f'images/{sid}/{key}.png',matrix=sheet['view_to_pixel'],
                                   size=sheet['image_size_px'],stroke_width=1.5,min_length=min_length,min_side=min_side))
            inputs.append(folder/'annotated'/(stem+'.png'))
    engineering=Path(engineering_dir) if engineering_dir is not None else folder/'engineering'
    if (engineering/'annotations.json').exists():
        sheets=engineering_annotations(sample,folder,engineering,verify_images=engineering_dir is not None)
        for name,stem in FILES.items():
            sheet=sheets[name];key='engineering_'+name
            views.append(make_view(sample,source[name],key,f'images/{sid}/{key}.png',matrix=sheet['view_to_pixel'],
                                   size=sheet['image_size_px'],stroke_widths=sheet['visible_stroke_width_by_member_px'],
                                   min_length=min_length,min_side=min_side))
            inputs.append(engineering/(stem+'.png'))
    return dict(schema_version='1.0',sample_key=sid,source_sample_id=sample['sample_id'],geometry_group_id=geometry_group(sample),
                model_file=f'models/{sid}/model.ifc',model_metadata_file=f'models/{sid}/detail_model.json',views=views),inputs


def make_coco(samples):
    images=[];annotations=[]
    for s in samples:
        for view in s['views']:
            image_id=len(images)+1;w,h=view['image_size_px']
            images.append(dict(id=image_id,file_name=view['image_file'],width=w,height=h,sample_key=s['sample_key'],
                               view=view['name'],geometry_group_id=s['geometry_group_id'],labels_file=f'samples/{s["sample_key"]}.json'))
            for label in view['components']:
                if not label['detection_eligible']:continue
                box=label['bbox_visible_xywh']
                annotations.append(dict(id=len(annotations)+1,image_id=image_id,category_id=label['category_id'],
                                        bbox=box,area=round(box[2]*box[3],6),iscrowd=0,member_id=label['member_id'],ifc_guid=label['ifc_guid'],
                                        component_key=s['sample_key']+'/'+label['member_id']))
    return dict(info=dict(description='Visible-edge bounding boxes only; no segmentation masks. Group split by geometry_group_id.'),
                images=images,annotations=annotations,categories=CATEGORIES)


def export_dataset(dataset,output,min_length=2.,min_side=1.,*,engineering_root=None,sample_ids=None):
    from portal_bim.audit.audit_dataset import audit_dataset
    from portal_bim.params.label_preview import write_preview,write_index
    dataset=Path(dataset).resolve();output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Output must be a new empty directory')
    if output==dataset:raise ValueError('Output must differ from the source dataset')
    for v in (min_length,min_side):
        if not math.isfinite(v) or v<0:raise ValueError('Thresholds must be finite and nonnegative')
    report=audit_dataset(dataset)
    if not report.ok:raise ValueError('Source dataset audit failed: '+str(report.errors[:3]))
    metadata=read(dataset/'metadata.json')
    if sample_ids is not None:
        requested=set(sample_ids)
        if not requested or requested-{s['sample_id'] for s in metadata}:raise ValueError('Unknown/empty sample selection')
        metadata=[s for s in metadata if s['sample_id'] in requested]
    if any(s.get('structure_mode')!='detailed' for s in metadata):raise ValueError('Training labels currently require detailed solid datasets')
    # Resolve labels before any publication; never infer boxes from centre lines.
    prepared=[]
    for sample in metadata:
        folder=dataset/f'sample_{sample["sample_id"]:04d}'
        engineering=Path(engineering_root)/folder.name if engineering_root is not None else folder/'engineering'
        if engineering_root is not None and not (engineering/'annotations.json').exists():raise ValueError('Missing engineering preview for '+folder.name)
        labels,inputs=sample_labels(sample,folder,min_length,min_side,engineering_dir=engineering)
        sources={rel:folder/rel for rel in ('model.ifc','detail_model.json','views.json')}
        if sample.get('annotated'):sources['annotated/annotations.json']=folder/'annotated/annotations.json'
        if (engineering/'annotations.json').exists():
            sources.update({f'engineering/{rel}':engineering/rel for rel in ('annotations.json','validation.json')})
        labels['source_hashes']={rel:sha(path) for rel,path in sources.items()}
        for view,path in zip(labels['views'],inputs):
            with Image.open(path) as image:
                if list(image.size)!=view['image_size_px']:raise ValueError('Image dimensions differ from labels')
            view['image_sha256']=sha(path)
        prepared.append((sample,folder,labels,inputs,sources))
    output.mkdir(parents=True,exist_ok=True);samples=[]
    for sample,folder,labels,inputs,sources in prepared:
        for view,src in zip(labels['views'],inputs):
            target=output/view['image_file'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
        target=output/labels['model_file'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(folder/'model.ifc',target)
        shutil.copy2(folder/'detail_model.json',output/labels['model_metadata_file'])
        # Keep projection provenance, so an offline audit can reconstruct labels.
        for rel in labels['source_hashes']:
            if rel in ('model.ifc','detail_model.json'):continue
            dest=target.parent/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(sources[rel],dest)
        save(output/'samples'/f'{labels["sample_key"]}.json',labels)
        write_preview(output,labels);samples.append(labels)
        print('Exported labels:',labels['sample_key'],flush=True)
    coco=make_coco(samples);save(output/'coco_instances.json',coco);save(output/'categories.json',CATEGORIES)
    manifest=dict(schema_version='1.0',source_dataset=str(dataset),source_metadata_sha256=sha(dataset/'metadata.json'),
                  samples=[dict(sample_key=s['sample_key'],labels_file=f'samples/{s["sample_key"]}.json',geometry_group_id=s['geometry_group_id']) for s in samples],
                  image_count=len(coco['images']),detection_count=len(coco['annotations']),category_count=len(CATEGORIES),
                  thresholds=dict(min_visible_length_px=min_length,min_box_side_px=min_side))
    save(output/'manifest.json',manifest);save(output/'source_audit.json',report.to_dict());write_index(output,samples)
    guide=Path(__file__).resolve().parents[3]/'docs'/'TRAINING_LABELS.md'
    if guide.exists():shutil.copy2(guide,output/'TRAINING_LABELS.md')
    validate_export(output)
    return manifest


def validate_export(output):
    """Reconstruct transforms, status and boxes from preserved HLR provenance."""
    output=Path(output);manifest=read(output/'manifest.json');samples=[];counts=Counter()
    save(output/'label_audit.json',dict(ok=False,status='validation_in_progress'))
    if read(output/'categories.json')!=CATEGORIES:raise ValueError('Category registry changed')
    for record in manifest['samples']:
        actual=read(output/record['labels_file']);folder=(output/actual['model_file']).parent
        for rel,digest in actual['source_hashes'].items():
            if sha(folder/rel)!=digest:raise ValueError('Source geometry/projection changed: '+rel)
        sample=read(output/actual['model_metadata_file'])
        expected,_=sample_labels(sample,folder,manifest['thresholds']['min_visible_length_px'],manifest['thresholds']['min_box_side_px'])
        if record['geometry_group_id']!=expected['geometry_group_id'] or actual['geometry_group_id']!=expected['geometry_group_id']:raise ValueError('Geometry group mismatch')
        if len(actual['views'])!=len(expected['views']):raise ValueError('Missing views')
        for a,b in zip(actual['views'],expected['views']):
            check={k:v for k,v in a.items() if k!='image_sha256'}
            if check!=b:raise ValueError('Labels differ from projection provenance: '+a['name'])
            if sha(output/a['image_file'])!=a['image_sha256']:raise ValueError('Image changed after labeling')
            with Image.open(output/a['image_file']) as im:
                if list(im.size)!=a['image_size_px']:raise ValueError('Image/label dimensions differ')
                im.verify()
            for c in a['components']:counts[c['visibility']]+=1
        samples.append(actual)
    coco=make_coco(samples)
    if read(output/'coco_instances.json')!=coco:raise ValueError('COCO differs from component labels')
    if manifest['image_count']!=len(coco['images']) or manifest['detection_count']!=len(coco['annotations']) or manifest['category_count']!=len(CATEGORIES):raise ValueError('Manifest count mismatch')
    report=dict(ok=True,manifest_sha256=sha(output/'manifest.json'),coco_sha256=sha(output/'coco_instances.json'),
                labels_sha256={r['labels_file']:sha(output/r['labels_file']) for r in manifest['samples']},
                sample_count=len(samples),image_count=len(coco['images']),detection_count=len(coco['annotations']),
                component_view_count=sum(counts.values()),visibility_counts=dict(counts))
    save(output/'label_audit.json',report);return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path);parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--min-visible-length-px',type=float,default=2.)
    parser.add_argument('--min-box-side-px',type=float,default=1.)
    parser.add_argument('--engineering-root',type=Path,help='external preview root containing sample_XXXX/annotations.json and new PNGs')
    parser.add_argument('--sample-ids',type=int,nargs='+',help='export selected source sample IDs')
    args=parser.parse_args(argv)
    if args.audit_only:result=validate_export(args.dataset)
    else:
        if args.output is None:parser.error('output directory is required')
        result=export_dataset(args.dataset,args.output,args.min_visible_length_px,args.min_box_side_px,
                              engineering_root=args.engineering_root,sample_ids=args.sample_ids)
    print(json.dumps(result,ensure_ascii=False,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
