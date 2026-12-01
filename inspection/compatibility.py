"""Compatibility extension: audit and prepare data before fitting a checker.

Run from the project root: python -m inspection.compatibility audit
Then run: python -m inspection.compatibility prepare
Audit reads NEU/Severstal train and val images. Prepare also verifies selected
MVTec development images and GC10/Kolektor validation probes. Official test
images and masks are never opened. Fitting reads only the prepared fit group and produces an uncalibrated model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import uuid

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def pixel_hash(image):
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode('utf-8'))
    digest.update(str(image.dtype).encode('utf-8'))
    digest.update(image.tobytes())
    return digest.hexdigest()


def inspect_manifest(path, domain, hash_field):
    raw = path.read_bytes()
    data = json.loads(raw.decode('utf-8-sig'))
    splits = data['splits']
    issues, within_duplicates = [], {}
    memberships = defaultdict(set)
    identities = defaultdict(set)
    for split in ('train', 'val', 'test'):
        records = splits.get(split)
        if not isinstance(records, list) or not records:
            raise ValueError(f'{domain}: missing or empty {split} records')
        ids, hashes = [], []
        for r in records:
            image_id, digest = r['image_id'], r[hash_field]
            if not isinstance(image_id, str) or Path(image_id).name != image_id or '/' in image_id or '\\' in image_id:
                raise ValueError(f'{domain}: invalid image ID')
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError(f'{domain}: invalid pixel hash for {image_id}')
            ids.append(image_id); hashes.append(digest)
            memberships[digest].add(split)
            identities[image_id].add(split)
        if len(set(ids)) != len(ids):
            issues.append(f'{domain}/{split}: repeated image IDs')
        within_duplicates[split] = len(hashes) - len(set(hashes))
    if any(len(v) > 1 for v in identities.values()):
        issues.append(f'{domain}: image IDs overlap across splits')
    if any(len(v) > 1 for v in memberships.values()):
        issues.append(f'{domain}: pixel hashes overlap across splits')
    return data, {
        'manifest_path': str(path), 'manifest_sha256': hashlib.sha256(raw).hexdigest(),
        'counts': {k: len(splits[k]) for k in ('train','val','test')},
        'within_split_extra_pixel_duplicates': within_duplicates,
        'issues': issues,
    }


def image_index(root, by_stem):
    if not root.is_dir():
        raise FileNotFoundError(f'Image folder missing: {root}')
    index = {}
    # Match the existing flat dataset folders. No recursive fallback into test data.
    for path in root.iterdir():
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = path.stem if by_stem else path.name
            if key in index:
                raise ValueError(f'Ambiguous image ID in folder: {key}')
            index[key] = path
    return index


def inventory_other_manifests(project):
    """Metadata only; these are candidates, not automatically assigned OOD data."""
    result = []
    for path in sorted((project/'data'/'splits').rglob('manifest.json')):
        relative = str(path.relative_to(project))
        if path.parent.name in {'neu_det','severstal'}:
            continue
        try:
            raw = path.read_bytes(); value = json.loads(raw.decode('utf-8-sig'))
            splits = value.get('splits', {})
            result.append({'path': relative, 'sha256': hashlib.sha256(raw).hexdigest(),
                           'top_level_keys': sorted(value),
                           'list_split_counts': {k: len(v) for k,v in splits.items() if isinstance(v,list)},
                           'assigned_for_compatibility': False})
        except Exception as exc:
            result.append({'path': relative, 'inventory_error': str(exc)})
    return result


def audit(project_root, neu_images=None, severstal_images=None):
    import cv2
    project = Path(project_root).resolve()
    specs = [
        ('neu_det','pixel_sha256', Path(neu_images) if neu_images else project/'data/raw/neu_det/IMAGES', True),
        ('severstal','image_sha256', Path(severstal_images) if severstal_images else project/'data/raw/severstal/train_images', False),
    ]
    report = {
        'version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Data audit only; no automatic compatibility predictions yet',
        'test_images_loaded': False, 'test_metadata_checked': True,
        'checkpoints_loaded_or_modified': False, 'source_files_modified': False,
        'domains': {}, 'issues': [], 'verified_records': [],
    }
    manifests, files = {}, {}
    for domain, field, root, by_stem in specs:
        path = project/'data/splits'/domain/'manifest.json'
        try:
            manifest, info = inspect_manifest(path, domain, field)
            manifests[domain] = (manifest,field,info['manifest_sha256'])
            report['domains'][domain] = info
            report['issues'].extend(info['issues'])
            files[domain] = image_index(root, by_stem)
        except Exception as exc:
            report['issues'].append(f'{domain}: {exc}')
    # Reject cross-domain identical pixels using stored hashes, including test metadata.
    domains_by_hash = defaultdict(set)
    for domain,(manifest,field,_) in manifests.items():
        for split in ('train','val','test'):
            for record in manifest['splits'][split]:
                domains_by_hash[record[field]].add(domain)
    conflicts = sum(len(v)>1 for v in domains_by_hash.values())
    if conflicts:
        report['issues'].append(f'{conflicts} pixel hashes have conflicting domain labels')
    # Fail closed before reading images if manifest structure or split separation is wrong.
    if not report['issues']:
        for domain,field,root,by_stem in specs:
            manifest = manifests[domain][0]
            info = report['domains'][domain]
            info['verified_images'] = {}; info['dimensions_width_height'] = {}
            info['equal_rgb_channel_fraction'] = {}
            for split in ('train','val'):
                records = manifest['splits'][split]
                dimensions, verified, gray = Counter(), 0, 0
                for i,r in enumerate(records,1):
                    try:
                        path = files[domain].get(r['image_id'])
                        if path is None:
                            raise FileNotFoundError(f"Image missing: {r['image_id']}")
                        image = cv2.imread(str(path),cv2.IMREAD_COLOR)
                        if image is None:
                            raise ValueError('Image could not be decoded')
                        digest = pixel_hash(image)
                        if digest != r[field]:
                            raise ValueError('Decoded pixel hash differs from saved manifest')
                        height,width = image.shape[:2]
                        dimensions[f'{width}x{height}'] += 1
                        gray += int((image[:,:,0] == image[:,:,1]).all() and (image[:,:,1] == image[:,:,2]).all())
                        verified += 1
                        report['verified_records'].append({
                            'domain':domain,'split':split,'image_id':r['image_id'],
                            'image_path':str(path.resolve()),'pixel_sha256':digest,
                            'width':width,'height':height,
                        })
                    except Exception as exc:
                        report['issues'].append(f"{domain}/{split}/{r['image_id']}: {exc}")
                    if i%500==0 or i==len(records):
                        print(f'{domain}/{split}: {i}/{len(records)} checked',flush=True)
                info['verified_images'][split] = verified
                info['dimensions_width_height'][split] = dict(dimensions)
                info['equal_rgb_channel_fraction'][split] = gray/verified if verified else None
    for domain,(_,_,digest) in manifests.items():
        path = project/'data/splits'/domain/'manifest.json'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            report['issues'].append(f'{domain}: manifest changed during audit')
    report['other_manifest_inventory'] = inventory_other_manifests(project)
    report['data_integrity_status'] = 'PASS' if not report['issues'] else 'FAIL'
    report['compatibility_model_status'] = 'NOT_FITTED'
    report['validation_gaps'] = [
        'Unsupported-input sources and independent evaluation groups are not yet assigned.',
        'Representative camera captures need separate validation before camera compatibility claims.',
        'Native dimensions and grayscale/color differences may reveal dataset origin rather than surface suitability.',
        'Exact hash checks do not detect near-duplicates or adjacent frames from the same capture.',
        'Any future crops/augmentations must inherit the original image split and duplicate group.',
        'Existing defect test sets have already been evaluated; do not tune a compatibility checker on them.',
    ]
    folder = project/'outputs/compatibility_audit'/(
        datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    output = folder/'audit.json'
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('\nCompatibility data integrity:',report['data_integrity_status'])
    for domain,info in report['domains'].items():
        print(domain, '| split counts:',info['counts'])
        print('  Dimensions:',info.get('dimensions_width_height',{}))
        print('  Extra exact duplicates:',info['within_split_extra_pixel_duplicates'])
    print('Other manifests inventoried:',len(report['other_manifest_inventory']))
    for issue in report['issues'][:15]: print('ISSUE:',issue)
    if len(report['issues'])>15: print('Further issues are listed in audit.json')
    print('Compatibility checker: NOT FITTED; unsupported/camera validation data still required.')
    print('Report:',output)
    print('No test image bytes, masks or checkpoints loaded. Source files unchanged.')
    return report,output


# Categories fixed before fitting or score inspection. Their training images are
# excluded; only their original validation images form an unseen-category probe.
HELD_OUT_MVTEC = ('grid', 'leather', 'toothbrush', 'transistor')
PREPARATION_SEED = 42


def safe_image_path(root, relative):
    relative = str(relative).replace('\\', '/')
    parts = relative.split('/')
    if not relative or ':' in relative or any(p in ('', '.', '..') for p in parts):
        raise ValueError(f'Unsafe relative image path: {relative!r}')
    root = Path(root).resolve()
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Image path escapes dataset root')
    if path.suffix.lower() not in EXTENSIONS or path.stem.endswith('_GT'):
        raise ValueError('Expected an image, not a mask')
    return path


def assign_validation_roles(rows, seed=PREPARATION_SEED):
    """Split exact-pixel groups, stratified by domain/category; ignore row order."""
    strata = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row['role'] == 'validation_pending':
            strata[row['stratum']][row['pixel_sha256']].append(row)
    for stratum, groups in sorted(strata.items()):
        ordered = sorted(groups, key=lambda digest: hashlib.sha256(
            f'{seed}:{stratum}:{digest}'.encode()).hexdigest())
        if len(ordered) < 2:
            raise ValueError(f'Need at least two unique validation images for {stratum}')
        boundary = len(ordered)//2
        for index,digest in enumerate(ordered):
            role = 'calibration' if index < boundary else 'evaluation'
            for row in groups[digest]:
                row['role'] = role


def verify_role_separation(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['pixel_sha256']].append(row)
    for digest,group in groups.items():
        if len({r['role'] for r in group}) != 1:
            raise ValueError(f'Exact pixels cross compatibility roles: {digest}')
        if len({r['source_dataset'] for r in group}) != 1:
            raise ValueError(f'Exact pixels have conflicting dataset identities: {digest}')
    return sum(len(v)-1 for v in groups.values())


def prepare(project_root, neu_images=None, severstal_images=None,
            mvtec_root=None, gc10_root=None, kolektor_root=None):
    """Verify images and write a new compatibility manifest; do not fit a model."""
    import cv2
    import numpy as np
    project = Path(project_root).resolve()
    domains = ('neu_det','severstal','mvtec_ad','gc10_det','kolektor_sdd2')
    manifests, provenance = {}, {}
    test_hashes = set()
    for domain in domains:
        path = project/'data/splits'/domain/'manifest.json'
        raw = path.read_bytes(); manifest = json.loads(raw.decode('utf-8-sig'))
        field = 'pixel_sha256' if domain=='neu_det' else 'image_sha256'
        # Validate all membership metadata without opening official test images.
        ids_seen, hashes_seen = {}, {}
        for split in ('train','val','test'):
            records = manifest['splits'][split]
            if not isinstance(records,list) or not records:
                raise ValueError(f'{domain}: missing {split}')
            local_ids = set()
            for r in records:
                iid = r['image_id']; digest = r[field]
                if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
                    raise ValueError(f'{domain}: invalid source hash')
                if iid in local_ids or (iid in ids_seen and ids_seen[iid]!=split):
                    raise ValueError(f'{domain}: duplicate/cross-split image ID {iid}')
                if digest in hashes_seen and hashes_seen[digest]!=split:
                    raise ValueError(f'{domain}: source pixels/bytes cross original splits')
                local_ids.add(iid); ids_seen[iid]=split; hashes_seen[digest]=split
                if split=='test':
                    test_hashes.add(digest)
                    if r.get('rgb_sha256'): test_hashes.add(r['rgb_sha256'])
        manifests[domain] = manifest
        provenance[domain] = {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}
    categories = {r['category'] for r in manifests['mvtec_ad']['splits']['train']}
    if not set(HELD_OUT_MVTEC).issubset(categories):
        raise ValueError('Expected held-out MVTec categories are missing')
    roots = {
        'neu_det':Path(neu_images) if neu_images else project/'data/raw/neu_det/IMAGES',
        'severstal':Path(severstal_images) if severstal_images else project/'data/raw/severstal/train_images',
        'mvtec_ad':Path(mvtec_root) if mvtec_root else project/'data/raw/mvtec_ad',
        'gc10_det':Path(gc10_root) if gc10_root else project/'data/raw/gc10_det',
        'kolektor_sdd2':Path(kolektor_root) if kolektor_root else project/manifests['kolektor_sdd2'].get('path_base','data/raw/kolektor_sdd2'),
    }
    neu_index = image_index(roots['neu_det'],True)
    rows, exclusions = [], Counter()
    for domain in domains:
        manifest = manifests[domain]
        selected = []
        for split in ('train','val'):
            for source in manifest['splits'][split]:
                category = source.get('category')
                if domain in ('gc10_det','kolektor_sdd2'):
                    if split=='train':
                        exclusions[f'{domain}/train']+=1; continue
                    role,label='cross_dataset_probe',None
                elif domain=='mvtec_ad':
                    if source.get('is_anomaly') is not False or source.get('official_split')!='train':
                        raise ValueError('MVTec development data must be normal official-training images')
                    if category in HELD_OUT_MVTEC:
                        if split=='train':
                            exclusions['mvtec_held_out_category/train']+=1; continue
                        role,label='unseen_category_probe','other_domain'
                    else:
                        role='fit' if split=='train' else 'validation_pending'
                        label='other_domain'
                else:
                    role='fit' if split=='train' else 'validation_pending'
                    label=domain
                selected.append((split,source,role,label))
        for i,(split,source,role,label) in enumerate(selected,1):
            iid=source['image_id']
            if domain=='neu_det':
                path=neu_index.get(iid)
                if path is None: raise FileNotFoundError(f'NEU image missing: {iid}')
            else:
                path=safe_image_path(roots[domain],iid if domain=='severstal' else source['image'])
            if not path.is_file():
                raise FileNotFoundError(f'Image not found: {path}. Use the corresponding --*-root option if needed.')
            # Decode exactly the bytes being fingerprinted to avoid an inconsistent read.
            encoded=path.read_bytes()
            raw_image=cv2.imdecode(np.frombuffer(encoded,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
            if raw_image is None or raw_image.dtype!=np.uint8:
                raise ValueError(f'Image is not decodable uint8: {path}')
            if raw_image.ndim==2:
                bgr=cv2.cvtColor(raw_image,cv2.COLOR_GRAY2BGR)
            elif raw_image.ndim==3 and raw_image.shape[2]==3:
                bgr=raw_image
            else:
                raise ValueError(f'Unsupported channel layout: {path}')
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            fingerprints={'encoded_bytes':hashlib.sha256(encoded).hexdigest(),
                          'decoded_raw':pixel_hash(raw_image),'decoded_bgr':pixel_hash(bgr),
                          'decoded_rgb':pixel_hash(rgb)}
            field='pixel_sha256' if domain=='neu_det' else 'image_sha256'
            expected=source[field]
            if domain in ('neu_det','severstal'):
                hash_policy='decoded_bgr'
            elif domain=='mvtec_ad':
                hash_policy='decoded_raw'
            else:
                # Legacy manifests may hash encoded bytes or decoded pixels.
                # Record the matching convention explicitly; never skip validation.
                matches=[k for k,v in fingerprints.items() if v==expected]
                if not matches: raise ValueError(f'Source image hash mismatch: {domain}/{iid}')
                hash_policy=matches[0]
            if fingerprints[hash_policy]!=expected:
                raise ValueError(f'Source image hash mismatch: {domain}/{iid}')
            if source.get('rgb_sha256') and source['rgb_sha256']!=fingerprints['decoded_rgb']:
                raise ValueError(f'RGB hash mismatch: {domain}/{iid}')
            if set(fingerprints.values()) & test_hashes:
                raise ValueError(f'Development image matches stored test hash: {domain}/{iid}')
            height,width=bgr.shape[:2]
            if source.get('width',width)!=width or source.get('height',height)!=height:
                raise ValueError(f'Dimension mismatch: {domain}/{iid}')
            rows.append({'source_dataset':domain,'source_split':split,'image_id':iid,
                         'image_path':str(path.resolve()),'category':source.get('category'),
                         'label':label,'role':role,'stratum':domain+'/'+str(source.get('category') or 'all'),
                         'pixel_sha256':fingerprints['decoded_bgr'],
                         'file_sha256':fingerprints['encoded_bytes'],
                         'source_hash':expected,'source_hash_policy':hash_policy,
                         'width':width,'height':height})
            if i%500==0 or i==len(selected):print(f'{domain}: {i}/{len(selected)} verified',flush=True)
    assign_validation_roles(rows)
    duplicates=verify_role_separation(rows)
    # Store one representative of identical pixels per role, with the alias IDs.
    unique={}
    for row in sorted(rows,key=lambda r:(r['source_dataset'],r['source_split'],r['image_id'])):
        digest=row['pixel_sha256']
        if digest in unique:
            unique[digest]['duplicate_image_ids'].append(row['image_id'])
        else:
            row['duplicate_image_ids']=[];unique[digest]=row
    rows=list(unique.values())
    for domain,entry in provenance.items():
        if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError(f'{domain} source manifest changed during preparation')
    counts=Counter((r['role'],r['source_dataset']) for r in rows)
    payload={'version':2,'status':'PREPARED_NOT_FITTED',
             'created_at_utc':datetime.now(timezone.utc).isoformat(),
             'seed':PREPARATION_SEED,'supported_domains':['neu_det','severstal'],
             'fit_labels':['neu_det','severstal','other_domain'],
             'held_out_mvtec_categories':list(HELD_OUT_MVTEC),
             'source_manifests':provenance,'excluded_counts':dict(exclusions),
             'exact_duplicate_rows_collapsed':duplicates,
             'counts':[{'role':role,'dataset':domain,'images':count} for (role,domain),count in sorted(counts.items())],
             'official_test_image_bytes_loaded':False,'masks_loaded':False,
             'policy':[
                 'Fit uses original training only; model-selection data must be split from fit before training.',
                 'Original validation groups are split approximately 50/50 into calibration and evaluation.',
                 'Calibration is reserved for final threshold selection, not repeated model selection.',
                 'Evaluation and probes must not tune weights, thresholds or category selection.',
                 'Cross-dataset probes have no binary suitability ground truth; report routing/acceptance rates, not accuracy.',
                 'other_domain means outside NEU/Severstal scope, not defective, nonmetal or unsupported by the whole app.',
                 'Unseen-category probes are limited coverage, not proof of arbitrary unknown-input rejection.',
                 'No camera suitability claim: independent labeled camera captures are still needed.',
                 'Near-duplicates and capture-group leakage are not excluded by exact hashes alone.',
                 'Use image content, never filename, source dimensions or dataset metadata as model input.',
                 'All future crops and augmentations inherit their original image role and pixel group.'
             ],'records':rows}
    canonical=json.dumps({'seed':payload['seed'],'source_manifests':provenance,'records':rows},sort_keys=True).encode()
    payload['assignment_sha256']=hashlib.sha256(canonical).hexdigest()
    folder=project/'outputs/compatibility_data'/(
        datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    path=folder/'manifest.json'
    path.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print('\nCompatibility data preparation: PASS')
    for row in payload['counts']: print(f"{row['role']:24s} {row['dataset']:16s} {row['images']}")
    print('Held-out MVTec categories:',', '.join(HELD_OUT_MVTEC))
    print('Exact duplicate rows collapsed:',duplicates)
    print('Assignment SHA256:',payload['assignment_sha256'])
    print('Manifest:',path)
    print('No official test image bytes, masks or checkpoints loaded. Original splits unchanged.')
    print('Model NOT FITTED; cross-dataset probes are not labels of physical incompatibility.')
    return payload,path



COMPATIBILITY_LABELS = ('neu_det', 'severstal', 'other_domain')
EXPANDED_LABELS = ('neu_det', 'severstal', 'carpet', 'tile', 'other_domain')
VIEW_PROTOCOL = 'gray_three_square_views_v1'


def load_prepared_manifest(path, labels=COMPATIBILITY_LABELS):
    path=Path(path).resolve(); raw=path.read_bytes()
    manifest=json.loads(raw.decode('utf-8'))
    if manifest.get('version') not in (2,3) or manifest.get('status')!='PREPARED_NOT_FITTED':
        raise ValueError('Expected the version 2 compatibility preparation manifest')
    content={k:manifest[k] for k in ('seed','source_manifests','records')}
    digest=hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()
    if digest!=manifest['assignment_sha256']:
        raise ValueError('Compatibility assignments changed since preparation')
    verify_role_separation(manifest['records'])
    records=[r for r in manifest['records'] if r['role']=='fit']
    if not records or any(r['source_split']!='train' for r in records):
        raise ValueError('Fit must use original training data only')
    if any(r['label'] not in labels for r in records):
        raise ValueError('Unexpected fitting label')
    if any(r.get('category') in manifest['held_out_mvtec_categories'] for r in records):
        raise ValueError('Held-out category leaked into fitting')
    # Confirm metadata consistency; never open calibration/evaluation/probe images here.
    for source in manifest['source_manifests'].values():
        if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()!=source['sha256']:
            raise ValueError(f"Original manifest changed: {source['path']}")
    return manifest,sorted(records,key=lambda r:(r['stratum'],r['image_id'])),hashlib.sha256(raw).hexdigest()


def split_fit_records(records, seed=42, labels=COMPATIBILITY_LABELS):
    """Reserve 20% of original FIT groups for model selection, not calibration."""
    strata=defaultdict(lambda:defaultdict(list))
    for index,r in enumerate(records):
        if r['role']!='fit': raise ValueError('Non-fit row passed to model-selection split')
        strata[r['stratum']][r['pixel_sha256']].append(index)
    train,selection=[],[]
    for stratum,groups in sorted(strata.items()):
        ordered=sorted(groups,key=lambda h:hashlib.sha256(f'{seed}:head_selection:{stratum}:{h}'.encode()).hexdigest())
        if len(ordered)<2: raise ValueError(f'Too few fit groups: {stratum}')
        cut=max(1,len(ordered)//5)
        for i,digest in enumerate(ordered):
            (selection if i<cut else train).extend(groups[digest])
    for indices in (train,selection):
        if {records[i]['label'] for i in indices}!=set(labels):
            raise ValueError('Every internal subset needs all configured labels')
    return sorted(train),sorted(selection)


def compatibility_views(encoded):
    """Three fixed grayscale square crops -> [3,3,224,224] NumPy float32.

    Square side is 80% of the short edge. Centres lie at 20%, 50%, 80%
    of available travel along the long edge. Do not pass dimensions to the head.
    Same pixel processing must be used during calibration and inference.
    """
    import io
    import numpy as np
    from PIL import Image,ImageOps
    with Image.open(io.BytesIO(encoded)) as source:
        source=ImageOps.exif_transpose(source).convert('L')
        width,height=source.size
        if min(width,height)<16: raise ValueError('Image is too small for compatibility views')
        side=max(16,int(min(width,height)*0.8))
        views=[]
        for fraction in (0.2,0.5,0.8):
            x=round((width-side)*(fraction if width>=height else 0.5))
            y=round((height-side)*(fraction if height>width else 0.5))
            crop=source.crop((x,y,x+side,y+side)).resize((224,224),Image.Resampling.BILINEAR)
            a=np.asarray(crop,dtype=np.float32)/255.0
            rgb=np.repeat(a[None,:,:],3,axis=0)
            mean=np.array([.485,.456,.406],dtype=np.float32)[:,None,None]
            std=np.array([.229,.224,.225],dtype=np.float32)[:,None,None]
            views.append((rgb-mean)/std)
    return np.stack(views).astype(np.float32)


def class_metrics(truth,predictions,labels=COMPATIBILITY_LABELS):
    size=len(labels)
    matrix=[[0]*size for _ in range(size)]
    for actual,predicted in zip(truth,predictions):matrix[int(actual)][int(predicted)]+=1
    per_class={}
    for i,name in enumerate(labels):
        tp=matrix[i][i];fp=sum(row[i] for row in matrix)-tp;fn=sum(matrix[i])-tp
        per_class[name]={'precision':tp/(tp+fp) if tp+fp else 0.0,
                         'recall':tp/(tp+fn) if tp+fn else 0.0,
                         'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
                         'support':sum(matrix[i])}
    total=sum(map(sum,matrix))
    return {'macro_f1':sum(v['f1'] for v in per_class.values())/size,
            'accuracy':sum(matrix[i][i] for i in range(size))/total if total else 0.0,
            'confusion_matrix_rows_true_columns_predicted':matrix,'per_class':per_class,'images':total}


def fit_compatibility(manifest_path, project_root, epochs=100, batch_size=16, labels=COMPATIBILITY_LABELS):
    """Frozen pretrained features + class-balanced linear head. No calibration."""
    import time
    import random
    import numpy as np
    import torch
    import torch.nn.functional as F
    import torchvision
    from torchvision.models import resnet18,ResNet18_Weights
    if epochs<1 or batch_size<1: raise ValueError('Epochs and batch size must be positive')
    manifest,records,manifest_hash=load_prepared_manifest(manifest_path,labels)
    train_indices,selection_indices=split_fit_records(records,labels=labels)
    seed=42; random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    extractor=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    extractor.fc=torch.nn.Identity()
    extractor.requires_grad_(False).eval().to(device)
    features=[]; started=time.perf_counter()
    print('Device:',device)
    print('Compatibility labels:',', '.join(labels))
    print('Original fit images:',len(records),'| Head training:',len(train_indices),
          '| Internal model-selection:',len(selection_indices))
    print('Frozen ResNet-18; three grayscale square views per image.',flush=True)
    for start in range(0,len(records),batch_size):
        chunk=records[start:start+batch_size];views=[]
        for r in chunk:
            encoded=Path(r['image_path']).read_bytes()
            if hashlib.sha256(encoded).hexdigest()!=r['file_sha256']:
                raise ValueError(f"Image changed since preparation: {r['image_id']}")
            views.append(compatibility_views(encoded))
        inputs=torch.from_numpy(np.stack(views)).flatten(0,1).to(device)
        with torch.no_grad():
            vectors=extractor(inputs).reshape(len(chunk),3,512).mean(dim=1)
            vectors=F.normalize(vectors,p=2,dim=1)
        if not torch.isfinite(vectors).all():raise ValueError('Non-finite extracted features')
        features.append(vectors.cpu())
        done=start+len(chunk)
        if (start//batch_size+1)%20==0 or done==len(records):
            print(f'  Feature extraction: {done}/{len(records)} images',flush=True)
    features=torch.cat(features)
    targets=torch.tensor([labels.index(r['label']) for r in records],dtype=torch.long)
    train_idx=torch.tensor(train_indices);selection_idx=torch.tensor(selection_indices)
    train_x=features[train_idx].to(device);train_y=targets[train_idx].to(device)
    select_x=features[selection_idx].to(device);select_y=targets[selection_idx].to(device)
    head=torch.nn.Linear(512,len(labels)).to(device)
    counts=torch.bincount(train_y,minlength=len(labels)).float()
    weights=(len(train_y)/(len(labels)*counts)).to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=0.01,weight_decay=0.0001)
    # A finite-gradient check before any optimizer step.
    smoke=F.cross_entropy(head(train_x[:min(16,len(train_x))]),train_y[:min(16,len(train_y))])
    smoke.backward()
    if not torch.isfinite(smoke) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()):
        raise RuntimeError('Compatibility head forward/backward check failed')
    optimizer.zero_grad(set_to_none=True)
    print('Compatibility head forward/backward: PASS',flush=True)
    run=Path(project_root).resolve()/'outputs/checkpoints'/(
        ('compatibility_four_domains_' if labels==EXPANDED_LABELS else 'compatibility_neu_severstal_')+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    run.mkdir(parents=True,exist_ok=False)
    def save_json(name,value):
        target=run/name;temporary=target.with_suffix(target.suffix+'.tmp')
        temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temporary.replace(target)
    settings={'version':1,'labels':list(labels),'seed':seed,
              'extractor':'resnet18','pretrained_weights':'ResNet18_Weights.IMAGENET1K_V1',
              'extractor_frozen':True,'embedding_dimension':512,'head':f'Linear(512,{len(labels)})',
              'view_protocol':VIEW_PROTOCOL,'view_aggregation':'mean feature then L2 normalize',
              'view_details':'EXIF transpose; grayscale; 0.8 short-edge square crops at 0.2/0.5/0.8 long-edge travel; bilinear 224x224; ImageNet normalization',
              'loss':'mean of inverse-class-frequency weighted per-example cross entropy',
              'optimizer':'AdamW','learning_rate':0.01,'weight_decay':0.0001,
              'maximum_epochs':epochs,'head_batch_size':256,'patience':12,
              'selection_metric':'internal selection macro F1, then unweighted CE loss on ties',
              'fit_manifest_path':str(Path(manifest_path).resolve()),'fit_manifest_sha256':manifest_hash,
              'assignment_sha256':manifest['assignment_sha256'],
              'original_fit_images':len(records),'head_training_images':len(train_indices),
              'internal_selection_images':len(selection_indices),
              'device':str(device),'torch_version':str(torch.__version__),'torchvision_version':str(torchvision.__version__),
              'calibration_images_loaded':False,'evaluation_images_loaded':False,
              'probe_images_loaded':False,'official_test_images_loaded':False,
              'status':'UNCALIBRATED_NOT_FOR_APP',
              'limitations':'Dataset-origin baseline; grayscale/crops reduce simple format cues but do not prove surface suitability or camera generalization.'}
    save_json('settings.json',settings)
    selection_set=set(selection_indices)
    save_json('fit_subsets.json',[{'image_id':r['image_id'],'source_dataset':r['source_dataset'],
                                 'pixel_sha256':r['pixel_sha256'],
                                 'subset':'internal_selection' if i in selection_set else 'head_training'} for i,r in enumerate(records)])
    print('Run folder:',run,flush=True)
    history=[];best_f1=-1.;best_loss=float('inf');best_state=None;best_metrics=None;stale=0
    cpu_generator=torch.Generator().manual_seed(seed)
    for epoch in range(1,epochs+1):
        head.train();order=torch.randperm(len(train_y),generator=cpu_generator);loss_sum=0.0
        for batch in order.split(256):
            batch=batch.to(device);optimizer.zero_grad(set_to_none=True)
            logits=head(train_x[batch])
            loss=(F.cross_entropy(logits,train_y[batch],reduction='none')*weights[train_y[batch]]).mean()
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.0,error_if_nonfinite=True)
            optimizer.step();loss_sum+=float(loss.detach())*len(batch)
        head.eval()
        with torch.no_grad():
            logits=head(select_x);val_loss=float(F.cross_entropy(logits,select_y))
            if not torch.isfinite(logits).all() or not np.isfinite(val_loss):raise RuntimeError('Non-finite selection output')
            predictions=logits.argmax(1).cpu().tolist()
        metrics=class_metrics(select_y.cpu().tolist(),predictions,labels)
        f1=metrics['macro_f1']
        improved=f1>best_f1+1e-12 or (abs(f1-best_f1)<=1e-12 and val_loss<best_loss-1e-8)
        if improved:
            best_f1,best_loss,best_epoch,best_metrics=f1,val_loss,epoch,metrics
            best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()};stale=0
        else:stale+=1
        history.append({'epoch':epoch,'training_loss':loss_sum/len(train_y),
                        'internal_selection_loss':val_loss,'internal_selection_macro_f1':f1})
        save_json('history.json',history)
        print(f'Epoch {epoch}/{epochs} | Train loss {loss_sum/len(train_y):.5f} | Internal selection F1 {f1:.4f} | Loss {val_loss:.5f}',flush=True)
        if stale>=12:
            print('Early stopping.',flush=True);break
    if best_state is None:raise RuntimeError('No valid head checkpoint')
    # Reference bank uses head-training images only, never internal selection.
    bank_indices=[]
    for label in range(len(labels)-1):
        eligible=[i for i in train_indices if int(targets[i])==label]
        eligible.sort(key=lambda i:hashlib.sha256(f'{seed}:reference:{records[i]["pixel_sha256"]}'.encode()).hexdigest())
        bank_indices.extend(eligible[:1024])
    checkpoint={'settings':settings,'epoch':best_epoch,
                'extractor_state_dict':{k:v.detach().cpu() for k,v in extractor.state_dict().items()},
                'head_state_dict':best_state,'internal_selection_metrics':best_metrics,
                'reference_embeddings':features[bank_indices].clone(),
                'reference_labels':targets[bank_indices].clone(),
                'reference_pixel_hashes':[records[i]['pixel_sha256'] for i in bank_indices]}
    target=run/'best_model.pt';temporary=run/'best_model.pt.tmp'
    torch.save(checkpoint,temporary);temporary.replace(target)
    # Verify serialized tensors and the head's selection predictions without new images.
    restored=torch.load(target,map_location='cpu',weights_only=True)
    extractor_equal=all(torch.equal(v,restored['extractor_state_dict'][k]) for k,v in checkpoint['extractor_state_dict'].items())
    reloaded_head=torch.nn.Linear(512,len(labels)).to(device);reloaded_head.load_state_dict(restored['head_state_dict']);reloaded_head.eval()
    head.load_state_dict(best_state);head.eval()
    with torch.no_grad():
        difference=float((head(select_x)-reloaded_head(select_x)).abs().max())
    if not extractor_equal or difference!=0.0 or not torch.equal(restored['reference_embeddings'],checkpoint['reference_embeddings']):
        raise RuntimeError('Checkpoint serialization reproduction failed')
    if hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()!=manifest_hash:
        raise RuntimeError('Preparation manifest changed during fitting')
    for source in manifest['source_manifests'].values():
        if hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()!=source['sha256']:
            raise RuntimeError('Source manifest changed during fitting')
    summary={'best_epoch':best_epoch,'epochs_completed':len(history),
             'best_internal_selection_metrics':best_metrics,'best_internal_selection_loss':best_loss,
             'minutes_including_feature_extraction':(time.perf_counter()-started)/60,
             'reference_bank_shape':list(checkpoint['reference_embeddings'].shape),
             'checkpoint_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
             'serialization_reproduction':{'extractor_tensors_equal':extractor_equal,'maximum_head_logit_difference':difference},
             'status':'FITTED_NOT_CALIBRATED','calibration_images_loaded':False,
             'evaluation_images_loaded':False,'probe_images_loaded':False,'official_test_images_loaded':False}
    save_json('summary.json',summary)
    print('\nCompatibility fitting: PASS')
    print('Best epoch:',best_epoch,'| Internal model-selection macro F1:',f'{best_f1:.4f}')
    print('Checkpoint serialization reproduction: PASS')
    print('Checkpoint:',target)
    print('Checkpoint SHA256:',summary['checkpoint_sha256'])
    print('No calibration, evaluation, probe or official test image bytes loaded.')
    print('Existing defect checkpoints unchanged. Compatibility model remains UNCALIBRATED; no app integration yet.')
    return summary,run



def choose_acceptance_rules(scores,labels=COMPATIBILITY_LABELS):
    """Select gates on calibration data only; rates are empirical, not guarantees."""
    import numpy as np
    truth=np.array([r['true_label'] for r in scores])
    probs=np.array([r['probabilities'] for r in scores],dtype=float)
    distances=np.array([r['distances'] for r in scores],dtype=float)
    if probs.shape!=(len(scores),len(labels)) or distances.shape!=(len(scores),len(labels)-1):
        raise ValueError('Invalid calibration score shapes')
    if not np.isfinite(probs).all() or not np.isfinite(distances).all():
        raise ValueError('Non-finite calibration scores')
    predicted=probs.argmax(1); rules={}
    for index,label in enumerate(labels[:-1]):
        positive=truth==label
        if not positive.any():raise ValueError(f'Missing calibration class: {label}')
        negatives=[truth==other for other in labels if other!=label]
        if any(not mask.any() for mask in negatives):raise ValueError('Missing negative calibration class')
        best=None
        for quantile in (.90,.95,.975,.99,1.0):
            maximum=float(np.quantile(distances[positive,index],quantile,method='higher'))
            for minimum in (.50,.60,.70,.80,.85,.90,.95,.975,.99,.995):
                accepted=(predicted==index)&(probs[:,index]>=minimum)&(distances[:,index]<=maximum)
                rates=[float(accepted[mask].mean()) for mask in negatives]
                if max(rates)>.01+1e-12:continue
                correct=int((accepted&positive).sum());wrong=int((accepted&~positive).sum())
                rank=(correct,-wrong,minimum,-maximum)
                if best is None or rank>best[0]:
                    best=(rank,dict(enabled=correct>0,minimum_probability=minimum,
                        maximum_distance=maximum,distance_quantile=quantile,
                        correct_accepts=correct,positive_images=int(positive.sum()),
                        correct_acceptance_rate=correct/int(positive.sum()),
                        wrong_accepts=wrong,negative_images=int((~positive).sum()),
                        per_negative_domain_false_acceptance={other:rate for other,rate in zip(
                            [x for x in labels if x!=label],rates)}))
        rules[label]=best[1] if best else dict(enabled=False,reason='No candidate met the empirical calibration constraint')
    return rules


def calibration_decision(row,rules,labels=COMPATIBILITY_LABELS):
    index=max(range(len(labels)),key=lambda i:row['probabilities'][i])
    if index==len(labels)-1:return 'other_domain'
    label=labels[index];rule=rules[label]
    if (rule['enabled'] and row['probabilities'][index]>=rule['minimum_probability']
            and row['distances'][index]<=rule['maximum_distance']):return label
    return 'uncertain'


def calibrate_compatibility(manifest_path,checkpoint_path,batch_size=16):
    """Read calibration images only. Freeze candidate gates; do not tune model weights."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torchvision.models import resnet18
    if batch_size<1:raise ValueError('Batch size must be positive')
    checkpoint_path=Path(checkpoint_path).resolve()
    checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    settings=checkpoint['settings']
    labels=tuple(settings['labels'])
    if labels not in (COMPATIBILITY_LABELS,EXPANDED_LABELS):
        raise ValueError('Unsupported compatibility class order')
    manifest,_,manifest_hash=load_prepared_manifest(manifest_path,labels)
    if (settings['fit_manifest_sha256']!=manifest_hash
            or settings['assignment_sha256']!=manifest['assignment_sha256']):
        raise ValueError('Checkpoint does not match prepared assignments')
    if settings['view_protocol']!=VIEW_PROTOCOL:
        raise ValueError('Unsupported checkpoint preprocessing or class order')
    rows=sorted([r for r in manifest['records'] if r['role']=='calibration'],
                key=lambda r:(r['source_dataset'],r['image_id']))
    if not rows or any(r['source_split']!='val' for r in rows):
        raise ValueError('Calibration requires prepared validation rows')
    if any(r['label'] not in labels for r in rows):raise ValueError('Unexpected calibration label')
    if any(r.get('category') in manifest['held_out_mvtec_categories'] for r in rows):
        raise ValueError('Held-out category entered calibration')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    extractor=resnet18(weights=None);extractor.fc=torch.nn.Identity()
    extractor.load_state_dict(checkpoint['extractor_state_dict'],strict=True)
    extractor.requires_grad_(False).eval().to(device)
    head=torch.nn.Linear(512,len(labels));head.load_state_dict(checkpoint['head_state_dict'],strict=True)
    head.requires_grad_(False).eval().to(device)
    bank=checkpoint['reference_embeddings'].to(device)
    bank_labels=checkpoint['reference_labels'].to(device)
    if bank.ndim!=2 or bank.shape[1]!=512 or not torch.isfinite(bank).all():
        raise ValueError('Invalid reference bank')
    banks=[bank[bank_labels==i] for i in range(len(labels)-1)]
    if any(len(b)==0 for b in banks):raise ValueError('Missing reference class')
    print('Device:',device,'| Calibration images:',len(rows),flush=True)
    print('Compatibility labels:',', '.join(labels),flush=True)
    scores=[]
    with torch.no_grad():
        for start in range(0,len(rows),batch_size):
            chunk=rows[start:start+batch_size];views=[]
            for row in chunk:
                encoded=Path(row['image_path']).read_bytes()
                if hashlib.sha256(encoded).hexdigest()!=row['file_sha256']:
                    raise ValueError(f"Image changed: {row['image_id']}")
                views.append(compatibility_views(encoded))
            inputs=torch.from_numpy(np.stack(views)).flatten(0,1).to(device)
            features=F.normalize(extractor(inputs).reshape(len(chunk),3,512).mean(1),p=2,dim=1)
            probabilities=head(features).softmax(1).cpu().tolist()
            # Exact cosine distance to nearest stored training reference.
            distances=torch.stack([(1-features@b.T).clamp(0,2).min(1).values for b in banks],dim=1).cpu().tolist()
            for row,prob,distance in zip(chunk,probabilities,distances):
                scores.append(dict(image_id=row['image_id'],source_dataset=row['source_dataset'],
                    true_label=row['label'],pixel_sha256=row['pixel_sha256'],
                    probabilities=prob,distances=distance))
            done=start+len(chunk)
            if (start//batch_size+1)%10==0 or done==len(rows):
                print(f'  Calibration: {done}/{len(rows)}',flush=True)
    rules=choose_acceptance_rules(scores,labels)
    for row in scores:row['decision']=calibration_decision(row,rules,labels)
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()!=checkpoint_hash:
        raise RuntimeError('Checkpoint changed during calibration')
    load_prepared_manifest(manifest_path,labels)
    if hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()!=manifest_hash:
        raise RuntimeError('Preparation manifest changed')
    counts=dict(Counter(r['decision'] for r in scores))
    artifact=dict(version=1,status='CALIBRATED_PENDING_INDEPENDENT_EVALUATION',
        checkpoint=str(checkpoint_path),checkpoint_sha256=checkpoint_hash,
        manifest_path=str(Path(manifest_path).resolve()),manifest_sha256=manifest_hash,
        assignment_sha256=manifest['assignment_sha256'],view_protocol=VIEW_PROTOCOL,
        labels=list(labels),distance='nearest reference cosine distance on L2-normalized mean features',
        policy='Argmax must match candidate; probability and distance gates must both pass; otherwise uncertain. Other-domain argmax gives other_domain.',
        selection='Maximize correct acceptance with <=1% empirical false acceptance separately per other calibration domain; ties minimize wrong accepts, then prefer stricter gates.',
        probability_candidates=[.50,.60,.70,.80,.85,.90,.95,.975,.99,.995],
        distance_quantiles=[.90,.95,.975,.99,1.0],rules=rules,
        calibration_images=len(scores),decision_counts=counts,
        calibration_class_counts=dict(Counter(r['true_label'] for r in scores)),
        evaluation_note=manifest.get('evaluation_note','Separate prepared evaluation group; no threshold tuning on it.'),
        limitations='These are dataset-domain gates, not proof of physical compatibility. Softmax values are not calibrated probabilities. The 1% constraint is empirical on calibration only, not a future error guarantee. Camera data remain unvalidated.',
        evaluation_images_loaded=False,probe_images_loaded=False,official_test_images_loaded=False)
    run=checkpoint_path.parent/('calibration_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    run.mkdir(parents=True,exist_ok=False)
    (run/'calibration.json').write_text(json.dumps(artifact,indent=2,allow_nan=False),encoding='utf-8')
    (run/'scores.json').write_text(json.dumps(scores,indent=2,allow_nan=False),encoding='utf-8')
    restored=json.loads((run/'calibration.json').read_text(encoding='utf-8'))
    if any(calibration_decision(row,restored['rules'],tuple(restored['labels']))!=row['decision'] for row in scores):
        raise RuntimeError('Saved-rule decision reproduction failed')
    print('\nCompatibility calibration: PASS')
    print(json.dumps(rules,indent=2));print('Decision counts:',counts)
    print('Saved-rule decision reproduction: PASS')
    print('Calibration saved:',run/'calibration.json')
    print('Checkpoint unchanged. No evaluation, probe or official test image bytes loaded.')
    print('Independent evaluation required before app integration.')
    return artifact,run


def summarize_compatibility_scores(scores,labels=COMPATIBILITY_LABELS):
    """Keep labelled evaluation separate from probes with no compatibility labels."""
    decisions=list(labels)+['uncertain']
    def counts(rows):
        return {d:sum(r['decision']==d for r in rows) for d in decisions}
    evaluation=[r for r in scores if r['role']=='evaluation']
    matrix=[];per_class={}
    for label in labels:
        subset=[r for r in evaluation if r['true_label']==label]
        row=[sum(r['decision']==d for r in subset) for d in decisions];matrix.append(row)
        correct=sum(r['decision']==label for r in subset)
        per_class[label]={'images':len(subset),'decision_counts':counts(subset),
                          'correct_decision_rate':correct/len(subset) if subset else None}
    accepted=[r for r in evaluation if r['decision'] in labels[:-1]]
    correct=sum(r['decision']==r['true_label'] for r in accepted)
    target=[r for r in evaluation if r['true_label'] in labels[:-1]]
    target_correct=sum(r['decision']==r['true_label'] for r in target)
    gates={}
    for label in labels[:-1]:
        negatives={}
        for other in labels:
            if other==label:continue
            subset=[r for r in evaluation if r['true_label']==other]
            wrong=sum(r['decision']==label for r in subset)
            negatives[other]={'images':len(subset),'false_accepts':wrong,
                             'false_acceptance_rate':wrong/len(subset) if subset else None}
        gates[label]=negatives
    unseen=[r for r in scores if r['role']=='unseen_category_probe']
    def unseen_summary(rows):
        routed=sum(r['decision'] in labels[:-1] for r in rows)
        return {'images':len(rows),'decision_counts':counts(rows),'target_domain_accepts':routed,
                'target_domain_acceptance_rate':routed/len(rows) if rows else None}
    probes=[r for r in scores if r['role']=='cross_dataset_probe']
    return {'evaluation':{'images':len(evaluation),'row_labels':list(labels),
                'column_labels':decisions,'confusion_matrix':matrix,'per_class':per_class,
                'target_images':len(target),'correct_target_accepts':target_correct,
                'correct_target_acceptance_rate':target_correct/len(target) if target else None,
                'target_routed_images':len(accepted),'correct_target_routes':correct,
                'target_routing_precision':correct/len(accepted) if accepted else None,
                'per_gate_negative_domain_results':gates},
            'unseen_category_probe':{**unseen_summary(unseen),
                'per_category':{category:unseen_summary([r for r in unseen if r['category']==category])
                                for category in sorted({r['category'] for r in unseen})},
                'note':'Target-domain acceptance is measured for held-out dataset categories; this is not a universal physical-incompatibility assessment.'},
            'cross_dataset_probe':{domain:{'images':len([r for r in probes if r['source_dataset']==domain]),
                'decision_counts':counts([r for r in probes if r['source_dataset']==domain])}
                for domain in sorted({r['source_dataset'] for r in probes})},
            'cross_dataset_note':'Descriptive routing only. GC10-DET and KolektorSDD2 have no physical-compatibility ground-truth labels here; do not treat acceptance as a false positive.'}


def select_evaluation_rows(manifest,labels=COMPATIBILITY_LABELS):
    roles={'evaluation','unseen_category_probe','cross_dataset_probe'}
    rows=sorted([r for r in manifest['records'] if r['role'] in roles],
                key=lambda r:(r['role'],r['source_dataset'],r['image_id']))
    if {r['role'] for r in rows}!=roles:raise ValueError('Missing evaluation or probe group')
    if any(r['source_split']!='val' for r in rows):raise ValueError('Expected original validation sources only')
    if {r['label'] for r in rows if r['role']=='evaluation'}!=set(labels):
        raise ValueError('Evaluation needs all configured dataset-domain labels')
    for row in rows:
        heldout=row.get('category') in manifest['held_out_mvtec_categories']
        if row['role']=='unseen_category_probe' and not heldout:raise ValueError('Unexpected unseen-category record')
        if row['role']=='evaluation' and heldout:raise ValueError('Held-out category leaked into labelled evaluation')
        if row['role']=='cross_dataset_probe' and row['label'] is not None:
            raise ValueError('Cross-dataset probes must remain unlabelled for compatibility')
    return rows


def evaluate_compatibility(calibration_path,batch_size=16):
    """Apply frozen rules to independent evaluation/probes; never select thresholds."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torchvision.models import resnet18
    if batch_size<1:raise ValueError('Batch size must be positive')
    calibration_path=Path(calibration_path).resolve()
    raw=calibration_path.read_bytes();calibration_hash=hashlib.sha256(raw).hexdigest()
    calibration=json.loads(raw.decode('utf-8'))
    labels=tuple(calibration.get('labels',[]))
    if labels not in (COMPATIBILITY_LABELS,EXPANDED_LABELS):
        raise ValueError('Unsupported compatibility class order')
    if (calibration.get('version')!=1 or calibration.get('status')!='CALIBRATED_PENDING_INDEPENDENT_EVALUATION'
            or calibration.get('view_protocol')!=VIEW_PROTOCOL or calibration.get('labels')!=list(labels)):
        raise ValueError('Unsupported calibration artifact')
    manifest_path=Path(calibration['manifest_path']);checkpoint_path=Path(calibration['checkpoint'])
    manifest,_,manifest_hash=load_prepared_manifest(manifest_path,labels)
    if manifest_hash!=calibration['manifest_sha256'] or manifest['assignment_sha256']!=calibration['assignment_sha256']:
        raise ValueError('Calibration/manifest mismatch')
    checkpoint_hash=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if checkpoint_hash!=calibration['checkpoint_sha256']:raise ValueError('Checkpoint changed since calibration')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    settings=checkpoint['settings']
    if (settings['fit_manifest_sha256']!=manifest_hash or settings['assignment_sha256']!=manifest['assignment_sha256']
            or settings['view_protocol']!=VIEW_PROTOCOL or settings['labels']!=list(labels)):
        raise ValueError('Checkpoint/manifest/protocol mismatch')
    rows=select_evaluation_rows(manifest,labels)
    rules=calibration['rules']
    for label in labels[:-1]:
        rule=rules[label]
        if rule['enabled'] and not (0<=rule['minimum_probability']<=1 and 0<=rule['maximum_distance']<=2):
            raise ValueError('Invalid frozen rule')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    extractor=resnet18(weights=None);extractor.fc=torch.nn.Identity()
    extractor.load_state_dict(checkpoint['extractor_state_dict'],strict=True)
    extractor.requires_grad_(False).eval().to(device)
    head=torch.nn.Linear(512,len(labels));head.load_state_dict(checkpoint['head_state_dict'],strict=True)
    head.requires_grad_(False).eval().to(device)
    bank=checkpoint['reference_embeddings'].to(device);bank_labels=checkpoint['reference_labels'].to(device)
    if bank.ndim!=2 or bank.shape[1]!=512 or not torch.isfinite(bank).all():raise ValueError('Invalid reference bank')
    banks=[bank[bank_labels==i] for i in range(len(labels)-1)]
    if any(len(b)==0 for b in banks):raise ValueError('Missing reference class')
    print('Device:',device,'| Evaluation and probe images:',len(rows),flush=True)
    print('Compatibility labels:',', '.join(labels),flush=True)
    print(manifest.get('evaluation_note','Separate prepared evaluation group.'),flush=True)
    print('Frozen calibration rules; no tuning.',flush=True)
    scores=[]
    with torch.no_grad():
        for start in range(0,len(rows),batch_size):
            chunk=rows[start:start+batch_size];views=[]
            for row in chunk:
                encoded=Path(row['image_path']).read_bytes()
                if hashlib.sha256(encoded).hexdigest()!=row['file_sha256']:
                    raise ValueError(f"Image changed: {row['image_id']}")
                views.append(compatibility_views(encoded))
            inputs=torch.from_numpy(np.stack(views)).flatten(0,1).to(device)
            features=F.normalize(extractor(inputs).reshape(len(chunk),3,512).mean(1),p=2,dim=1)
            probabilities=head(features).softmax(1)
            distances=torch.stack([(1-features@b.T).clamp(0,2).min(1).values for b in banks],dim=1)
            if not torch.isfinite(probabilities).all() or not torch.isfinite(distances).all():
                raise ValueError('Non-finite evaluation scores')
            for row,prob,distance in zip(chunk,probabilities.cpu().tolist(),distances.cpu().tolist()):
                score=dict(image_id=row['image_id'],source_dataset=row['source_dataset'],role=row['role'],
                           category=row.get('category'),true_label=row['label'],pixel_sha256=row['pixel_sha256'],
                           probabilities=prob,distances=distance)
                score['decision']=calibration_decision(score,rules,labels);scores.append(score)
            done=start+len(chunk)
            if (start//batch_size+1)%10==0 or done==len(rows):print(f'  Evaluation/probes: {done}/{len(rows)}',flush=True)
    # Metadata and artifact integrity checks only; protected image bytes are not opened.
    load_prepared_manifest(manifest_path,labels)
    for path,expected in ((checkpoint_path,checkpoint_hash),(manifest_path,manifest_hash),(calibration_path,calibration_hash)):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise RuntimeError(f'Artifact changed: {path}')
    metrics=summarize_compatibility_scores(scores,labels)
    report=dict(version=1,status='EVALUATION_COMPLETED_REVIEW_REQUIRED',metrics=metrics,
                checkpoint=str(checkpoint_path),checkpoint_sha256=checkpoint_hash,
                calibration=str(calibration_path),calibration_sha256=calibration_hash,
                manifest_sha256=manifest_hash,assignment_sha256=manifest['assignment_sha256'],
                frozen_rules=rules,images=len(rows),threshold_tuning=False,
                fit_images_loaded=False,calibration_images_loaded=False,official_test_images_loaded=False,
                camera_images_tested=False,labels=list(labels),
                evaluation_note=manifest.get('evaluation_note','Separate prepared evaluation group.'),
                note='Execution success is not an accuracy acceptance verdict. Review routing errors, uncertainty and probe behavior before integration; this evaluates dataset-domain recognition, not physical compatibility.')
    run=checkpoint_path.parent/('compatibility_evaluation_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    run.mkdir(parents=True,exist_ok=False)
    (run/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    (run/'scores.json').write_text(json.dumps(scores,indent=2,allow_nan=False),encoding='utf-8')
    restored=json.loads((run/'scores.json').read_text(encoding='utf-8'))
    if summarize_compatibility_scores(restored,labels)!=metrics or any(calibration_decision(r,rules,labels)!=r['decision'] for r in restored):
        raise RuntimeError('Saved evaluation reproduction failed')
    print('\nCompatibility evaluation: COMPLETED')
    print(json.dumps(metrics,indent=2))
    print('Saved-score metrics and decisions reproduction: PASS')
    print('Results saved:',run/'metrics.json')
    print('Checkpoint, calibration and original manifests unchanged. No threshold tuning.')
    print('No fit, calibration or official test image bytes loaded. Camera compatibility remains untested.')
    return report,run


class CompatibilityChecker:
    """Read-only inference for the evaluated dataset-appearance suggestion model."""
    def __init__(self,calibration_path,checkpoint_path):
        import torch
        from torchvision.models import resnet18
        self.torch=torch
        calibration_path=Path(calibration_path);checkpoint_path=Path(checkpoint_path)
        self.calibration=json.loads(calibration_path.read_text(encoding='utf-8'))
        self.calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest()
        self.checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        c=self.calibration
        self.labels=tuple(c.get('labels',[]))
        if self.labels not in (COMPATIBILITY_LABELS,EXPANDED_LABELS):
            raise ValueError('Unsupported compatibility class order')
        if c.get('version')!=1 or c.get('view_protocol')!=VIEW_PROTOCOL or c.get('labels')!=list(self.labels):
            raise ValueError('Unsupported compatibility calibration')
        if self.checkpoint_sha256!=c['checkpoint_sha256']:raise ValueError('Compatibility checkpoint hash mismatch')
        saved=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
        settings=saved['settings']
        if settings['view_protocol']!=VIEW_PROTOCOL or settings['labels']!=list(self.labels) or settings['assignment_sha256']!=c['assignment_sha256']:
            raise ValueError('Compatibility model/calibration mismatch')
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        self.extractor=resnet18(weights=None);self.extractor.fc=torch.nn.Identity()
        self.extractor.load_state_dict(saved['extractor_state_dict'],strict=True)
        self.extractor.requires_grad_(False).eval().to(self.device)
        self.head=torch.nn.Linear(512,len(self.labels));self.head.load_state_dict(saved['head_state_dict'],strict=True)
        self.head.requires_grad_(False).eval().to(self.device)
        bank=saved['reference_embeddings'].to(self.device);labels=saved['reference_labels'].to(self.device)
        self.banks=[bank[labels==i] for i in range(len(self.labels)-1)]
        if any(len(b)==0 or b.ndim!=2 or b.shape[1]!=512 or not torch.isfinite(b).all() for b in self.banks):
            raise ValueError('Invalid compatibility reference bank')
        for label in self.labels[:-1]:
            r=c['rules'][label]
            if r['enabled'] and not (0<=r['minimum_probability']<=1 and 0<=r['maximum_distance']<=2):
                raise ValueError('Invalid compatibility acceptance rule')

    def predict(self,encoded):
        import torch.nn.functional as F
        torch=self.torch
        inputs=torch.from_numpy(compatibility_views(encoded)).to(self.device)
        with torch.no_grad():
            features=F.normalize(self.extractor(inputs).mean(0,keepdim=True),p=2,dim=1)
            probabilities=self.head(features).softmax(1)[0]
            distances=torch.stack([(1-features@b.T).clamp(0,2).min() for b in self.banks])
        if not torch.isfinite(probabilities).all() or not torch.isfinite(distances).all():
            raise ValueError('Non-finite compatibility inference')
        result={'labels':list(self.labels),'probabilities':probabilities.cpu().tolist(),'distances':distances.cpu().tolist(),
                'checkpoint_sha256':self.checkpoint_sha256,'calibration_sha256':self.calibration_sha256}
        result['decision']=calibration_decision(result,self.calibration['rules'],self.labels)
        return result


def prepare_expanded_domains(manifest_path,project_root):
    """Relabel existing assignments, without changing membership or opening images."""
    import copy
    source,_,source_hash=load_prepared_manifest(manifest_path)
    if source['version']!=2:raise ValueError('Use the original three-domain preparation manifest')
    expanded=copy.deepcopy(source)
    expanded['version']=3
    expanded['labels']=list(EXPANDED_LABELS)
    expanded['parent_manifest']={'path':str(Path(manifest_path).resolve()),'sha256':source_hash}
    for row in expanded['records']:
        if row['source_dataset']=='mvtec_ad' and row.get('category') in ('carpet','tile'):
            if row['role'] not in ('fit','calibration','evaluation'):raise ValueError('Unexpected carpet/tile role')
            row['label']=row['category']
    verify_role_separation(expanded['records'])
    for role in ('fit','calibration','evaluation'):
        if {r['label'] for r in expanded['records'] if r['role']==role}!=set(EXPANDED_LABELS):
            raise ValueError(f'Missing expanded class in {role}')
    expanded['expanded_label_counts']={role:dict(Counter(r['label'] for r in expanded['records'] if r['role']==role))
                                       for role in ('fit','calibration','evaluation')}
    expanded['evaluation_note']='Follow-up development evaluation: these image groups were previously evaluated using the three-domain checker. Do not call them a fresh untouched test set.'
    canonical={k:expanded[k] for k in ('seed','source_manifests','records')}
    expanded['assignment_sha256']=hashlib.sha256(json.dumps(canonical,sort_keys=True).encode()).hexdigest()
    run=Path(project_root).resolve()/'outputs/compatibility_data'/('four_domains_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    run.mkdir(parents=True,exist_ok=False)
    output=run/'manifest.json';output.write_text(json.dumps(expanded,indent=2),encoding='utf-8')
    load_prepared_manifest(output,EXPANDED_LABELS)
    if hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()!=source_hash:raise RuntimeError('Original preparation changed')
    print('Expanded domain preparation: PASS')
    print(json.dumps(expanded['expanded_label_counts'],indent=2))
    print('Expanded manifest:',output)
    print('Original memberships and files unchanged; no image bytes loaded during relabelling.')
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['audit','prepare','fit','calibrate','evaluate','fit-expanded'])
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--neu-images',type=Path)
    parser.add_argument('--severstal-images',type=Path)
    parser.add_argument('--mvtec-root',type=Path)
    parser.add_argument('--gc10-root',type=Path)
    parser.add_argument('--kolektor-root',type=Path)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=16)
    args=parser.parse_args()
    if args.command=='fit-expanded':
        if args.manifest is None: parser.error('fit-expanded requires the original --manifest')
        expanded=prepare_expanded_domains(args.manifest,args.project_root)
        fit_compatibility(expanded,args.project_root,args.epochs,args.batch_size,EXPANDED_LABELS)
        return 0
    if args.command=='evaluate':
        if args.calibration is None: parser.error('evaluate requires --calibration PATH')
        evaluate_compatibility(args.calibration,args.batch_size)
        return 0
    if args.command=='calibrate':
        if args.manifest is None or args.checkpoint is None: parser.error('calibrate requires --manifest and --checkpoint')
        calibrate_compatibility(args.manifest,args.checkpoint,args.batch_size)
        return 0
    if args.command=='fit':
        if args.manifest is None: parser.error('fit requires --manifest PATH')
        fit_compatibility(args.manifest,args.project_root,args.epochs,args.batch_size)
        return 0
    if args.command=='prepare':
        prepare(args.project_root,args.neu_images,args.severstal_images,
                args.mvtec_root,args.gc10_root,args.kolektor_root)
        return 0
    report,_=audit(args.project_root,args.neu_images,args.severstal_images)
    return 0 if report['data_integrity_status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
