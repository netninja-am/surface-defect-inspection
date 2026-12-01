"""Week 3 functional verification of all trained frame profiles.

Run from the project root: python -m inspection.validation
Uses synthetic frames only. Does not evaluate accuracy, modify checkpoints,
open a camera, train a model, or write to inspection history.
"""
import gc
import hashlib
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_saved_result(item, saved, root):
    """Check schema and durable artifact consistency, not prediction accuracy."""
    import numpy as np
    required = ('inspection_event', 'frame_quality', 'predicted_labels',
                'checkpoint_sha256', 'threshold', 'outputs', 'result_path')
    for key in required:
        if key not in saved:
            raise AssertionError(f'Missing result field: {key}')
    if not np.isfinite(saved['threshold']) or saved['threshold'] <= 0:
        raise AssertionError('Invalid threshold')
    if saved['inspection_event']['source'] != 'synthetic_validation':
        raise AssertionError('Validation event was not labelled synthetic')
    json.dumps(saved, allow_nan=False)
    loaded = json.loads(Path(saved['result_path']).read_text(encoding='utf-8'))
    if loaded != saved:
        raise AssertionError('Saved JSON does not match the returned result')
    paths = list(saved['outputs'].values()) + [saved['result_path'], saved['inspection_event']['input_path']]
    for value in paths:
        path = Path(value).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or not path.stat().st_size:
            raise AssertionError(f'Missing or misplaced output: {path}')
    if sha256(saved['inspection_event']['input_path']) != saved['image_sha256']:
        raise AssertionError('Saved input hash does not match')
    if item['frame'].shape != item['overlay'].shape:
        raise AssertionError('Input and overlay dimensions differ')
    kind = saved['inspection_kind']
    if kind == 'detection':
        if saved['detection_count'] != len(saved['detections']):
            raise AssertionError('Detection count mismatch')
        h, w = item['frame'].shape[:2]
        ids = []
        for detection in saved['detections']:
            x1,y1,x2,y2 = detection['box_xyxy']
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise AssertionError('Box outside image bounds')
            ids.append(detection['track_id'])
        if len(ids) != len(set(ids)):
            raise AssertionError('Track ID reused within a frame')
    elif 'tracking' in saved:
        raise AssertionError('Non-detection profile unexpectedly contains box tracking')
    if saved['model_key'] == 'severstal_unet':
        with np.load(saved['outputs']['arrays'], allow_pickle=False) as arrays:
            if arrays['scores'].shape != (4,256,1600) or arrays['masks'].shape != (4,256,1600):
                raise AssertionError('Invalid Severstal array dimensions')
    if kind == 'anomaly':
        array = np.load(saved['outputs']['native_anomaly_map'], allow_pickle=False)
        if not np.isfinite(array).all():
            raise AssertionError('Non-finite anomaly map')


def main():
    import numpy as np
    import torch
    from config import (OUTPUT_DIR, CLASSIFIER_CHECKPOINT, SEGMENTATION_CHECKPOINT,
                        SEVERSTAL_CHECKPOINT, GC10_CHECKPOINT)
    from guidance.products import PRODUCT_PROFILES
    import inspection.pipeline as pipeline

    checkpoints = {
        'neu_resnet18': CLASSIFIER_CHECKPOINT,
        'kolektor_unet': SEGMENTATION_CHECKPOINT,
        'severstal_resnet18': SEVERSTAL_CHECKPOINT,
        'gc10_fasterrcnn_mobilenet': GC10_CHECKPOINT,
        'neu_retinanet': OUTPUT_DIR/'checkpoints/neu_retinanet_20261112_054656_543490/best_model.pt',
        'severstal_unet': OUTPUT_DIR/'checkpoints/severstal_unet_20261105_115456_711689/best_model.pt',
        'mvtec_tile_patch_memory': OUTPUT_DIR/'checkpoints/mvtec_tile_patch_memory_20261107_132355_288043/model.pt',
        'mvtec_carpet_patch_memory': OUTPUT_DIR/'checkpoints/mvtec_carpet_patch_memory_20261107_070712_734764/model.pt',
    }
    run = OUTPUT_DIR/'week3_validation'/f"functional_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    report = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(), torch=str(torch.__version__),
        device='cuda' if torch.cuda.is_available() else 'cpu',
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        scope='Synthetic functional check of checkpoint loading, frame adapters and output persistence. Not accuracy evaluation, full UI validation or a performance benchmark.',
        dataset_images_loaded=False, test_split_evaluated=False, history_written=False,
        profiles=[], manual_checks=[])
    report_path = run/'functional_report.json'
    # This CLI runs in its own process. Redirect generated artifacts only;
    # checkpoint paths above remain the original project paths.
    original_output_dir = pipeline.OUTPUT_DIR
    pipeline.OUTPUT_DIR = run
    yy, xx = np.indices((480,640))
    base = np.stack(((xx%256), (yy%256), ((xx+yy)%256)),axis=-1).astype(np.uint8)
    print(f"Device: {report['device']} | GPU: {report['gpu'] or 'none'}")
    print('Input: synthetic colour/texture pattern; three frames per profile.')
    try:
        for profile in PRODUCT_PROFILES.values():
            key = profile.model_key
            row = dict(profile_id=profile.profile_id, name=profile.display_name, model_key=key, status='FAIL')
            model = item = saved = None
            checkpoint = Path(checkpoints[key]) if key in checkpoints else None
            before = None
            try:
                if checkpoint is None or not checkpoint.is_file():
                    raise FileNotFoundError(f'Checkpoint unavailable: {checkpoint}')
                before = sha256(checkpoint)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                model = pipeline.make_inspector(checkpoint,key)
                row['model_load_seconds'] = time.perf_counter()-started
                event_ids = []
                row['frame_seconds'] = []
                for index in range(3):
                    item = model.inspect(np.roll(base,index,axis=1),index,None,tracking_timestamp=index*.25)
                    result = item['result']
                    event_ids.append(result['inspection_event']['event_id'])
                    row['frame_seconds'].append(result['inspection_event']['analysis_seconds'])
                    json.dumps(result,allow_nan=False)
                if len(set(event_ids)) != 3:
                    raise AssertionError('Frame events are not unique')
                event = item['result']['inspection_event']
                event.update(source='synthetic_validation',mode='functional_check',profile_id=profile.profile_id)
                item['result']['original_filename'] = f'synthetic_{key}.png'
                saved = pipeline.save_live_frame(item)
                verify_saved_result(item,saved,run)
                row.update(status='PASS',checkpoint_sha256=before,
                           result_path=saved['result_path'],metrics=model.metrics(),
                           peak_allocated_gpu_gib=torch.cuda.max_memory_allocated()/1024**3 if torch.cuda.is_available() else None)
            except Exception as error:
                row.update(error=str(error),traceback=traceback.format_exc())
            finally:
                if before is not None:
                    try:
                        row['checkpoint_unchanged'] = sha256(checkpoint)==before
                        if not row['checkpoint_unchanged']:
                            row.update(status='FAIL',error='Checkpoint hash changed during verification')
                    except Exception as error:
                        row.update(status='FAIL',error=f'Checkpoint recheck failed: {error}')
                report['profiles'].append(row)
                for mode in ('image_upload','camera_snapshot','live_webcam','uploaded_video'):
                    report['manual_checks'].append(dict(profile=profile.display_name,mode=mode,status='PENDING'))
                print(f"{profile.display_name}: {row['status']}")
                if row.get('error'): print(f"  {row['error']}")
                report_path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
                model = item = saved = None
                gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
    finally:
        pipeline.OUTPUT_DIR = original_output_dir
    passed = sum(row['status']=='PASS' for row in report['profiles'])
    report['passed'] = passed
    report['total'] = len(report['profiles'])
    report['functional_status'] = 'PASS' if passed==report['total'] and report['total']==8 else 'FAIL'
    report['ui_validation_status'] = 'PENDING'
    report_path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(f"\nFunctional checks: {passed}/{report['total']} passed")
    print(f'Report: {report_path}')
    print('Camera controls, UI interactions and real-surface accuracy were not tested.')
    print('No training, dataset/test images, checkpoint changes or inspection-history writes requested.')
    return 0 if report['functional_status']=='PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
