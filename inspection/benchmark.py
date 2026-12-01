"""Benchmark frame inspection on synthetic input; run python -m inspection.benchmark."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checkpoint_paths():
    from config import OUTPUT_DIR, CLASSIFIER_CHECKPOINT, SEGMENTATION_CHECKPOINT, SEVERSTAL_CHECKPOINT, GC10_CHECKPOINT
    root = Path(OUTPUT_DIR) / 'checkpoints'
    return {
        'neu_resnet18': CLASSIFIER_CHECKPOINT,
        'kolektor_unet': SEGMENTATION_CHECKPOINT,
        'severstal_resnet18': SEVERSTAL_CHECKPOINT,
        'gc10_fasterrcnn_mobilenet': GC10_CHECKPOINT,
        'neu_retinanet': root / 'neu_retinanet_20261112_054656_543490/best_model.pt',
        'severstal_unet': root / 'severstal_unet_20261105_115456_711689/best_model.pt',
        'mvtec_tile_patch_memory': root / 'mvtec_tile_patch_memory_20261107_132355_288043/model.pt',
        'mvtec_carpet_patch_memory': root / 'mvtec_carpet_patch_memory_20261107_070712_734764/model.pt',
    }


def worker(key, output):
    import numpy as np
    import torch
    import torchvision
    from guidance.products import PRODUCT_PROFILES
    from inspection.pipeline import make_inspector

    profile = next(p for p in PRODUCT_PROFILES.values() if p.model_key == key)
    checkpoint = Path(checkpoint_paths()[key])
    row = {'name': profile.display_name, 'model_key': key, 'status': 'FAIL'}
    before = None
    try:
        before = digest(checkpoint)
        cuda = torch.cuda.is_available()
        row.update(device='cuda' if cuda else 'cpu',
                   gpu=torch.cuda.get_device_name(0) if cuda else None,
                   python=platform.python_version(), torch=str(torch.__version__),
                   torchvision=str(torchvision.__version__), checkpoint_sha256=before,
                   warmup_frames=5, measured_frames=30, input_shape_hwc=[480, 640, 3])
        def sync():
            if cuda:
                torch.cuda.synchronize()
        if cuda:
            torch.cuda.init()
            sync()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        inspector = make_inspector(checkpoint, key)
        sync()
        row['model_load_seconds'] = time.perf_counter() - start
        row['load_peak_allocated_gpu_gib'] = torch.cuda.max_memory_allocated()/1024**3 if cuda else None
        row['model_resident_gpu_gib'] = torch.cuda.memory_allocated()/1024**3 if cuda else None
        row['cudnn_benchmark'] = torch.backends.cudnn.benchmark
        row['cudnn_deterministic'] = torch.backends.cudnn.deterministic
        row['cuda_matmul_tf32'] = torch.backends.cuda.matmul.allow_tf32
        yy, xx = np.indices((480, 640))
        base = np.stack((xx % 256, yy % 256, (xx + yy) % 256), axis=-1).astype(np.uint8)
        frames = [np.ascontiguousarray(np.roll(base, i * 3, axis=1)) for i in range(8)]
        for i in range(5):
            item = inspector.inspect(frames[i % 8], i, None, tracking_timestamp=i/30)
            sync()
            del item
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        elapsed = []
        for i in range(30):
            sync()
            start = time.perf_counter()
            item = inspector.inspect(frames[i % 8], i + 5, None, tracking_timestamp=(i+5)/30)
            sync()
            elapsed.append(time.perf_counter() - start)
            del item
            if (i + 1) % 10 == 0:
                print(f'  {profile.display_name}: {i+1}/30 timed frames', flush=True)
        ms = np.asarray(elapsed) * 1000
        row.update(status='PASS', frame_seconds=elapsed,
                   median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                   mean_ms=float(np.mean(ms)), min_ms=float(ms.min()), max_ms=float(ms.max()),
                   processing_fps=len(elapsed)/sum(elapsed),
                   steady_peak_allocated_gpu_gib=torch.cuda.max_memory_allocated()/1024**3 if cuda else None,
                   steady_peak_reserved_gpu_gib=torch.cuda.max_memory_reserved()/1024**3 if cuda else None)
    except Exception as error:
        row.update(error=str(error), traceback=traceback.format_exc())
    finally:
        if before is not None:
            try:
                row['checkpoint_unchanged'] = digest(checkpoint) == before
                if not row['checkpoint_unchanged']:
                    row.update(status='FAIL', error='Checkpoint hash changed.')
            except Exception as error:
                row.update(status='FAIL', error=f'Checkpoint recheck failed: {error}')
        Path(output).write_text(json.dumps(row, indent=2, allow_nan=False), encoding='utf-8')
    return 0 if row['status'] == 'PASS' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        if args.output is None:
            parser.error('--worker requires --output')
        return worker(args.worker, args.output)

    from config import OUTPUT_DIR
    from guidance.products import PRODUCT_PROFILES
    run = Path(OUTPUT_DIR) / 'week3_validation' / f"benchmark_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': 'Fresh process per profile. Five warm-up and 30 measured frames. Synthetic 480x640 BGR input. Existing frame adapters and thresholds unchanged. CUDA synchronized at timing boundaries.',
        'timing_scope': 'inspect() wall time: preprocessing, transfers, inference, quality checks, tracking where supported, and overlay/result construction. Excludes disk saving, capture, decoding, browser/network and display.',
        'load_scope': 'Inspector construction after Python imports and CUDA initialization; includes checkpoint reading and model setup. OS disk caches may be warm. Not cold application startup.',
        'rate_scope': 'processing_fps = measured frame count / sum of synchronized inspect times. Not observed webcam FPS.',
        'memory_scope': 'PyTorch allocated/reserved GPU memory in the worker; not total device usage. Steady peaks include resident model memory; reserved memory can retain warm-up allocations.',
        'limitations': 'Synthetic inputs do not establish real-surface accuracy or representative real-camera speed. Output complexity can affect latency. Severstal uses the existing camera crop/resize adapter. p95 from 30 samples is descriptive.',
        'dataset_images_loaded': False, 'history_written': False, 'profiles': [],
    }
    print('Close the Streamlit app and other GPU workloads for comparable results.')
    for profile in PRODUCT_PROFILES.values():
        path = run / f'{profile.model_key}.json'
        print(f'\nBenchmarking {profile.display_name}', flush=True)
        result = subprocess.run([sys.executable, '-m', 'inspection.benchmark',
                                 '--worker', profile.model_key, '--output', str(path.resolve())])
        if path.is_file():
            row = json.loads(path.read_text(encoding='utf-8'))
        else:
            row = {'name': profile.display_name, 'model_key': profile.model_key,
                   'status': 'FAIL', 'error': f'Worker exited {result.returncode} without a report.'}
        if result.returncode != 0:
            row['status'] = 'FAIL'
        report['profiles'].append(row)
        (run/'benchmark_report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        if row['status'] == 'PASS':
            print(f"  Median: {row['median_ms']:.2f} ms | p95: {row['p95_ms']:.2f} ms | Processing rate: {row['processing_fps']:.2f} FPS")
        else:
            print(f"  FAILED: {row.get('error', 'Worker failed')}")
    report['passed'] = sum(r['status'] == 'PASS' for r in report['profiles'])
    report['total'] = len(report['profiles'])
    (run/'benchmark_report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    columns = ['name', 'status', 'model_load_seconds', 'median_ms', 'p95_ms', 'processing_fps',
               'load_peak_allocated_gpu_gib', 'steady_peak_allocated_gpu_gib', 'steady_peak_reserved_gpu_gib']
    with (run/'benchmark_summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(report['profiles'])
    print(f"\nCompleted: {report['passed']}/{report['total']} profiles")
    print(f"Report: {run/'benchmark_report.json'}")
    return 0 if report['passed'] == report['total'] == 8 else 1


if __name__ == '__main__':
    raise SystemExit(main())
