"""Inventory saved evaluation evidence without running models or loading images.

Run from the project root: python -m inspection.evaluation_inventory
"""
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

METRIC_KEYS = {'macro_f1', 'micro_f1', 'map', 'map_50', 'map_75', 'mar_100',
               'macro_dice', 'macro_iou', 'image_auroc', 'image_average_precision',
               'pixel_auroc', 'dice', 'iou', 'f1', 'precision', 'recall'}


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def has_metrics(value):
    if not isinstance(value, dict):
        return False
    if METRIC_KEYS.intersection(value):
        return True
    return any(has_metrics(v) for v in value.values() if isinstance(v, dict))


def inspect_run(checkpoint):
    checkpoint = Path(checkpoint)
    record = {'checkpoint': str(checkpoint.resolve()), 'checkpoint_exists': checkpoint.is_file(),
              'checkpoint_sha256': digest(checkpoint) if checkpoint.is_file() else None,
              'settings': None, 'evidence_files': [], 'warnings': []}
    if not checkpoint.parent.is_dir():
        record['warnings'].append('Checkpoint directory is unavailable.')
        return record
    settings = checkpoint.parent/'settings.json'
    if settings.is_file():
        try:
            record['settings'] = json.loads(settings.read_text(encoding='utf-8-sig'))
        except Exception as error:
            record['warnings'].append(f'{settings.name}: {error}')
    for path in sorted(checkpoint.parent.rglob('*.json')):
        # Do not read large prediction arrays or training histories.
        name = path.name.lower()
        if name in {'settings.json', 'history.json', 'predictions.json'}:
            continue
        if not any(word in name for word in ('metric', 'summary', 'evaluation', 'result', 'calibration')):
            continue
        relative = path.relative_to(checkpoint.parent)
        if len(relative.parts) > 4:
            continue
        if path.stat().st_size > 1024 * 1024:
            record['warnings'].append(f'Skipped file larger than 1 MiB: {relative}')
            continue
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict):
                continue
            if not (has_metrics(data) or 'test_evaluated' in data or 'calibration' in name):
                continue
            split = str(data.get('split', data.get('evaluation_split', ''))).lower()
            test_named = any('test' in part.lower() for part in relative.parts)
            candidate = test_named or split == 'test' or data.get('test_evaluated') is True
            record['evidence_files'].append({
                'path': str(path.resolve()), 'relative_path': str(relative),
                'sha256': digest(path),
                'test_candidate': candidate,
                'candidate_reason': 'Test-labelled path or metadata' if candidate else 'No explicit test indication',
                'content': data,
            })
        except Exception as error:
            record['warnings'].append(f'{relative}: {error}')
    count = sum(x['test_candidate'] for x in record['evidence_files'])
    record['test_candidate_files'] = count
    record['review_status'] = ('TEST_EVIDENCE_TO_REVIEW' if count else 'NO_TEST_EVIDENCE_FOUND_IN_THIS_RUN')
    return record


def evaluation_entrypoints(project):
    entries = []
    for directory in ('engine', 'datasets', 'models'):
        for path in sorted((project/directory).glob('*.py')):
            try:
                tree = ast.parse(path.read_text(encoding='utf-8-sig'))
                functions = []
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                        term in node.name.lower() for term in ('eval', 'test', 'reproduc', 'loader', 'manifest')):
                        functions.append({'name': node.name, 'arguments': ast.unparse(node.args)})
                if functions:
                    entries.append({'module': f'{directory}.{path.stem}', 'functions': functions})
            except Exception as error:
                entries.append({'module': f'{directory}.{path.stem}', 'parse_error': str(error)})
    return entries


def main():
    import config
    from config import OUTPUT_DIR, CLASSIFIER_CHECKPOINT, SEGMENTATION_CHECKPOINT, SEVERSTAL_CHECKPOINT, GC10_CHECKPOINT
    from guidance.products import PRODUCT_PROFILES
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
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Read-only inventory of configured checkpoint runs; only a new inventory report is written. Test-labelled files are candidates, not verified final evaluations. Missing evidence here does not prove that testing never occurred.',
        'models_run': False, 'dataset_images_loaded': False, 'test_images_loaded': False,
        'profiles': [],
        'evaluation_entrypoints': evaluation_entrypoints(Path(config.__file__).resolve().parent),
    }
    for profile in PRODUCT_PROFILES.values():
        record = inspect_run(checkpoints[profile.model_key])
        record.update(profile_id=profile.profile_id, profile_name=profile.display_name, model_key=profile.model_key)
        report['profiles'].append(record)
        print(f"{profile.display_name}: {record.get('review_status', 'CHECKPOINT_DIRECTORY_MISSING')}")
        for evidence in record['evidence_files']:
            if evidence['test_candidate']:
                print(f"  Test candidate: {evidence['relative_path']}")
        for warning in record['warnings']:
            print(f'  Warning: {warning}')
    destination = OUTPUT_DIR/'week3_validation'/f"evaluation_inventory_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    destination.mkdir(parents=True, exist_ok=False)
    path = destination/'evaluation_inventory.json'
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'\nInventory: {path}')
    print('No models or datasets were loaded. No test evaluation was performed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
