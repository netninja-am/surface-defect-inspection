"""Bounded, sampled NEU video inspection; no video accuracy claims."""
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
from config import OUTPUT_DIR
from inspection.pipeline import make_inspector, save_live_frame


def inspect_video(video_path, checkpoint, *, model_key="neu_retinanet", original_filename=None, progress=None):
    """Inspect up to 60 seconds at approximately two samples per second.

    Frame-index / nominal FPS timestamps are estimates for variable-rate clips.
    All decoded frames are traversed sequentially; only selected frames infer.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("Cannot open video. Try exporting an MP4 with H.264 video.")
    run = OUTPUT_DIR / 'video_inspections' / f"surface_video_{uuid4().hex}"
    started = time.perf_counter()
    results = []
    decoded = 0
    reason = 'duration_limit'
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or not 1 <= fps <= 240:
            raise ValueError("Video frame-rate metadata is missing or unsupported (expected 1–240 FPS). Re-export at a constant frame rate.")
        expected = int(count) if math.isfinite(count) and count > 0 else None
        stride = max(1, math.ceil(fps / 2))
        frame_limit = math.ceil(60 * fps)
        video_sha = hashlib.sha256(video_path.read_bytes()).hexdigest()
        model = None
        run.mkdir(parents=True, exist_ok=False)
        while decoded < frame_limit:
            ok, frame = capture.read()
            if not ok or frame is None:
                reason = 'end_of_stream_or_decode_failure'
                if expected is not None and decoded >= expected:
                    reason = 'metadata_frame_count_reached'
                break
            frame_index = decoded
            decoded += 1
            if frame_index % stride:
                continue
            if frame.shape[0] * frame.shape[1] > 4096 * 2160:
                raise ValueError("Video frame exceeds the supported pixel limit. Export at 1080p or lower.")
            if model is None:
                model = make_inspector(checkpoint, model_key)
            timestamp = frame_index / fps
            item = model.inspect(frame, frame_index, None, tracking_timestamp=timestamp)
            result = item['result']
            result['original_filename'] = f"{Path(original_filename or video_path.name).stem}_frame_{frame_index:06d}.png"
            result['video'] = dict(original_filename=original_filename or video_path.name,
                sha256=video_sha, input_path=str(video_path.resolve()), frame_index=frame_index,
                timestamp_seconds=timestamp, timestamp_basis='frame_index / nominal_fps', nominal_fps=fps)
            event = result['inspection_event']
            event.update(source='video', mode='uploaded_video_sample', video_frame_index=frame_index,
                         video_timestamp_seconds=timestamp)
            event.pop('camera_index',None)
            event.pop('camera_sequence',None)
            if 'tracking' in result:
                result['tracking']['time_basis'] = 'video frame_index / nominal_fps'
                result['tracking']['scope'] = 'Tracks connect sampled same-class boxes; IDs are not unique physical defect counts. Variable-frame-rate timestamps are approximate.'
            result = save_live_frame(item)
            results.append(result)
            if progress:
                progress(len(results), timestamp)
        if not results:
            raise ValueError("No readable video frames were found.")
        if decoded >= frame_limit and expected is not None and expected <= decoded:
            reason = 'metadata_frame_count_reached'
        summary = dict(dataset=results[0]['dataset'], model_key=model_key, task='sampled_video_inspection',
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            video_filename=original_filename or video_path.name, video_sha256=video_sha,
            checkpoint_sha256=results[0]['checkpoint_sha256'], threshold=results[0]['threshold'],
            nominal_fps=fps, metadata_frames=expected, decoded_frames=decoded,
            sample_stride_frames=stride, effective_sampling_fps=fps/stride,
            duration_limit_seconds=60, stop_reason=reason, sampled_frames=len(results),
            sampled_frames_with_findings=sum(bool(r.get('predicted_labels')) for r in results),
            sampled_frames_with_quality_warnings=sum(bool(r['frame_quality']['warnings']) for r in results),
            wall_seconds=time.perf_counter()-started,
            recent_processing_metrics=model.metrics(),
            scope_note='Only sampled frames were inspected, up to the first 60 seconds. Brief defects between samples may be missed. No defect accuracy, physical defect count, or complete-video clearance is established.',
            results=[r['result_path'] for r in results])
        path = run / 'summary.json'
        path.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
        return dict(summary=summary, summary_path=str(path.resolve()), results=results)
    finally:
        capture.release()
