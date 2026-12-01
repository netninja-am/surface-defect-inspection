"""Product selection, image/video/live controls, findings, guidance and history screens.

Image inspection with classification, segmentation, detection and history.
"""

import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import streamlit as st

from config import (
    CLASSIFIER_CHECKPOINT,
    SEGMENTATION_CHECKPOINT,
    SEVERSTAL_CHECKPOINT,
    GC10_CHECKPOINT,
    OUTPUT_DIR,
)

from engine.predict import (
    predict_image,
    predict_kolektor_image,
    predict_severstal_image,
    predict_gc10_image,
    predict_neu_detection_image,
    predict_mvtec_patch_memory_image,
    predict_severstal_segmentation_image,
)

from guidance.products import PRODUCT_PROFILES, get_product_profile
from guidance.decisions import show_guidance
from reporting.reports import show_pdf_download

from reporting.history import (
    save_inspection,
    list_inspections,
    get_inspection,
)


def apply_style():
    st.markdown(
        """
        <style>
        .surface-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 20px;
            padding: 12px 0 24px;
            border-bottom: 1px solid #d8d8d8;
            margin-bottom: 34px;
        }

        .surface-brand {
            font-family: Georgia, "Times New Roman", serif;
            font-size: clamp(48px, 7vw, 76px);
            font-weight: 400;
            letter-spacing: -5px;
            line-height: 1;
        }

        .surface-label {
            font-family: Arial, sans-serif;
            font-size: 11px;
            letter-spacing: 2px;
            color: #666666;
        }

        .surface-title {
            font-family: Georgia, "Times New Roman", serif;
            font-size: clamp(34px, 5vw, 48px);
            font-weight: 400;
            letter-spacing: -1.5px;
            margin-bottom: 8px;
        }

        .surface-description {
            font-size: 14px;
            color: #666666;
            margin-bottom: 32px;
        }

        .surface-section {
            font-size: 11px;
            letter-spacing: 2px;
            margin-bottom: 16px;
        }

        .surface-placeholder {
            min-height: 340px;
            background: #f3f3f1;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #666666;
            font-size: 12px;
            letter-spacing: 1px;
            text-align: center;
            padding: 24px;
        }

        .surface-footer {
            border-top: 1px solid #d8d8d8;
            margin-top: 40px;
            padding-top: 18px;
            color: #666666;
            font-size: 10px;
            letter-spacing: 1.5px;
        }

        div.stButton > button,
        div.stDownloadButton > button {
            border-radius: 0;
            min-height: 46px;
            font-size: 12px;
            letter-spacing: 1px;
        }

        div.stButton > button[kind="primary"] {
            background-color: #171717;
            border-color: #171717;
            color: #ffffff;
        }

        div.stButton > button[kind="primary"]:hover {
            background-color: #333333;
            border-color: #333333;
            color: #ffffff;
        }

        @media (max-width: 600px) {
            .surface-placeholder {
                min-height: 220px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def stop_live_camera():
    camera = st.session_state.pop("neu_live_camera", None)
    if camera is not None:
        camera.close()
    st.session_state["neu_live_running"] = False


def show_frame_findings(result):
    kind = result.get("inspection_kind", "detection")
    if kind == "detection":
        detections = result.get("detections", [])
        persistent = sum(d.get("track_status") == "persistent" for d in detections)
        st.write(
            f"Detected regions: **{len(detections)}** · Threshold: **{result['threshold']:.2f}**"
        )
        st.caption(
            f"Persistent detections: {persistent}. Persistence does not confirm a defect."
        )
    elif kind == "classification":
        labels = result.get("predicted_labels", [])
        st.write(
            "Predicted labels: "
            + (
                ", ".join(str(x).replace("_", " ") for x in labels)
                or "none above threshold"
            )
        )
        scores = result["scores"]
        rows = (
            scores
            if isinstance(scores, list)
            else [{"class": k, "score": v} for k, v in scores.items()]
        )
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "Image-level classification does not locate defects or create tracks."
        )
    elif kind == "anomaly":
        st.write(f"**{result['status']}**")
        st.caption(
            f"Anomaly score: {result['anomaly_score']:.5f} · threshold: {result['threshold']:.5f}. Heatmaps show relative feature distance, not defect masks."
        )
    else:
        fraction = result.get(
            "predicted_union_image_fraction",
            result.get("predicted_image_fraction_at_model_resolution", 0),
        )
        st.metric("Predicted image coverage", f"{fraction:.2%}")
        if result.get("per_class"):
            st.dataframe(result["per_class"], hide_index=True, width="stretch")
        st.caption(
            "Mask coverage is not physical damage severity. Segmentation regions are not tracked."
        )
    show_guidance(result)


def show_saved_frame(result, prefix):
    kind = result.get("inspection_kind", "detection")
    if kind == "detection":
        show_gc10_result(result, prefix)
    elif kind == "anomaly":
        show_capture_quality(result)
        show_mvtec_result(result, prefix)
    elif result.get("model_key") == "severstal_unet":
        show_capture_quality(result)
        show_severstal_segmentation_result(result, prefix)
    else:
        show_capture_quality(result)
        overlay = Path(result["overlay_path"])
        if overlay.is_file():
            st.image(str(overlay), width="stretch")
            st.download_button(
                "DOWNLOAD FRAME OVERLAY",
                data=overlay.read_bytes(),
                file_name="frame_overlay.png",
                mime="image/png",
                key=f"{prefix}_overlay",
            )
        show_frame_findings(result)
        if result.get("outputs", {}).get("original_size_mask"):
            mask = Path(result["outputs"]["original_size_mask"])
            st.download_button(
                "DOWNLOAD MASK",
                data=mask.read_bytes(),
                file_name="frame_mask.png",
                mime="image/png",
                key=f"{prefix}_mask",
            )


def show_video_panel(checkpoint, profile):
    from inspection.video import inspect_video

    st.caption(
        "Inspect approximately two frames per second, up to the first 60 seconds. Sampled images and results are saved locally; only selected frames are added to inspection history."
    )
    uploaded = st.file_uploader(
        "Choose a surface video",
        type=["mp4", "avi", "mov", "mkv"],
        key="neu_video_upload",
    )
    if uploaded is None:
        st.session_state.pop("neu_video_result", None)
        return
    data = uploaded.getvalue()
    if not data or len(data) > 100 * 1024 * 1024:
        st.error("Choose a non-empty video of at most 100 MB.")
        return
    stat = checkpoint.stat()
    key = (
        profile.model_key,
        hashlib.sha256(data).hexdigest(),
        uploaded.name,
        str(checkpoint),
        stat.st_size,
        stat.st_mtime_ns,
    )
    stored = st.session_state.get("neu_video_result")
    if stored and stored["key"] != key:
        st.session_state.pop("neu_video_result", None)
        stored = None
    if st.button(
        "ANALYZE VIDEO",
        type="primary",
        disabled=stored is not None,
        key="neu_video_analyze",
    ):
        progress_bar = st.progress(0.0, text="Preparing video...")
        try:
            upload_dir = OUTPUT_DIR / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            path = upload_dir / f"{uuid4().hex}{Path(uploaded.name).suffix.lower()}"
            path.write_bytes(data)

            def progress(count, timestamp):
                progress_bar.progress(
                    min(timestamp / 60, 0.99),
                    text=f"Inspected {count} samples · video time {timestamp:.1f} s",
                )

            with st.spinner("Inspecting sampled video frames..."):
                output = inspect_video(
                    path,
                    checkpoint,
                    model_key=profile.model_key,
                    original_filename=uploaded.name,
                    progress=progress,
                )
            stored = {"key": key, "output": output}
            st.session_state["neu_video_result"] = stored
            progress_bar.progress(1.0, text="Video inspection finished.")
        except Exception as error:
            st.error(f"Video inspection failed: {error}")
            st.caption(
                "Any completed sample files remain in outputs/predictions. No video frame was automatically added to history."
            )
            return
    if stored is None:
        return
    output = stored["output"]
    summary = output["summary"]
    st.write(
        f"**{summary['sampled_frames']} sampled frames inspected** · {summary['sampled_frames_with_findings']} with predicted findings"
    )
    st.caption(summary["scope_note"])
    st.caption(
        f"Stopped: {summary['stop_reason'].replace('_', ' ')}. Nominal video rate: {summary['nominal_fps']:.2f} FPS; sampling: {summary['effective_sampling_fps']:.2f} frames/s."
    )
    results = output["results"]
    index = st.selectbox(
        "Review sampled frame",
        options=list(range(len(results))),
        format_func=lambda i: f"{results[i]['video']['timestamp_seconds']:.2f} s | frame {results[i]['video']['frame_index']} | {len(results[i].get('predicted_labels', []))} predicted labels",
        key="neu_video_review_" + results[0]["inspection_event"]["session_id"],
    )
    result = results[index]
    image_column, results_column = st.columns([1.3, 1], gap="large")
    with image_column:
        show_saved_frame(result, "video_review")
    with results_column:
        st.caption(
            "Results follow the selected surface model. Box tracking applies to detection profiles only."
        )
        st.download_button(
            "DOWNLOAD VIDEO SUMMARY",
            data=json.dumps(summary, indent=2),
            file_name="video_summary.json",
            mime="application/json",
            key="neu_video_summary",
        )
        st.download_button(
            "DOWNLOAD FRAME RESULT",
            data=json.dumps(result, indent=2),
            file_name="video_frame_result.json",
            mime="application/json",
            key="neu_video_frame_json",
        )
        show_pdf_download(result, profile, key="video_selected")
        saved = st.session_state.setdefault("neu_video_saved_events", set())
        event_id = result["inspection_event"]["event_id"]
        if st.button(
            "ADD FRAME TO HISTORY", disabled=event_id in saved, key="neu_video_save"
        ):
            saved.add(event_id)
            try:
                inspection_id = save_inspection(
                    result=result,
                    profile=asdict(profile),
                    elapsed_seconds=result["inspection_event"]["analysis_seconds"],
                )
                st.success(f"Saved inspection {inspection_id}.")
            except Exception as error:
                st.error(
                    f"History save could not be confirmed: {error}. Check history before submitting another event."
                )
        with st.expander("Video run details"):
            st.json(summary)


def show_live_panel(checkpoint, profile):
    from inspection.camera import LatestCamera
    from inspection.pipeline import make_inspector, save_live_frame

    st.caption(
        "Local webcam on the computer running Streamlit. Close other camera apps first. Camera predictions are experimental."
    )
    if profile.model_key == "severstal_unet":
        st.info(
            "Centre-strip view: only the centre crop resized to 1600 × 256 is inspected. Surrounding regions are excluded. This camera protocol has not been accuracy-validated."
        )
    running = st.session_state.get("neu_live_running", False)
    camera_index = int(
        st.number_input(
            "Camera index",
            min_value=0,
            max_value=5,
            value=0,
            step=1,
            disabled=running,
            key="neu_camera_index",
        )
    )
    start_col, freeze_col, stop_col = st.columns(3)
    with start_col:
        if st.button("START / RESUME", disabled=running, key="neu_live_start"):
            try:
                if "neu_live_model" not in st.session_state:
                    with st.spinner("Loading the trained detector..."):
                        st.session_state["neu_live_model"] = make_inspector(
                            checkpoint, profile.model_key
                        )
                model = st.session_state["neu_live_model"]
                model.measurements.reset()
                model.tracker.reset()
                st.session_state["neu_live_camera"] = LatestCamera(camera_index)
                st.session_state["neu_live_running"] = True
                st.session_state.pop("neu_live_sequence", None)
                st.session_state.pop("neu_live_item", None)
                st.session_state.pop("neu_live_notice", None)
                st.rerun()
            except Exception as error:
                stop_live_camera()
                st.error(f"Could not start camera: {error}")
    with freeze_col:
        if st.button("FREEZE FRAME", disabled=not running, key="neu_live_freeze"):
            stop_live_camera()
            st.rerun()
    with stop_col:
        if st.button("STOP / UNLOAD", key="neu_live_stop"):
            stop_live_camera()
            st.session_state.pop("neu_live_model", None)
            st.rerun()

    running = st.session_state.get("neu_live_running", False)
    item = st.session_state.get("neu_live_item")
    saved = st.session_state.setdefault("neu_live_saved_events", set())
    event_id = item["result"]["inspection_event"]["event_id"] if item else None
    if st.button(
        "SAVE FROZEN INSPECTION",
        disabled=running or item is None or event_id in saved,
        key="neu_live_save",
    ):
        try:
            result = save_live_frame(item)
            # One submission per event in this session, including ambiguous history errors.
            saved.add(event_id)
            history_id = save_inspection(
                result=result,
                profile=asdict(profile),
                elapsed_seconds=result["inspection_event"]["analysis_seconds"],
            )
            st.session_state["neu_live_notice"] = f"Saved inspection {history_id}."
        except Exception as error:
            st.session_state["neu_live_notice"] = (
                f"Save incomplete: {error}. Check history before saving another inspection."
            )
    if st.session_state.get("neu_live_notice"):
        st.info(st.session_state["neu_live_notice"])
    st.caption(
        "Freeze a frame before saving. Preview frames are kept in memory; only selected inspections are written to disk. Press Stop before closing the app."
    )

    @st.fragment(run_every=0.25 if running else None)
    def preview():
        image_column, results_column = st.columns([1.3, 1], gap="large")
        try:
            if st.session_state.get("neu_live_running"):
                latest = st.session_state["neu_live_camera"].latest()
                if latest is not None:
                    sequence, captured_at, frame = latest
                    if sequence != st.session_state.get("neu_live_sequence"):
                        model = st.session_state["neu_live_model"]
                        item = model.inspect(frame, sequence, camera_index)
                        item["result"]["inspection_event"][
                            "camera_read_to_result_seconds"
                        ] = (time.monotonic() - captured_at)
                        st.session_state["neu_live_item"] = item
                        st.session_state["neu_live_sequence"] = sequence
            item = st.session_state.get("neu_live_item")
            if item:
                with image_column:
                    st.image(
                        cv2.cvtColor(item["overlay"], cv2.COLOR_BGR2RGB),
                        width="stretch",
                        caption=(
                            "Live predictions"
                            if st.session_state.get("neu_live_running")
                            else "Frozen frame"
                        ),
                    )
                with results_column:
                    result = item["result"]
                    show_capture_quality(result)
                    event = result["inspection_event"]
                    show_frame_findings(result)
                    st.caption(
                        f"Frame processing: {event['analysis_seconds']*1000:.1f} ms"
                        + (" (first-frame warm-up)" if event["warmup_frame"] else "")
                    )
                    model = st.session_state.get("neu_live_model")
                    if model:
                        metrics = model.metrics()
                        if metrics["samples"]:
                            st.caption(
                                f"Recent {metrics['samples']} processed frames: median {metrics['median_ms']:.1f} ms · p95 {metrics['p95_ms']:.1f} ms"
                            )
                        if metrics["processed_fps"] is not None:
                            st.caption(
                                f"Observed processing rate: {metrics['processed_fps']:.2f} frames/s"
                            )
                    st.caption(
                        "Timing excludes camera capture, model loading, saving and browser display. Update rate includes scheduling; it is not the camera frame rate."
                    )
                    if (
                        not st.session_state.get("neu_live_running")
                        and "detections" in result
                    ):
                        st.dataframe(
                            result.get("detections", []),
                            hide_index=True,
                            width="stretch",
                        )
                    if not st.session_state.get("neu_live_running"):
                        show_pdf_download(
                            result,
                            profile,
                            key="live_frozen",
                            frame=item["frame"],
                            overlay=item["overlay"],
                        )
                    else:
                        st.caption("Freeze the frame to prepare an inspection PDF.")
            else:
                with image_column:
                    st.markdown(
                        '<div class="surface-placeholder">YOUR CAMERA PREVIEW WILL APPEAR HERE</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Waiting for the camera..."
                        if st.session_state.get("neu_live_running")
                        else "Press Start to open the webcam."
                    )
        except Exception as error:
            stop_live_camera()
            st.error(f"Live preview stopped: {error}")
            st.caption("Use Start / Resume to try again.")

    preview()


def clear_result():
    st.session_state.pop("surface_result", None)
    stop_live_camera()
    st.session_state.pop("neu_live_model", None)
    st.session_state.pop("neu_live_item", None)
    st.session_state.pop("neu_live_notice", None)


def show_capture_quality(result):
    if result.get("input_adaptation"):
        crop = result["input_adaptation"]
        st.caption(
            f"Inspected centre crop: {crop['crop_xyxy']} from input {crop['original_height_width']}. Resized to 1600 × 256."
        )
    quality = result.get("frame_quality")
    if not quality:
        return
    if quality["warnings"]:
        st.warning(
            "Capture advice: "
            + " ".join(item["message"] for item in quality["warnings"])
        )
    else:
        st.caption(
            "No capture-quality warning triggered. This does not verify prediction accuracy."
        )
    with st.expander("Capture quality details"):
        st.caption(
            "Advisory checks with provisional thresholds. Smooth surfaces may trigger low-sharpness warnings even when focused."
        )
        st.json(quality)


def show_gc10_result(result, widget_prefix):
    """Render NEU-DET or GC10-DET results using their shared detection schema."""
    show_capture_quality(result)
    detections = result.get("detections", [])
    st.write(f"**Detected regions: {len(detections)}**")
    st.caption(f"Display threshold: {result['threshold']:.2f}")

    overlay_value = result.get("overlay_path")
    overlay_path = Path(overlay_value) if overlay_value else None
    if overlay_path is not None and overlay_path.is_file():
        st.image(
            str(overlay_path),
            caption="Predicted bounding boxes",
            width="stretch",
        )
        st.download_button(
            label="DOWNLOAD BOX OVERLAY",
            data=overlay_path.read_bytes(),
            file_name=(
                "neu_detection_overlay.png"
                if result.get("dataset") == "NEU-DET"
                else "gc10_detection_overlay.png"
            ),
            mime="image/png",
            key=f"{widget_prefix}_overlay",
        )
    else:
        st.caption("Overlay file unavailable; saved detections remain accessible.")

    if detections:
        rows = []
        for item in detections:
            x1, y1, x2, y2 = item["box_xyxy"]
            rows.append(
                {
                    "Defect": item["class_name"].replace("_", " "),
                    **(
                        {
                            "Track ID": item["track_id"],
                            "Track status": item["track_status"],
                        }
                        if "track_id" in item
                        else {}
                    ),
                    "Score": float(item["score"]),
                    "Left": round(x1, 1),
                    "Top": round(y1, 1),
                    "Right": round(x2, 1),
                    "Bottom": round(y2, 1),
                }
            )
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            column_config={
                "Score": st.column_config.NumberColumn("Model score", format="%.4f"),
            },
        )
    else:
        st.write("No detections exceeded the display threshold.")
        st.caption("This does not establish a defect-free surface.")

    st.caption(
        "Box coordinates refer to the original image in pixels. "
        "Scores are not calibrated probabilities; boxes do not measure "
        "physical damage area or severity."
    )
    show_guidance(result)


def show_severstal_segmentation_result(result, widget_prefix):
    st.write("**Predicted defect regions**")
    st.caption(
        "Class 1: red · Class 2: green · Class 3: blue · Class 4: yellow. Overlapping colours are blended."
    )
    overlay = Path(result["outputs"]["overlay"])
    if overlay.is_file():
        st.image(
            str(overlay),
            caption="Predicted masks at the original image resolution.",
            width="stretch",
        )
    else:
        st.caption("Saved overlay is unavailable; numerical results remain accessible.")
    st.write(f"Pixel threshold: **{result['threshold']:.2f}**")
    st.metric(
        "Predicted image coverage (union)",
        f"{result['predicted_union_image_fraction']:.2%}",
    )
    st.dataframe(
        [
            {
                "Class": f"Class {row['class_id']}",
                "Predicted pixels": row["predicted_pixels"],
                "Image coverage": f"{row['predicted_image_fraction']:.2%}",
            }
            for row in result["per_class"]
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption("Classes can overlap. Union coverage counts each pixel once.")
    for name, label in [
        ("overlay", "DOWNLOAD OVERLAY"),
        ("union_mask", "DOWNLOAD COMBINED MASK"),
        *[
            (f"class_{c}_mask", f"DOWNLOAD CLASS {c} MASK")
            for c in result["class_order"]
        ],
        ("arrays", "DOWNLOAD SCORES AND MASKS"),
    ]:
        path = Path(result["outputs"][name])
        if path.is_file():
            st.download_button(
                label,
                data=path.read_bytes(),
                file_name=path.name,
                mime="application/octet-stream" if name == "arrays" else "image/png",
                key=f"{widget_prefix}_{name}",
            )
    st.caption(result["scope_note"])
    show_guidance(result, "severstal_unet")


def show_mvtec_result(result, widget_prefix):
    st.write(f"**{result['status']}**")
    st.write(
        f"Anomaly score: **{result['anomaly_score']:.5f}** · Threshold: **{result['threshold']:.5f}**"
    )
    st.caption(
        "Higher scores mean greater difference from normal training patches; scores are not probabilities."
    )
    path = Path(result["outputs"]["overlay"])
    if path.is_file():
        st.image(
            str(path),
            caption="Relative anomaly heatmap — brighter colors indicate larger feature distances.",
            width="stretch",
        )
    else:
        st.caption("Saved overlay is unavailable; numerical results remain accessible.")
    scale = result["heatmap_scale"]
    st.caption(
        f"Fixed heatmap scale: {scale['minimum']:.2f} to {scale['maximum']:.2f}; values above the maximum are clipped for display."
    )
    for name, label, mime in (
        ("overlay", "DOWNLOAD OVERLAY", "image/png"),
        ("heatmap", "DOWNLOAD HEATMAP", "image/png"),
        ("native_anomaly_map", "DOWNLOAD RAW MAP", "application/octet-stream"),
    ):
        item = Path(result["outputs"][name])
        if item.is_file():
            st.download_button(
                label,
                data=item.read_bytes(),
                file_name=item.name,
                mime=mime,
                key=f"{widget_prefix}_{name}",
            )
    st.caption(result["scope_note"])
    show_guidance(result)


def show_inspection_history():
    with st.expander("Inspection history", expanded=False):
        try:
            entries = list_inspections(limit=100)
        except Exception as error:
            st.error(f"Could not read inspection history: {error}")
            return

        if not entries:
            st.caption(
                "Completed inspections will appear here after you analyze "
                "an image. Earlier prediction files are not imported automatically."
            )
            return

        st.caption("Showing up to 100 recent inspections. Times are UTC.")

        entry_lookup = {entry["inspection_id"]: entry for entry in entries}

        # Reset the history selection if it falls outside the displayed list.
        selection_key = "history_selected_inspection"
        if st.session_state.get(selection_key) not in entry_lookup:
            st.session_state.pop(selection_key, None)

        selected_id = st.selectbox(
            "Saved inspection",
            options=list(entry_lookup),
            format_func=lambda inspection_id: (
                f"{entry_lookup[inspection_id]['saved_at_utc'][:19]}"
                " UTC | "
                f"{entry_lookup[inspection_id]['profile_name']} | "
                f"{entry_lookup[inspection_id]['original_filename']} | "
                f"{inspection_id[:8]}"
            ),
            key=selection_key,
        )

        try:
            inspection = get_inspection(selected_id)
        except Exception as error:
            st.error(f"Could not open inspection: {error}")
            return

        result = inspection["result"]
        event = result.get("inspection_event")
        if event:
            st.caption(
                f"Source: {event['mode'].replace('_', ' ')} · Event: {event['event_id'][:8]}"
            )
        profile = inspection["profile"]

        st.write(f"**{profile['display_name']}**")
        st.caption(
            f"File: {inspection['original_filename']} · "
            f"Analysis time: {inspection['elapsed_seconds']:.2f} s"
        )

        if result.get("inspection_kind"):
            show_saved_frame(result, f"history_frame_{selected_id}")
        elif profile["model_key"] == "severstal_unet":
            show_capture_quality(result)
            show_severstal_segmentation_result(
                result, f"history_severstal_seg_{selected_id}"
            )
        elif profile["model_key"] in (
            "mvtec_carpet_patch_memory",
            "mvtec_tile_patch_memory",
        ):
            show_capture_quality(result)
            show_mvtec_result(result, f"history_mvtec_{selected_id}")
        elif profile["model_key"] == "neu_retinanet":
            show_gc10_result(result, f"history_neu_detection_{selected_id}")
        elif profile["model_key"] == "gc10_fasterrcnn_mobilenet":
            show_gc10_result(result, f"history_gc10_{selected_id}")
        elif profile["model_key"] == "kolektor_unet":
            show_capture_quality(result)
            fraction = result.get("predicted_image_fraction_at_model_resolution")
            if fraction is not None:
                st.write(f"Predicted image coverage: {fraction:.2%}")

            overlay = result.get("outputs", {}).get("overlay")
            if overlay and Path(overlay).is_file():
                st.image(
                    overlay,
                    caption="Saved predicted regions",
                    width="stretch",
                )
            else:
                st.caption(
                    "The overlay file is unavailable. "
                    "The saved numerical result is still accessible."
                )
        else:
            show_capture_quality(result)
            labels = result.get("predicted_labels", [])

            if profile["model_key"] == "severstal_resnet18":
                readable_labels = [f"Class {label}" for label in labels]
            else:
                readable_labels = [str(label).replace("_", " ") for label in labels]

            st.write(
                "Predicted labels: "
                + (
                    ", ".join(readable_labels)
                    if readable_labels
                    else "none above threshold"
                )
            )

        if not result.get("inspection_kind") and profile["model_key"] in (
            "neu_resnet18",
            "severstal_resnet18",
            "kolektor_unet",
        ):
            show_guidance(result, profile["model_key"])

        st.caption(
            "This is a saved prediction, not a new analysis or "
            "a product acceptance decision."
        )

        st.download_button(
            label="DOWNLOAD SAVED RESULT",
            data=json.dumps(result, indent=2),
            file_name=f"inspection_{selected_id[:8]}.json",
            mime="application/json",
            key=f"history_download_{selected_id}",
        )

        show_pdf_download(
            result,
            profile,
            key="history_selected",
            elapsed_seconds=inspection.get("elapsed_seconds"),
        )

        with st.expander("Saved result details"):
            st.json(result)


DATASET_CHOICES = {
    "NEU-DET": ("neu_resnet18", "neu_retinanet"),
    "Severstal": ("severstal_resnet18", "severstal_unet"),
    "GC10-DET": ("gc10_fasterrcnn_mobilenet",),
    "KolektorSDD2": ("kolektor_unet",),
    "MVTec AD — Tile": ("mvtec_tile_patch_memory",),
    "MVTec AD — Carpet": ("mvtec_carpet_patch_memory",),
}


def dataset_for_model(model_key):
    return next(name for name, models in DATASET_CHOICES.items() if model_key in models)


COMPATIBILITY_DOMAINS = {
    "neu_resnet18": "neu_det",
    "neu_retinanet": "neu_det",
    "severstal_resnet18": "severstal",
    "severstal_unet": "severstal",
    "mvtec_carpet_patch_memory": "carpet",
    "mvtec_tile_patch_memory": "tile",
}


@st.cache_resource(show_spinner=False)
def load_appearance_checker(calibration_path, checkpoint_path, artifact_signature):
    # The signature invalidates the Streamlit cache when either artifact changes.
    from inspection.compatibility import CompatibilityChecker

    return CompatibilityChecker(calibration_path, checkpoint_path)


def select_suggested_profile(profile_id):
    st.session_state["inspection_dataset"] = dataset_for_model(
        PRODUCT_PROFILES[profile_id].model_key
    )
    st.session_state["inspection_profile"] = profile_id
    clear_result()


def show_automatic_compatibility(image_bytes, profile, source):
    """Automatic advisory check; never mutate the chosen profile without a click."""
    if profile.model_key not in COMPATIBILITY_DOMAINS:
        st.caption("Automatic compatibility checking is not enabled for this dataset.")
        return
    st.markdown("**Automatic compatibility check**")
    run = (
        OUTPUT_DIR
        / "checkpoints"
        / "compatibility_four_domains_20261116_114904_96fcfa2b"
    )
    calibration = run / "calibration_20261116_120523_c92849b7" / "calibration.json"
    checkpoint = run / "best_model.pt"
    try:
        signature = tuple(
            (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
            for p in (calibration, checkpoint)
        )
        key = (hashlib.sha256(image_bytes).hexdigest(), signature)
        cached = st.session_state.get("surface_compatibility")
        if cached is None or cached["key"] != key:
            with st.spinner("Checking image appearance…"):
                checker = load_appearance_checker(
                    str(calibration), str(checkpoint), signature
                )
                outcome = checker.predict(image_bytes)
            cached = {"key": key, "outcome": outcome}
            st.session_state["surface_compatibility"] = cached
        outcome = cached["outcome"]
        decision = outcome["decision"]
    except Exception as error:
        st.warning(
            "Compatibility check unavailable. Your selected inspection profile is unchanged; compatibility has not been established."
        )
        with st.expander("Compatibility check details"):
            st.text(str(error))
        return
    names = {
        "neu_det": "NEU-DET",
        "severstal": "Severstal",
        "carpet": "MVTec AD — Carpet",
        "tile": "MVTec AD — Tile",
    }
    selected_domain = COMPATIBILITY_DOMAINS[profile.model_key]
    if decision in names:
        if decision == selected_domain:
            st.info(
                f"Appearance matches {names[decision]}, the selected dataset profile."
            )
        else:
            st.warning(
                f"Appearance is closer to {names[decision]} than the selected dataset profile. Review the suggested profile below."
            )
            for pid, candidate in PRODUCT_PROFILES.items():
                if COMPATIBILITY_DOMAINS.get(candidate.model_key) == decision:
                    st.button(
                        f"Use {candidate.display_name}",
                        key="compatibility_switch_" + pid,
                        on_click=select_suggested_profile,
                        args=(pid,),
                    )
    elif decision == "other_domain":
        st.warning(
            "This image appears outside the NEU-DET, Severstal, carpet and tile reference domains. No alternative dataset has been identified."
        )
    else:
        st.warning(
            "The checker is uncertain. It cannot recommend a supported dataset profile for this image."
        )
    st.caption(
        "Appearance similarity is a suggestion, not proof of model suitability. Other industrial datasets can look similar. You may keep the selected profile and analyze the image."
    )
    if source == "camera":
        st.caption(
            "Camera-snapshot compatibility is experimental and has not yet been validated."
        )
    with st.expander("Compatibility scores"):
        st.json(
            {
                "decision": decision,
                "model_scores": dict(
                    zip(
                        ["NEU-DET", "Severstal", "Carpet", "Tile", "Other domain"],
                        outcome["probabilities"],
                    )
                ),
                "reference_distances": dict(
                    zip(
                        ["NEU-DET", "Severstal", "Carpet", "Tile"], outcome["distances"]
                    )
                ),
            }
        )
        st.caption(
            "Model scores are not calibrated probabilities of surface compatibility."
        )


def show_app():
    st.set_page_config(
        page_title="Surface | Image Inspection",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    apply_style()

    st.markdown(
        """
        <div class="surface-header">
            <div class="surface-brand">SURFACE</div>
            <div class="surface-label">IMAGE INSPECTION</div>
        </div>

        <div class="surface-title">Look closer.</div>

        <div class="surface-description">
            Select an inspection profile and provide a surface image.
        </div>
        """,
        unsafe_allow_html=True,
    )

    previous_profile = st.session_state.get("inspection_profile")
    if "inspection_dataset" not in st.session_state:
        st.session_state["inspection_dataset"] = (
            dataset_for_model(PRODUCT_PROFILES[previous_profile].model_key)
            if previous_profile in PRODUCT_PROFILES
            else "NEU-DET"
        )
    selected_dataset = st.selectbox(
        "Dataset",
        options=list(DATASET_CHOICES),
        key="inspection_dataset",
        on_change=clear_result,
    )
    available_profiles = [
        pid
        for pid, p in PRODUCT_PROFILES.items()
        if p.model_key in DATASET_CHOICES[selected_dataset]
    ]
    if not available_profiles:
        st.error("No inspection model is configured for this dataset.")
        return
    if st.session_state.get("inspection_profile") not in available_profiles:
        st.session_state["inspection_profile"] = available_profiles[0]
    selected_profile_id = st.selectbox(
        "Inspection task",
        options=available_profiles,
        format_func=lambda pid: PRODUCT_PROFILES[pid].task,
        key="inspection_profile",
        on_change=clear_result,
        disabled=len(available_profiles) == 1,
    )

    profile = get_product_profile(selected_profile_id)
    st.caption(profile.scope_note)

    checkpoint_paths = {
        "neu_resnet18": CLASSIFIER_CHECKPOINT,
        "kolektor_unet": SEGMENTATION_CHECKPOINT,
        "severstal_resnet18": SEVERSTAL_CHECKPOINT,
        "gc10_fasterrcnn_mobilenet": GC10_CHECKPOINT,
        "neu_retinanet": OUTPUT_DIR
        / "checkpoints"
        / "neu_retinanet_20261112_054656_543490"
        / "best_model.pt",
        "severstal_unet": OUTPUT_DIR
        / "checkpoints"
        / "severstal_unet_20261105_115456_711689"
        / "best_model.pt",
        "mvtec_tile_patch_memory": OUTPUT_DIR
        / "checkpoints"
        / "mvtec_tile_patch_memory_20261107_132355_288043"
        / "model.pt",
        "mvtec_carpet_patch_memory": OUTPUT_DIR
        / "checkpoints"
        / "mvtec_carpet_patch_memory_20261107_070712_734764"
        / "model.pt",
    }
    selected_checkpoint = checkpoint_paths[profile.model_key]

    if not selected_checkpoint.is_file():
        clear_result()
        st.error("The selected profile's trained model was not found.")
        st.code(str(selected_checkpoint))
        return

    source = "upload"
    if profile.model_key in {p.model_key for p in PRODUCT_PROFILES.values()}:
        source = st.radio(
            "Image source",
            ["upload", "camera", "live", "video"],
            format_func=lambda value: {
                "upload": "Upload image",
                "camera": "Camera snapshot",
                "live": "Live webcam",
                "video": "Upload video",
            }[value],
            horizontal=True,
            key="surface_source",
            on_change=clear_result,
        )
    if source == "live":
        st.caption(
            "Automatic compatibility checks are available for still uploads and camera snapshots only; live frames are not checked."
        )
        show_live_panel(selected_checkpoint, profile)
        show_inspection_history()
        return
    stop_live_camera()
    if profile.model_key == "severstal_unet" and source in ("camera", "video"):
        st.info(
            "This model inspects a centre strip resized to 1600 × 256. Regions outside that strip are not inspected. Camera/video results use a different input protocol from native validation images."
        )
    if source == "video":
        st.caption("Automatic compatibility checks do not run on video frames.")
        show_video_panel(selected_checkpoint, profile)
        show_inspection_history()
        return

    image_column, results_column = st.columns(
        [1.3, 1],
        gap="large",
    )

    with image_column:
        st.markdown(
            '<div class="surface-section">01 / YOUR IMAGE</div>',
            unsafe_allow_html=True,
        )

        if source == "camera":
            st.caption(
                "Take a still photo, then select Analyze image. Continuous video is not enabled."
            )
            uploaded = st.camera_input(
                "Take a surface photo",
                key="surface_camera",
                on_change=clear_result,
            )
        else:
            uploaded = st.file_uploader(
                "Choose a surface image",
                type=["jpg", "jpeg", "png", "bmp"],
                accept_multiple_files=False,
                key="surface_upload",
                on_change=clear_result,
                help="Upload one JPG, JPEG, PNG or BMP image.",
            )

    image = None
    image_bytes = None
    result_key = None

    if uploaded is not None:
        image_bytes = uploaded.getvalue()

        if not image_bytes:
            clear_result()
            st.error("The uploaded file is empty.")
            return

        if len(image_bytes) > 15 * 1024 * 1024:
            clear_result()
            st.error("Please use an image smaller than 15 MB.")
            return

        try:
            image = cv2.imdecode(
                np.frombuffer(image_bytes, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
        except cv2.error:
            image = None

        if image is None:
            clear_result()
            st.error("This file could not be read as an image.")
            return

        file_hash = hashlib.sha256(image_bytes).hexdigest()
        checkpoint_info = selected_checkpoint.stat()

        result_key = (
            selected_profile_id,
            source,
            file_hash,
            uploaded.name,
            str(selected_checkpoint.resolve()),
            checkpoint_info.st_size,
            checkpoint_info.st_mtime_ns,
        )

        previous = st.session_state.get("surface_result")

        if previous and previous["key"] != result_key:
            clear_result()

    else:
        clear_result()

    with image_column:
        if image is not None:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            st.image(
                rgb_image,
                caption=uploaded.name,
                width="stretch",
            )

            height, width = image.shape[:2]
            st.caption(f"Original image: {width} × {height} pixels")
        else:
            st.markdown(
                """
                <div class="surface-placeholder">
                    YOUR IMAGE WILL APPEAR HERE
                </div>
                """,
                unsafe_allow_html=True,
            )

    with results_column:
        st.markdown(
            '<div class="surface-section">02 / INSPECTION</div>',
            unsafe_allow_html=True,
        )

        st.write(f"**{profile.display_name}**")
        st.caption(profile.task)

        if image_bytes is not None and image is not None:
            show_automatic_compatibility(image_bytes, profile, source)

        already_analyzed = (
            result_key is not None
            and st.session_state.get("surface_result", {}).get("key") == result_key
        )
        analyze = st.button(
            "ANALYZE IMAGE",
            type="primary",
            disabled=(image is None or already_analyzed),
            width="stretch",
        )

        if already_analyzed:
            st.caption(
                "This image has been analyzed. Choose another image or retake the photo for a new inspection."
            )

        if analyze and not already_analyzed:
            clear_result()

            try:
                upload_dir = OUTPUT_DIR / "uploads"
                upload_dir.mkdir(parents=True, exist_ok=True)

                suffix = Path(uploaded.name).suffix.lower()

                if suffix not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    raise ValueError("Unsupported image extension")

                image_path = upload_dir / f"{uuid4().hex}{suffix}"
                image_path.write_bytes(image_bytes)

                with st.spinner("Analyzing your image..."):
                    start = time.perf_counter()

                    if profile.model_key == "neu_resnet18":
                        result = predict_image(
                            image_path,
                            selected_checkpoint,
                            product_profile=asdict(profile),
                            original_filename=uploaded.name,
                        )

                    elif profile.model_key == "kolektor_unet":
                        result = predict_kolektor_image(
                            image_path,
                            selected_checkpoint,
                            product_profile=asdict(profile),
                            original_filename=uploaded.name,
                        )

                    elif profile.model_key == "severstal_unet":
                        if source == "camera":
                            from inspection.pipeline import (
                                make_inspector,
                                save_live_frame,
                            )

                            inspector = make_inspector(
                                selected_checkpoint, profile.model_key
                            )
                            result = save_live_frame(inspector.inspect(image, 0, None))
                            result["original_filename"] = uploaded.name
                        else:
                            result = predict_severstal_segmentation_image(
                                image_path,
                                selected_checkpoint,
                                original_filename=uploaded.name,
                            )

                    elif profile.model_key == "severstal_resnet18":
                        result = predict_severstal_image(
                            image_path,
                            selected_checkpoint,
                            original_filename=uploaded.name,
                        )

                    elif profile.model_key in (
                        "mvtec_carpet_patch_memory",
                        "mvtec_tile_patch_memory",
                    ):
                        result = predict_mvtec_patch_memory_image(
                            image_path,
                            selected_checkpoint,
                            category={
                                "mvtec_carpet_patch_memory": "carpet",
                                "mvtec_tile_patch_memory": "tile",
                            }[profile.model_key],
                            original_filename=uploaded.name,
                        )

                    elif profile.model_key == "neu_retinanet":
                        result = predict_neu_detection_image(
                            image_path,
                            selected_checkpoint,
                            threshold=0.5,
                            original_filename=uploaded.name,
                        )

                    elif profile.model_key == "gc10_fasterrcnn_mobilenet":
                        result = predict_gc10_image(
                            image_path,
                            selected_checkpoint,
                            threshold=0.5,
                            original_filename=uploaded.name,
                        )

                    else:
                        raise ValueError(f"Unsupported model: {profile.model_key}")
                    elapsed = time.perf_counter() - start

                result["inspection_event"] = {
                    "event_id": uuid4().hex,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "source": source,
                    "mode": "camera_snapshot" if source == "camera" else "image_upload",
                    "profile_id": selected_profile_id,
                    "input_sha256": file_hash,
                    "input_path": str(image_path.resolve()),
                    "analysis_seconds": elapsed,
                    "timing_scope": (
                        "Prediction call including model loading, preprocessing, inference, "
                        "postprocessing and prediction output saving. Excludes browser capture, "
                        "transfer, input saving, history saving and UI rendering. Not live FPS."
                    ),
                }
                # Predictors may save their own result before UI event metadata exists.
                # Update that same JSON so disk, download and history agree.
                from inspection.quality import assess_frame_quality

                if "frame_quality" not in result:
                    result["frame_quality"] = assess_frame_quality(image)
                if result.get("result_path"):
                    Path(result["result_path"]).write_text(
                        json.dumps(result, indent=2, allow_nan=False),
                        encoding="utf-8",
                    )

                history_id = None
                history_error = None

                try:
                    history_id = save_inspection(
                        result=result,
                        profile=asdict(profile),
                        elapsed_seconds=elapsed,
                    )
                except Exception as error:
                    history_error = str(error)

                st.session_state["surface_result"] = {
                    "key": result_key,
                    "result": result,
                    "elapsed_seconds": elapsed,
                    "history_id": history_id,
                    "history_error": history_error,
                }
            except Exception as error:
                st.error(f"Analysis failed: {error}")
                return

        stored = st.session_state.get("surface_result")

        if stored is None:
            st.caption("Choose an image, then select Analyze image.")
        else:
            result = stored["result"]
            st.divider()
            if profile.model_key not in ("neu_retinanet", "gc10_fasterrcnn_mobilenet"):
                show_capture_quality(result)
            event = result.get("inspection_event")
            if event:
                st.caption(
                    f"Source: {event['mode'].replace('_', ' ')} · Event: {event['event_id'][:8]}"
                )

            if stored.get("history_error"):
                st.warning(
                    "Analysis completed, but history could not be saved: "
                    + stored["history_error"]
                )
            elif stored.get("history_id"):
                st.caption("Saved to inspection history.")

            if profile.model_key == "neu_resnet18":
                st.write("**Predicted labels**")
                labels = result["predicted_labels"]

                if labels:
                    for label in labels:
                        readable = label.replace("_", " ").capitalize()
                        st.write(f"• {readable}")
                else:
                    st.write("No label exceeded the threshold.")
                    st.caption("This does not establish a defect-free surface.")

                rows = [
                    {
                        "Defect": item["class"].replace("_", " "),
                        "Score": float(item["score"]),
                        "Selected": item["above_threshold"],
                    }
                    for item in result["scores"]
                ]

                st.dataframe(
                    rows,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Score": st.column_config.NumberColumn(
                            "Model score",
                            format="%.4f",
                        ),
                    },
                )

            elif profile.model_key == "severstal_resnet18":
                st.write("**Predicted labels**")
                selected_labels = {int(label) for label in result["predicted_labels"]}

                if selected_labels:
                    for class_id in sorted(selected_labels):
                        st.write(f"• Class {class_id}")
                else:
                    st.write("No class exceeded the threshold.")
                    st.caption("This does not establish a defect-free surface.")

                rows = [
                    {
                        "Defect": f"Class {class_id}",
                        "Score": float(result["scores"][str(class_id)]),
                        "Selected": class_id in selected_labels,
                    }
                    for class_id in result["class_order"]
                ]

                st.dataframe(
                    rows,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Score": st.column_config.NumberColumn(
                            "Model score",
                            format="%.4f",
                        ),
                    },
                )

                st.caption(
                    "Class numbers follow the Severstal annotations. "
                    "These are image-level predictions, not defect locations."
                )

            elif profile.model_key == "severstal_unet":
                show_severstal_segmentation_result(result, "current_severstal_seg")

            elif profile.model_key in (
                "mvtec_carpet_patch_memory",
                "mvtec_tile_patch_memory",
            ):
                show_mvtec_result(result, "current_mvtec")

            elif profile.model_key == "neu_retinanet":
                show_gc10_result(result, "current_neu_detection")

            elif profile.model_key == "gc10_fasterrcnn_mobilenet":
                show_gc10_result(result, "current_gc10")

            elif profile.model_key == "kolektor_unet":
                st.write("**Predicted defect regions**")
                st.image(
                    result["outputs"]["overlay"],
                    caption="Red indicates predicted regions.",
                    width="stretch",
                )

                fraction = result["predicted_image_fraction_at_model_resolution"]
                st.metric(
                    "Predicted image coverage",
                    f"{fraction:.2%}",
                )

                st.caption(
                    "Coverage is measured on the resized model input. "
                    "It is not physical damage area or severity."
                )

                if not result["has_predicted_pixels"]:
                    st.caption(
                        "No pixels exceeded the threshold. "
                        "This does not establish a defect-free surface."
                    )

                mask_path = Path(result["outputs"]["original_size_mask"])

                st.download_button(
                    label="DOWNLOAD MASK",
                    data=mask_path.read_bytes(),
                    file_name="surface_mask.png",
                    mime="image/png",
                    width="stretch",
                    key="download_segmentation_mask",
                )

            if profile.model_key in (
                "neu_resnet18",
                "severstal_resnet18",
                "kolektor_unet",
            ):
                show_guidance(result, profile.model_key)

            st.caption(
                f"Threshold: {result['threshold']:.2f} · "
                f"Analysis time: {stored['elapsed_seconds']:.2f} s"
            )

            st.download_button(
                label="DOWNLOAD RESULT",
                data=json.dumps(result, indent=2),
                file_name="surface_inspection.json",
                mime="application/json",
                width="stretch",
                key="download_inspection_result",
            )

            show_pdf_download(
                result,
                profile,
                key="current_image",
                elapsed_seconds=stored.get("elapsed_seconds"),
            )

        with st.expander("About this inspection"):
            st.write(profile.scope_note)

            if profile.model_key == "neu_resnet18":
                st.write(
                    "Predicts six image-level defect labels. "
                    "It does not locate the defects."
                )

            elif profile.model_key == "severstal_resnet18":
                st.write(
                    "Predicts four independent Severstal class labels. "
                    "An image can receive multiple labels. "
                    "It does not locate the defects."
                )

            elif profile.model_key == "kolektor_unet":
                st.write(
                    "Produces a binary predicted defect mask. "
                    "It does not identify defect types."
                )

            elif profile.model_key == "neu_retinanet":
                st.write(
                    "Locates six steel defect types with bounding boxes. "
                    "Display threshold 0.50 is provisional and separate from "
                    "mAP evaluation. Camera accuracy has not been established."
                )

            elif profile.model_key == "gc10_fasterrcnn_mobilenet":
                st.write(
                    "Locates predicted defects with bounding boxes across "
                    "ten GC10 classes. The display threshold is provisionally "
                    "fixed at 0.50; it is separate from mAP evaluation."
                )

            st.write(
                "These models do not measure damage depth, prescribe "
                "repairs, or establish product acceptance. "
                "Model scores are not calibrated confidence estimates."
            )

            st.caption(
                "Analysis time includes model loading and prediction output saving; "
                "it excludes camera capture, transfer, history saving and display. "
                "It is not a live frame rate. "
                "Uploads and results are saved locally in outputs."
            )

    show_inspection_history()

    st.markdown(
        """
        <div class="surface-footer">
            SURFACE / VISUAL INSPECTION STUDIO
        </div>
        """,
        unsafe_allow_html=True,
    )
