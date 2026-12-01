"""Advisory capture checks; thresholds are provisional, not acceptance criteria."""
import numpy as np


def assess_frame_quality(frame):
    """Measure original-resolution uint8 BGR pixels without modifying the input.

    Sharpness depends on texture, noise and resolution. Low sharpness is not
    proof of blur; bright clipping is not proof of specular glare.
    """
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR image.")
    if frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 3:
        raise ValueError("Expected a BGR image at least 3 by 3 pixels.")
    gray = (frame[:, :, 0].astype(np.float32) * .114
            + frame[:, :, 1].astype(np.float32) * .587
            + frame[:, :, 2].astype(np.float32) * .299)
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
           + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
    low, high = np.percentile(gray, [5, 95])
    metrics = {
        "mean_gray_0_255": float(gray.mean()),
        "contrast_p95_minus_p5": float(high - low),
        "dark_pixel_fraction": float(np.mean(gray <= 5)),
        "bright_pixel_fraction": float(np.mean(gray >= 250)),
        "laplacian_variance": float(lap.var()),
    }
    limits = dict(dark_mean_below=40, bright_mean_above=215,
                  clipped_fraction_at_least=.10, contrast_below=25,
                  laplacian_variance_below=40)
    warnings = []
    def add(code, message):
        warnings.append({"code": code, "message": message})
    if metrics["mean_gray_0_255"] < limits["dark_mean_below"]:
        add("dark_image", "Image is dark. Increase diffuse lighting or adjust exposure.")
    if metrics["mean_gray_0_255"] > limits["bright_mean_above"]:
        add("bright_image", "Image is very bright. Reduce exposure or direct lighting.")
    if metrics["dark_pixel_fraction"] >= limits["clipped_fraction_at_least"]:
        add("dark_clipping", "Many pixels are near black. Check shadows and framing.")
    if metrics["bright_pixel_fraction"] >= limits["clipped_fraction_at_least"]:
        add("bright_clipping", "Many pixels are near white. Check reflections and exposure.")
    if metrics["contrast_p95_minus_p5"] < limits["contrast_below"]:
        add("low_contrast", "Low contrast. Check lighting and whether surface details are visible.")
    if metrics["laplacian_variance"] < limits["laplacian_variance_below"]:
        add("low_sharpness_or_texture", "Low sharpness or little texture. Check focus and hold the camera steady.")
    return {
        "version": "capture_advisory_v1", "advisory_only": True,
        "thresholds_calibrated": False, "predictions_blocked": False,
        "status": "review_capture" if warnings else "no_heuristic_warning",
        "width": int(frame.shape[1]), "height": int(frame.shape[0]),
        "measurement_resolution": "original image; no resizing",
        "metrics": metrics, "thresholds": limits, "warnings": warnings,
        "scope_note": "Whole-image heuristics depend on surface texture, background and resolution. They do not establish focus, material suitability, defect absence or prediction accuracy.",
    }
