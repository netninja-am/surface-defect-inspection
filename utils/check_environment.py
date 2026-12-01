"""Run on the user's training machine; no dependencies required."""
import importlib
import json
import platform
import sys
from pathlib import Path


def main():
    report = {"python": sys.version, "platform": platform.platform(),
              "python_baseline_met": sys.version_info >= (3, 10), "packages": {}}
    for name in ("numpy", "torch", "torchvision", "cv2", "matplotlib", "sklearn", "streamlit"):
        try:
            mod = importlib.import_module(name)
            report["packages"][name] = getattr(mod, "__version__", "installed")
            if name == "torch":
                report["cuda_available"] = mod.cuda.is_available()
                report["cuda_devices"] = [mod.cuda.get_device_name(i) for i in range(mod.cuda.device_count())]
                report["mps_available"] = bool(getattr(mod.backends, "mps", None) and mod.backends.mps.is_available())
        except Exception as exc:
            report["packages"][name] = {"unavailable": str(exc)}
    out = Path(__file__).resolve().parents[1] / "outputs/environment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
