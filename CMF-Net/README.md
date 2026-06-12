# CMF-Net

CMF-Net is a trimmed Ultralytics YOLO11-based workspace for the model configs in this repository:

- `CMF-Net.yaml`: RGB + X multi-modal object detection model.
- `CMF-Net-RGB.yaml`: RGB baseline with the CMF modules.

The retained source code is under `ultralytics-yolo11-main/` and keeps the upstream Python package name `ultralytics` for compatibility with the existing model parser and scripts.

## Sanity Check

Use the project interpreter if it exists locally:

```bash
PYTHONPATH=ultralytics-yolo11-main YOLOMM/bin/python - <<'PY'
from ultralytics import YOLO, YOLOMM

rgb = YOLO("CMF-Net-RGB.yaml")
mm = YOLOMM("CMF-Net.yaml")
print(type(rgb.model).__name__, rgb.model.model[-1].__class__.__name__)
print(type(mm.model).__name__, mm.model.model[-1].__class__.__name__)
PY
```


## License

This project is derived from Ultralytics YOLO sources and retains the AGPL-3.0 license. See `LICENSE`.
