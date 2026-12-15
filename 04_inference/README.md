# 04 – Inference

**Input:** a camera image from the tractor. **Output:** position (x, y, z) and heading (yaw) of the A-frame.

![DOPE vs. detector + regressor](../docs/media/04_dope_vs_detector_regressor.jpg)

```bash
python detector_posereg_inference.py \
  --input  path/to/images \
  --output path/to/results \
  --detector yolo_best.pt \
  --pose_regressor pose_regressor_best.pt
```

Per image the script writes a JSON result (bbox, confidence, x, y, z, yaw), a combined CSV and a
visualisation. Runtime of the detector: ~13 ms per 960×600 image on an RTX A4000.

| File | Purpose |
|---|---|
| `detector_posereg_inference.py` | YOLO detection → crop → pose regression |
| `visualize_bbox.py` | Draws generator labels onto images to sanity-check the data |

*Trained weights are not included.*
