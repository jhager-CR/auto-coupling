# 03 – Training

Two approaches were trained on the synthetic data and compared later.

## ① Detector + Pose Regressor (two-stage)

**Stage 1 – detection:** YOLOv8m, fine-tuned to find the female A-frame (`a_frame_female`).
~3,600 training / ~400 validation images, 100 epochs, image size 960.

![YOLO validation predictions](../docs/media/03_yolo_val_predictions.jpg)

![YOLO training curves](../docs/media/03_yolo_training_curves.png)

**Stage 2 – pose regression:** the detected box (plus 10 % margin) is cropped and passed to a
ResNet-18 (ImageNet-pretrained) with a small MLP head.

```
crop 224×224 → ResNet-18 → 512 → 256 → 128 → [x, y, z, sin(yaw), cos(yaw)]
```

- Yaw is learned as **sin/cos** to avoid the jump at ±180°.
- Loss: Smooth-L1 on position + Smooth-L1 on the normalised (sin, cos) vector.

| File | Purpose |
|---|---|
| `build_yolo_dataset.py` | Converts the generator's CSV into YOLO format and splits train/val |
| `data.example.yaml` | YOLO dataset definition |
| `train_pose_regressor.py` | Dataset, model and training loop for the pose regressor |

## ② DOPE (Deep Object Pose Estimation)

NVIDIA's [DOPE](https://github.com/NVlabs/Deep_Object_Pose) predicts belief maps for the 8 corners and the
centre of a 3D cuboid around the object; the pose is then solved with PnP.
Fine-tuned on ~4,000 synthetic images (120 epochs, batch 16, image size 448, ~11 h on an RTX A4000)
with small adaptations to the upstream training and inference code.
