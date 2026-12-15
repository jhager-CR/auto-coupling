# Auto-Coupling – Vision-based autonomous implement coupling for tractors

> Master's thesis · M.Sc. Mechanical Engineering (Smart Systems), TH Köln · 2025

Coupling a three-point-hitch implement is still a manual job: the driver has to reverse precisely
towards an implement they can barely see, often with a second person guiding. This project automates the perception
side of that task. A tractor-mounted stereo camera finds the implement's **A-frame**,
estimates its **position and orientation**, and hands that pose to a path planner that drives
the tractor into coupling position.

Everything – vehicle, camera, implements, training data and validation – was built in
**NVIDIA Isaac Sim** with **ROS 2**, so the full pipeline can be trained and tested without a field.

![Isaac Sim scene](docs/media/01_isaac_sim_scene.jpg)

---

## The pipeline at a glance

```mermaid
flowchart LR
    A[01 Simulation<br/>tractor, ZED X camera,<br/>implements, physics] --> B[02 Synthetic data<br/>Replicator, domain<br/>randomisation, auto-labels]
    B --> C[03 Training<br/>DOPE  vs.<br/>YOLO + pose regressor]
    C --> D[04 Inference<br/>image → x, y, z, yaw<br/>of the A-frame]
    D --> E[05 Validation<br/>unseen test scenes,<br/>ground truth from sim]
    D -.-> F[ROS 2<br/>path planning &<br/>Ackermann control]
```

| Step | What happens | Folder |
|---|---|---|
| **01 Simulation** | Tractor (URDF → USD), ZED X stereo camera, implements and a coupling joint that locks once the hitch is in place | [`01_simulation`](01_simulation) |
| **02 Synthetic data** | Implements are placed at random poses across different scenes, and every image is labelled automatically with bounding box and pose | [`02_synthetic_data`](02_synthetic_data) |
| **03 Training** | Two competing approaches are trained on ~4,000 synthetic images each | [`03_training`](03_training) |
| **04 Inference** | A camera image goes in, the A-frame pose in vehicle coordinates comes out | [`04_inference`](04_inference) |
| **05 Validation** | Both models are compared on separately generated test scenes in two environments | [`05_validation`](05_validation) |

---

## Two approaches, compared

| | ① DOPE | ② Detector + Pose Regressor |
|---|---|---|
| **Idea** | Predicts the 8 corners of a 3D box around the object; pose is solved geometrically (PnP) | YOLO finds the A-frame, a CNN regresses x, y, z, yaw from the image crop |
| **Base** | NVIDIA Deep Object Pose, fine-tuned | YOLOv8m + ResNet-18 backbone with custom head |
| **Strength** | Geometrically grounded, full 6D pose | Robust detection, fast, simple to train |
| **Weakness** | Needs all box corners visible – fails at steep angles or partial occlusion | Accuracy depends on the training distribution |

![DOPE (left) vs. detector + regressor (right)](docs/media/04_dope_vs_detector_regressor.jpg)
*Left: DOPE projects a 3D cuboid onto the A-frame. Right: YOLO bounding box and the regressed coupling point.*

## Results

- **Detection (YOLOv8m, synthetic validation set):** precision 0.99 · recall 0.98 · mAP50 0.99 · mAP50-95 0.96
- **Availability:** DOPE returned a pose for 30–38 of 40 test images per scene (incomplete cuboids are rejected),
  the detector + regressor for 39–40 of 40.
- **Pose accuracy:** <!-- TODO: Kennzahlen aus der Masterarbeit eintragen, z. B. mittlerer Positionsfehler [m] und Yaw-Fehler [°] je Modell -->

## What I learned / key engineering challenges

- **Getting coordinate frames right is half the work.** Camera, vehicle, implement and DOPE's cuboid
  each have their own frame. A systematic offset between the cuboid centre and the actual coupling point
  had to be identified and calibrated out before the numbers made sense.
- **Synthetic data needs deliberate variation.** Randomised poses, scenes and – for DOPE – lighting and
  distractor objects were what made the models hold up beyond the exact training views.
- **Simple can beat sophisticated.** The two-stage detector + regressor was easier to train and more
  robust than the keypoint-based DOPE approach for this use case.
- **Next step:** sim-to-real transfer with real ZED X images from the field.

## Tech stack

NVIDIA Isaac Sim 4.5 (Replicator, OmniGraph, PhysX) · ROS 2 Humble · PyTorch · Ultralytics YOLO ·
NVIDIA DOPE · Stereolabs ZED X (simulated) · Python · OpenCV

## Scope of this repository

This repository documents the approach and contains the core scripts for simulation, data generation,
training and inference. Trained weights, datasets, calibration routines, the validation tooling, the ROS 2
controller and the full simulation scenes (including CAD models) are kept private.
Happy to walk through them in person.
