# 02 – Synthetic training data

**Goal:** thousands of perfectly labelled images without manual annotation.

![Synthetic training image](../docs/media/02_synthetic_sample.jpg)

Using **Isaac Sim Replicator**, each frame:
1. places the implement at a random position and heading in front of the tractor
   (x ∈ [-7, -2] m, y ∈ [-3, 3] m, yaw ∈ [-180°, 180°]),
2. renders the view of the tractor's ZED X camera,
3. writes the labels straight from the simulation: 2D bounding box, pose and – for DOPE – the projected cuboid keypoints.

Data was generated in batches across different scenes and ground types. The DOPE generator additionally
randomises light position, intensity and colour, distractor objects and camera parameters (domain randomisation).

| File | Output |
|---|---|
| `detector_posereg_datagen_isaac.py` | Images + CSV with bounding box and pose (x, y, z, yaw) for YOLO and the pose regressor |
| `dope_datagen_isaac.py` | Images + JSON in DOPE format (cuboid keypoints, object pose) |

Run inside the Isaac Sim Script Editor with the simulation scene loaded.
