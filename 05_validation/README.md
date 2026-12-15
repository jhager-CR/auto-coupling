# 05 – Validation

**Goal:** a fair comparison of both models on data neither has seen.

**Method**
- Separate test scenes generated in Isaac Sim with defined tractor poses around the implement
  (distances, approach angles and random poses), 40 images per scene.
- Ground truth for every image comes straight from the simulation.
- Test sets in **two environments** (farmyard and forest scene).
- Both models predict the pose; errors in position and yaw are evaluated per scene.

**Findings**
- DOPE rejects frames where not all cuboid corners are detected – at steep angles this
  happened in up to a quarter of the test images. The two-stage approach returned a pose for almost every frame.
- A constant offset between the DOPE cuboid reference and the real coupling point had to be calibrated.
- <!-- TODO: Ergebnistabelle aus der Masterarbeit -->

*Test-set generator and evaluation scripts are not part of this repository.*
