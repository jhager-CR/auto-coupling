# 01 – Simulation

**Goal:** a digital test field where tractor, camera and implements behave realistically enough
to train and test perception without real hardware.

![Test scene generation](../docs/media/01_testset_generation.gif)

**What was built**
- Tractor model converted from URDF/xacro to USD, with Ackermann steering driven via ROS 2 (`/cmd_vel`)
- Simulated **ZED X stereo camera** mounted on the tractor, streamed to ROS 2 through the ZED wrapper
- Implements (cultivator, roller, …) with a female A-frame as the coupling target
- Two environments: a farmyard and a forest scene with leaf-covered ground

**Scripts in this folder**
| File | Purpose |
|---|---|
| `scripts/set_fixedjoint_nodetrigger.py` | Creates a physics fixed joint between tractor and implement once the A-frames are aligned – the actual "coupling" |
| `scripts/remove_fixedjoint_nodetrigger.py` | Releases the coupling again |
| `scripts/start_auto_drive.py` | Triggers the autonomous approach via a ROS 2 topic |
| `urdf/` | Robot descriptions of the A-frame and an implement (meshes not included) |
