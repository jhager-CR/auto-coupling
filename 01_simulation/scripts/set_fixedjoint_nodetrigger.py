def compute(db):
    import omni
    import omni.ext
    import asyncio
    from pxr import UsdGeom, Gf, UsdPhysics
    import numpy as np
    from scipy.spatial.transform import Rotation as R


    def get_world_pose(prim_path):
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(prim_path)
        xform = UsdGeom.Xformable(prim)
        mat = xform.ComputeLocalToWorldTransform(0)
        pos = mat.ExtractTranslation()
        rot = mat.ExtractRotationQuat()
        return np.array([pos[0], pos[1], pos[2]]), np.array([rot.GetReal(), rot.GetImaginary()[0], rot.GetImaginary()[1], rot.GetImaginary()[2]])

    # Fixed Joint Funktion
    def create_fixed_joint(stage, parent_path, child_path, joint_path):
        joint_prim = stage.DefinePrim(joint_path, "PhysicsFixedJoint")
        joint = UsdPhysics.FixedJoint(joint_prim)
        joint.CreateBody0Rel().SetTargets([parent_path])
        joint.CreateBody1Rel().SetTargets([child_path])
        print(f"Fixed Joint erstellt: {joint_path}")
        return joint_path
    
    def create_d6_joint(stage, parent_path, child_path, joint_path):
        from pxr import UsdPhysics, Sdf
        joint_prim = stage.DefinePrim(joint_path, "PhysicsD6Joint")
        joint = UsdPhysics.D6Joint(joint_prim)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(parent_path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(child_path)])
        for axis in ["transX", "transY", "transZ", "rotX", "rotY", "rotZ"]:
            joint.CreateMotionAttr(axis).Set("locked")   

        print(f"D6 Joint erstellt: {joint_path}")
        return joint_path

    def check_and_couple():
        prim_path_1 = "/Equipment/Kubota_M7/A_frame_low/A_frame"
        prim_path_2 = "/Equipment/Anbaugrubber/base_footprint/mainbody/A_Frame_female_collision"
        
        tolerance_xyz = np.array([0.02, 0.02, 0.02]) 
        tolerance_angle_deg = 5
        tolerance_angle_rad = np.deg2rad(tolerance_angle_deg)
        
        stage = omni.usd.get_context().get_stage()

        pos1, quat1 = get_world_pose(prim_path_1)
        pos2, quat2 = get_world_pose(prim_path_2)
        delta = pos1 - pos2
        translation_ok = np.all(np.abs(delta) < tolerance_xyz)
        rot1 = R.from_quat(quat1)
        rot2 = R.from_quat(quat2)
        relative_rot = rot1.inv() * rot2
        angle = relative_rot.magnitude()
        rotation_ok = angle < tolerance_angle_rad
        print(f"Delta: {delta}, Translation ok: {translation_ok}")
        print(f"Rotationsdifferenz: {np.rad2deg(angle):.2f}°, Rotation ok: {rotation_ok}")
        if translation_ok and rotation_ok:
            print("Kopplung auslösen!")
            
            # Anbaugrubber exakt auf A-Frame setzen
            prim1 = stage.GetPrimAtPath(prim_path_1)
            prim2 = stage.GetPrimAtPath(prim_path_2)
            UsdGeom.XformCommonAPI(prim2).SetTranslate(pos1.tolist())
            r = R.from_quat(quat1)
            euler_deg = r.as_euler('xyz', degrees=True)
            UsdGeom.XformCommonAPI(prim2).SetRotate(euler_deg.tolist(), UsdGeom.XformCommonAPI.RotationOrderXYZ)
                
            joint_path = "/Equipment/Kubota_M7_Anbaugrubber_FixedJoint"
            create_fixed_joint(stage, "/Equipment/Kubota_M7/A_frame_low/A_frame", "/Equipment/Anbaugrubber/base_footprint/mainbody/A_Frame_female_collision", joint_path)
        else:
            print("Noch nicht gekoppelt.")



    # Aufruf in Simulationsschleife:
    check_and_couple()
    return True