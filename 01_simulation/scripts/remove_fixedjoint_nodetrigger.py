def compute(db):
    import omni
    from pxr import Usd

    joint_path = "/Equipment/Kubota_M7_Anbaugrubber_FixedJoint"

    stage = omni.usd.get_context().get_stage()

    joint_prim = stage.GetPrimAtPath(joint_path)

    if joint_prim.IsValid():
        stage.RemovePrim(joint_path)
        print(f"Fixed Joint {joint_path} wurde entfernt.")
    else:
        print(f"Fixed Joint {joint_path} existiert nicht oder wurde bereits entfernt.")

    return True