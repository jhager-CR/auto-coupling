import omni.kit.commands
import numpy as np
import asyncio
import os
import carb
import omni.replicator.core as rep
from pxr import Gf, Usd
import random
import math

class AdvancedTrainingDataGenerator:
    def __init__(self):
        self.distractor_prims = []
        
    def random_position_in_frustum(self, camera_path, near=5.0, far=40.0):
        """Platziert Objekt zufällig im Kamera-Frustum für bessere Sichtbarkeit"""
        # Vereinfachte Frustum-Platzierung
        x = random.uniform(-20, 20)
        y = random.uniform(near, far)
        z = random.uniform(-20, 20)
        return x, y, z
    
    def random_rotation_matrix_euler(self, max_angle_deg=180):
        """Generiert zufällige Euler-Winkel für Rotation"""
        max_rad = math.radians(max_angle_deg)
        roll = random.uniform(-max_rad, max_rad)
        pitch = random.uniform(-max_rad, max_rad) 
        yaw = random.uniform(-max_rad, max_rad)
        return roll, pitch, yaw
    
    def randomize_implement_advanced(self, implement_path, position_config, rotation_config):
        """Erweiterte Objektplatzierung mit mehr Variationen"""
        if position_config.get("use_frustum", False):
            x, y, z = self.random_position_in_frustum(
                position_config["camera_path"],
                position_config.get("near", 5.0),
                position_config.get("far", 40.0)
            )
        else:
            x = float(np.random.uniform(*position_config["x_range"]))
            y = float(np.random.uniform(*position_config["y_range"]))
            z = float(np.random.uniform(*position_config["z_range"]))

        # Position setzen
        omni.kit.commands.execute(
            "ChangeProperty",
            prop_path=f"{implement_path}.xformOp:translate",
            value=Gf.Vec3d(x, y, z),
            prev=None,
        )
        
        # Erweiterte Rotation (alle 3 Achsen)
        if rotation_config.get("full_3d_rotation", False):
            roll, pitch, yaw = self.random_rotation_matrix_euler(
                rotation_config.get("max_angle", 180)
            )
            # Kombinierte Rotation um alle Achsen
            rot_x = Gf.Rotation(Gf.Vec3d(1, 0, 0), math.degrees(roll))
            rot_y = Gf.Rotation(Gf.Vec3d(0, 1, 0), math.degrees(pitch))
            rot_z = Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw))
            combined_rot = rot_z * rot_y * rot_x
            quat = Gf.Quatd(combined_rot.GetQuat())
        else:
            # Nur Yaw wie bisher
            yaw_deg = float(np.random.uniform(*rotation_config["yaw_range"]))
            quat = Gf.Quatd(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw_deg).GetQuat())
            
        omni.kit.commands.execute(
            "ChangeProperty",
            prop_path=f"{implement_path}.xformOp:orient",
            value=quat,
            prev=None,
        )
        
        # Skalierung variieren
        if rotation_config.get("vary_scale", False):
            scale_factor = random.uniform(
                rotation_config.get("scale_min", 0.8),
                rotation_config.get("scale_max", 1.2)
            )
            omni.kit.commands.execute(
                "ChangeProperty",
                prop_path=f"{implement_path}.xformOp:scale",
                value=Gf.Vec3d(scale_factor, scale_factor, scale_factor),
                prev=None,
            )
        
        return x, y, z
    
    def randomize_lighting(self, light_configs):
        """Randomisiert Beleuchtung"""
        for light_config in light_configs:
            light_path = light_config["path"]
            
            # Position randomisieren
            if "position_range" in light_config:
                pos_range = light_config["position_range"]
                x = random.uniform(*pos_range["x"])
                y = random.uniform(*pos_range["y"])
                z = random.uniform(*pos_range["z"])
                
                omni.kit.commands.execute(
                    "ChangeProperty",
                    prop_path=f"{light_path}.xformOp:translate",
                    value=Gf.Vec3d(x, y, z),
                    prev=None,
                )
            
            # Intensität randomisieren
            if "intensity_range" in light_config:
                intensity = random.uniform(*light_config["intensity_range"])
                omni.kit.commands.execute(
                    "ChangeProperty",
                    prop_path=f"{light_path}.inputs:intensity",
                    value=intensity,
                    prev=None,
                )
            
            # Farbe randomisieren
            if "color_variation" in light_config and light_config["color_variation"]:
                r = random.uniform(0.8, 1.0)
                g = random.uniform(0.8, 1.0) 
                b = random.uniform(0.8, 1.0)
                omni.kit.commands.execute(
                    "ChangeProperty",
                    prop_path=f"{light_path}.inputs:color",
                    value=Gf.Vec3f(r, g, b),
                    prev=None,
                )
    
    def randomize_distractors(self, distractor_configs):
        """Platziert und randomisiert Distraktoren"""
        for i, distractor_config in enumerate(distractor_configs):
            distractor_path = distractor_config["path"]
            
            # Position
            x = random.uniform(*distractor_config["x_range"])
            y = random.uniform(*distractor_config["y_range"])
            z = random.uniform(*distractor_config["z_range"])
            
            omni.kit.commands.execute(
                "ChangeProperty",
                prop_path=f"{distractor_path}.xformOp:translate",
                value=Gf.Vec3d(x, y, z),
                prev=None,
            )
            
            # Rotation
            yaw = random.uniform(0, 360)
            quat = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw).GetQuat())
            omni.kit.commands.execute(
                "ChangeProperty",
                prop_path=f"{distractor_path}.xformOp:orient",
                value=quat,
                prev=None,
            )
            
            # Skalierung
            scale = random.uniform(
                distractor_config.get("scale_min", 0.5),
                distractor_config.get("scale_max", 2.0)
            )
            omni.kit.commands.execute(
                "ChangeProperty",
                prop_path=f"{distractor_path}.xformOp:scale",
                value=Gf.Vec3d(scale, scale, scale),
                prev=None,
            )
    
    def randomize_camera(self, camera_config):
        """Randomisiert Kamera-Parameter"""
        camera_path = camera_config["path"]
        
        # Kamera-Position leicht variieren
        if "position_variation" in camera_config:
            var = camera_config["position_variation"]
            dx = random.uniform(-var, var)
            dy = random.uniform(-var, var)
            dz = random.uniform(-var, var)
            
            # Aktuelle Position holen und variieren
            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath(camera_path)
            if prim:
                current_pos = prim.GetAttribute("xformOp:translate").Get()
                new_pos = Gf.Vec3d(
                    current_pos[0] + dx,
                    current_pos[1] + dy, 
                    current_pos[2] + dz
                )
                omni.kit.commands.execute(
                    "ChangeProperty",
                    prop_path=f"{camera_path}.xformOp:translate",
                    value=new_pos,
                    prev=None,
                )
    
    async def generate_advanced_training_data(self, config):
        stage = omni.usd.get_context().get_stage()
        root_layer = stage.GetRootLayer()
        stage.SetEditTarget(Usd.EditTarget(root_layer))

        os.makedirs(config["output_dir"], exist_ok=True)

        # Render Product
        render_product = rep.create.render_product(
            config["camera_path"], 
            resolution=(config["width"], config["height"])
        )

        # PoseWriter (DOPE)
        pose_writer = rep.WriterRegistry.get("PoseWriter")
        pose_writer.initialize(
            output_dir=config["output_dir"],
            write_debug_images=config.get("debug_images", False),
            format="dope",
            skip_empty_frames=False
        )
        pose_writer.attach([render_product])

        # Semantik setzen
        try:
            rep.get.prims(config["boundingbox_prim_path"])
            if prims:
                rep.modify.semantics(prims, semantics=[('class', config.get("label", "a_frame_female"))])
                print(f"Semantik gesetzt: {config.get('label', 'a_frame_female')}")
        except Exception as e:
            print(f"Semantik-Warnung: {e}")

        print(f"Starte erweiterte DOPE-Datengenerierung mit {config['num_images']} Bildern...")

        # Generierung mit erweiterten Variationen
        for i in range(config["num_images"]):
            print(f"Frame {i+1}/{config['num_images']}")
            
            # Hauptobjekt randomisieren
            self.randomize_implement_advanced(
                config["implement_path"],
                config["position_config"],
                config["rotation_config"]
            )
            
            # Beleuchtung randomisieren
            if "lighting_configs" in config:
                self.randomize_lighting(config["lighting_configs"])
            
            # Distraktoren randomisieren
            if "distractor_configs" in config:
                self.randomize_distractors(config["distractor_configs"])
            
            # Kamera leicht variieren
            if "camera_config" in config:
                self.randomize_camera(config["camera_config"])
            
            await omni.kit.app.get_app().next_update_async()
            await asyncio.sleep(0.4)
            await rep.orchestrator.step_async()

        print("Erweiterte Datengenerierung abgeschlossen!")

# Erweiterte Konfiguration für a_frame_female
advanced_config = {
    "num_images": 500,
    "implement_path": "/Equipment/Anbaugrubber_2",
    "boundingbox_prim_path": "/Equipment/Anbaugrubber_2/base_footprint/visuals/A_Frame_Kat2_65_female_collision_scaled0001/a_frame_kat2_65_female_collisio_002/a_frame_kat2_65_female_collisio_002",
    "label": "a_frame_female",
    "camera_path": "/Equipment/Kubota_M7/base_footprint/mainbody/Sensors/ZED_X/base_link/ZED_X/CameraLeft",
    "output_dir": "./data/Model_DOPE/Advanced_DOPE_Training",
    "width": 960,
    "height": 600,
    "debug_images": False,
    
    # Erweiterte Positionskonfiguration
    "position_config": {
        "use_frustum": False,  # True für Frustum-basierte Platzierung
        "camera_path": "/Equipment/Kubota_M7/base_footprint/mainbody/Sensors/ZED_X/base_link/ZED_X/CameraLeft",
        "near": 3.0,
        "far": 25.0,
        "x_range": [-10.0, -1.0],
        "y_range": [-4.0, 4.0],
        "z_range": [0.8, 2.5],
    },
    
    # Erweiterte Rotationskonfiguration
    "rotation_config": {
        "full_3d_rotation": True,  # Rotation um alle 3 Achsen
        "max_angle": 45,  # Maximaler Winkel in Grad
        "yaw_range": [-180, 180],  # Fallback für 2D-Rotation
        "vary_scale": True,  # Größenvariationen
        "scale_min": 0.85,
        "scale_max": 1.15,
    },
    
    # Beleuchtungskonfiguration (Pfade anpassen!)
    "lighting_configs": [
        {
            "path": "/Environment/DomeLight",  # Beispielpfad - anpassen!
            "intensity_range": [0.5, 2.0],
            "position_range": {
                "x": [-50, 50],
                "y": [-50, 50], 
                "z": [20, 100]
            },
            "color_variation": True
        }
    ],
    
    # Distraktoren (Pfade anpassen!)
    "distractor_configs": [
        {
            "path": "/Environment/Assets/Burning_Bush",  # Beispielpfad - anpassen!
            "x_range": [-15, 15],
            "y_range": [5, 30],
            "z_range": [0, 5],
            "scale_min": 0.3,
            "scale_max": 1.5
        },
        {
            "path": "/Environment/Assets/Agave",  # Beispielpfad - anpassen!
            "x_range": [-20, 20],
            "y_range": [8, 35],
            "z_range": [0, 3],
            "scale_min": 0.5,
            "scale_max": 2.0
        }
    ],
    
    # Kamera-Variationen
    "camera_config": {
        "path": "/Equipment/Kubota_M7/base_footprint/mainbody/Sensors/ZED_X/base_link/ZED_X/CameraLeft",
        "position_variation": 0.5  # Leichte Position-Variationen in Metern
    }
}

async def main():
    generator = AdvancedTrainingDataGenerator()
    await generator.generate_advanced_training_data(advanced_config)

if __name__ == "__main__":
    asyncio.ensure_future(main())