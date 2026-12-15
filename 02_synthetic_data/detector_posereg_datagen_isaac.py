import omni.kit.commands
import pxr
import numpy as np
import carb
import os
import asyncio
import omni.replicator.core as rep
from omni.isaac.core.utils.stage import get_current_stage
from pxr import Gf, Usd
import csv
import json
from PIL import Image
import shutil
import re
import math
import omni.usd

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def _longest_common_suffix_len(a: str, b: str) -> int:
    ra, rb = a[::-1], b[::-1]
    i, n = 0, min(len(ra), len(rb))
    while i < n and ra[i] == rb[i]:
        i += 1
    return i

def _is_pose_named_file(name: str) -> bool:
    # erlaubt: img_0001_x...png, mask_img_0001_x...png
    return bool(re.match(r"^(img_\d{4}_x.*\.png|mask_img_\d{4}_x.*\.png)$", name, re.IGNORECASE))

def _pre_cleanup_output_dir(output_dir: str, raw_dir: str):
    # Verschiebt ALLES außer pose-benannten Bildern und CSV in raw/
    for f in list(os.listdir(output_dir)):
        if f == "raw":
            continue
        if f.lower() == "annotations_all.csv":
            continue
        if _is_pose_named_file(f):
            continue
        src = os.path.join(output_dir, f)
        dst = os.path.join(raw_dir, f)
        if os.path.isfile(src):
            try:
                shutil.move(src, dst)
            except Exception as e:
                print(f"Vorab-Cleanup Warnung: {e}")

def normalize_angle_deg(a):
    a = (a + 180.0) % 360.0 - 180.0
    if a == 180.0:
        a = -180.0
    return float(a)

# === USD Transform Utilities ===
def get_world_xform_matrix(prim_or_path) -> Gf.Matrix4d:
    stage = omni.usd.get_context().get_stage()
    if isinstance(prim_or_path, Usd.Prim):
        prim = prim_or_path
    elif isinstance(prim_or_path, str):
        prim = stage.GetPrimAtPath(prim_or_path)
    else:
        raise TypeError(f"get_world_xform_matrix: unsupported type {type(prim_or_path)}")
    if not prim or not prim.IsValid():
        raise ValueError(f"get_world_xform_matrix: invalid prim for '{prim_or_path}'")
    return omni.usd.get_world_transform_matrix(prim)

def mat_to_yaw_deg_Zup(m: Gf.Matrix4d) -> float:
    # Yaw (Z-up) aus Rotationsmatrix: atan2(r10, r00)
    r00, r10 = m[0][0], m[1][0]
    yaw = math.degrees(math.atan2(r10, r00))
    return normalize_angle_deg(yaw)

def get_world_pose_from_prim(prim_path: str):
    """(x, y, z, yaw_deg) in Welt (USD-Z-up)"""
    M = get_world_xform_matrix(prim_path)
    t = M.ExtractTranslation()
    x, y, z = float(t[0]), float(t[1]), float(t[2])
    yaw = mat_to_yaw_deg_Zup(M)
    return x, y, z, yaw

class TrainingDataGenerator:
    def __init__(self):
        self.stage = get_current_stage()

    def randomize_implement_pose(self, implement_path, x_range, y_range, z_range, yaw_range):
        x = np.random.uniform(x_range[0], x_range[1])
        y = np.random.uniform(y_range[0], y_range[1])
        z = np.random.uniform(z_range[0], z_range[1])
        yaw_deg = float(np.random.uniform(yaw_range[0], yaw_range[1]))
        print(f"Set yaw: {yaw_deg:.3f}")

        omni.kit.commands.execute(
            "ChangeProperty",
            prop_path=f"{implement_path}.xformOp:translate",
            value=pxr.Gf.Vec3d(x, y, z),
            prev=None,
        )

        quat = Gf.Quatd(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw_deg).GetQuat())

        omni.kit.commands.execute(
            "ChangeProperty",
            prop_path=f"{implement_path}.xformOp:orient",
            value=quat,
            prev=None,
        )
        return x, y, z, yaw_deg

    def _collect_candidates(self, mapping_obj):
        # Liefert Liste: [{'id': int, 'prim_path': str}]
        cands = []
        def add(inst):
            if not isinstance(inst, dict):
                return
            pid = inst.get("id")
            pp = inst.get("prim_path") or inst.get("pathname") or inst.get("path")
            if pid is None or not pp:
                return
            try:
                pid = int(pid)
            except:
                return
            cands.append({"id": pid, "prim_path": str(pp)})
        if isinstance(mapping_obj, dict) and "instances" in mapping_obj:
            for inst in mapping_obj["instances"]:
                add(inst)
        elif isinstance(mapping_obj, list):
            for inst in mapping_obj:
                add(inst)
        elif isinstance(mapping_obj, dict):
            for _, v in mapping_obj.items():
                add(v)
        return cands

    def _find_instance_ids(self, mapping_obj, target_prim_path: str, target_hint: str | None, implement_path: str | None):
        candidates = self._collect_candidates(mapping_obj)
        if not candidates:
            return []

        # 1) bester Suffix-Match
        best = None
        best_score = -1
        tpp = target_prim_path or ""
        for c in candidates:
            pp = c["prim_path"]
            score = _longest_common_suffix_len(pp, tpp)
            if target_hint:
                if target_hint.lower() in os.path.basename(pp).lower():
                    score += 100
                elif target_hint.lower() in pp.lower():
                    score += 30
            if score > best_score:
                best = c
                best_score = score
        primary_ids = [best["id"]] if best_score >= 1 and best else []

        if primary_ids:
            return primary_ids  # direkter Treffer

        # 2) alle IDs mit Hint im Pfad
        hint_ids = []
        if target_hint:
            for c in candidates:
                pp = c["prim_path"]
                if target_hint.lower() in pp.lower():
                    hint_ids.append(c["id"])
        if hint_ids:
            return sorted(set(hint_ids))

        # 3) fallback: alles, was zum implement_path gehört
        impl_ids = []
        if implement_path:
            impl_key = os.path.normpath(implement_path).split("/")[-1].lower()
            for c in candidates:
                if impl_key in c["prim_path"].lower():
                    impl_ids.append(c["id"])
        if impl_ids:
            return sorted(set(impl_ids))

        return []

    def _load_mask_as_ids(self, mask_path):
        # Lädt die Maske robust. Falls RGB(A), verwende den R-Kanal.
        im = Image.open(mask_path)
        arr = np.array(im)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.dtype != np.uint8 and arr.dtype != np.uint16 and arr.dtype != np.int32:
            arr = arr.astype(np.int32)
        return arr

    def _colors_from_color_mapping(self, mapping: dict, target_prim_path: str, target_hint: str | None, implement_path: str | None):
        colors = []
        try:
            # Keys wie "(r, g, b, a)" → value ist prim_path
            best_score = -1
            best_color = None
            for k, v in mapping.items():
                if not isinstance(v, str):
                    continue
                score = _longest_common_suffix_len(v, target_prim_path or "")
                if target_hint:
                    if target_hint.lower() in os.path.basename(v).lower():
                        score += 100
                    elif target_hint.lower() in v.lower():
                        score += 30
                m = re.match(r"\((\d+)\,\s*(\d+)\,\s*(\d+)\,\s*(\d+)\)", str(k))
                if not m:
                    continue
                color = tuple(int(m.group(i)) for i in range(1, 5))
                if score > best_score:
                    best_score = score
                    best_color = color
                if score >= 1:
                    colors.append(color)

            # Fallback: implement_path im prim_path
            if not colors and implement_path:
                impl_key = os.path.normpath(implement_path).split("/")[-1].lower()
                for k, v in mapping.items():
                    if isinstance(v, str) and impl_key in v.lower():
                        m = re.match(r"\((\d+)\,\s*(\d+)\,\s*(\d+)\,\s*(\d+)\)", str(k))
                        if m:
                            colors.append(tuple(int(m.group(i)) for i in range(1, 5)))

            # Wenn nichts, aber es gibt einen besten Treffer, nimm ihn
            if not colors and best_color is not None:
                colors = [best_color]
        except Exception as e:
            print(f"Fehler beim Auswerten des Farb-Mappings: {e}")
            colors = []
        return colors

    def bbox_from_instance_mask(self, mask_path, mapping_path, target_prim_path, clamp_wh=None, min_area=0, target_hint=None, implement_path=None, semantics_mapping_path=None, label=None):
        if not os.path.exists(mask_path):
            print(f"Maske fehlt: {mask_path}")
            return None
        if not os.path.exists(mapping_path):
            print(f"Mapping fehlt: {mapping_path}")
            return None

        with open(mapping_path, "r") as f:
            mapping = json.load(f)

        # Fall A: ID-basiertes Mapping {"instances":[{id, prim_path}, ...]}
        if isinstance(mapping, dict) and "instances" in mapping:
            inst_ids = self._find_instance_ids(mapping, target_prim_path, target_hint, implement_path)

            # Semantik-Fallback, falls keine IDs gefunden
            if (not inst_ids) and semantics_mapping_path and os.path.exists(semantics_mapping_path):
                try:
                    with open(semantics_mapping_path, "r") as f:
                        sem = json.load(f)
                    wanted = set()
                    lab = (label or "").lower().strip()
                    hint = (target_hint or "").lower().strip()
                    for k, v in sem.items():
                        try:
                            vid = int(k)
                        except:
                            continue
                        cls = str(v).lower().strip()
                        if lab and cls == lab:
                            wanted.add(vid)
                        elif hint and hint in cls:
                            wanted.add(vid)
                    if wanted:
                        inst_ids = sorted(wanted)
                        print(f"Semantik-Fallback IDs: {inst_ids}")
                    else:
                        print("Semantik-Fallback: Keine passenden Klassenlabels gefunden.")
                except Exception as e:
                    print(f"Semantik-Mapping konnte nicht gelesen werden: {e}")

            if not inst_ids:
                print(f"Instance-ID(s) nicht gefunden für Prim='{target_prim_path}'. Versuche Hint/Fallback fehlgeschlagen.")
                return None

            mask = self._load_mask_as_ids(mask_path)
            sel = np.isin(mask, inst_ids)

        else:
            # Fall B: Farb-Mapping {"(r,g,b,a)": "prim_path", ...}
            colors = self._colors_from_color_mapping(mapping, target_prim_path, target_hint, implement_path)
            if not colors:
                print("Keine passenden Farben im Mapping gefunden – kann Box nicht berechnen.")
                return None
            img = Image.open(mask_path).convert("RGBA")
            mask_arr = np.array(img)
            sel = np.zeros(mask_arr.shape[:2], dtype=bool)
            for c in colors:
                sel_c = np.all(mask_arr == np.array(c, dtype=mask_arr.dtype), axis=-1)
                sel |= sel_c

        ys, xs = np.where(sel)
        if xs.size == 0:
            print("Ziel-Instanz(en) in der Maske nicht sichtbar.")
            return None

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        width = x_max - x_min + 1
        height = y_max - y_min + 1

        if width * height < min_area:
            print(f"Boxfläche {width*height} < min_area {min_area} – verwerfen.")
            return None

        if clamp_wh:
            W, H = clamp_wh
            x_min = max(0, min(x_min, W - 1))
            y_min = max(0, min(y_min, H - 1))
            x_max = max(0, min(x_max, W - 1))
            y_max = max(0, min(y_max, H - 1))
            width = x_max - x_min + 1
            height = y_max - y_min + 1

        return {
            "x_min": x_min, "y_min": y_min,
            "x_max": x_max, "y_max": y_max,
            "width": width, "height": height
        }

    def save_annotations_to_single_csv(self, csv_path, image_filename, bbox_data, pose_data, label="a_frame_female"):
        file_exists = os.path.isfile(csv_path)
        with open(csv_path, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            if not file_exists:
                writer.writerow(["image", "type", "x_min", "y_min", "x_max", "y_max", "width", "height", "pose_x", "pose_y", "pose_z", "pose_yaw"])
            writer.writerow([
                image_filename,
                label,
                bbox_data["x_min"], bbox_data["y_min"],
                bbox_data["x_max"], bbox_data["y_max"],
                bbox_data["width"], bbox_data["height"],
                round(pose_data["x"], 3), round(pose_data["y"], 3), round(pose_data["z"], 3), round(pose_data["yaw"], 2)
            ])
        print(f"Annotation hinzugefügt zu: {os.path.basename(csv_path)}")

    async def generate_training_data(self, config):
        stage = omni.usd.get_context().get_stage()
        root_layer = stage.GetRootLayer()
        stage.SetEditTarget(Usd.EditTarget(root_layer))

        print("Starte Trainingsdatengenerierung...")
        _ensure_dir(config["output_dir"])
        raw_dir = _ensure_dir(os.path.join(config["output_dir"], "raw"))

        # Alles, was evtl. schon im Ordner liegt, vorab in raw verschieben
        _pre_cleanup_output_dir(config["output_dir"], raw_dir)

        annotations_csv_path = os.path.join(config["output_dir"], "annotations_all.csv")
        successful_images = 0

        camera_path = config["camera_path"]
        stage = omni.usd.get_context().get_stage()
        camera_prim = stage.GetPrimAtPath(camera_path)
        if not camera_prim:
            carb.log_error(f"Kamera nicht gefunden: {camera_path}")
            return
        print("Current authoring layer:", stage.GetEditTarget().GetLayer().identifier)

        render_product = rep.create.render_product(camera_path, resolution=(config["width"], config["height"]))

        writer = rep.WriterRegistry.get("BasicWriter")
        writer.initialize(
            output_dir=config["output_dir"],
            rgb=True,
            bounding_box_2d_tight=False,
            instance_segmentation=True,
            frame_padding=0
        )
        writer.attach([render_product])

        for i in range(config["num_images"]):
            print(f"Generiere Bild {i+1}/{config['num_images']}")
            
            # Randomisiere Anbaugrubber_2 Position (wie bisher)
            x, y, z, yaw = self.randomize_implement_pose(
                config["implement_path"],
                config["x_range"], config["y_range"],
                config["z_range"], config["yaw_range"]
            )

            # NEUE LOGIK: Hole Weltkoordinaten des A_Frame_female_collision Prims
            aframe_world_coords = get_world_pose_from_prim(config["aframe_world_prim_path"])
            wx, wy, wz, wyaw = aframe_world_coords
            print(f"A_Frame_female Weltkoordinaten: x={wx:.3f}, y={wy:.3f}, z={wz:.3f}, yaw={wyaw:.1f}°")

            await omni.kit.app.get_app().next_update_async()
            await asyncio.sleep(1.2)

            before_files = set(f for f in os.listdir(config["output_dir"]) if (f.endswith(".png") or f.endswith(".json")))

            await rep.orchestrator.step_async()

            idx = None
            new_files = set()
            for _ in range(300):
                await asyncio.sleep(0.05)
                after_files = set(f for f in os.listdir(config["output_dir"]) if (f.endswith(".png") or f.endswith(".json")))
                new_files = after_files - before_files

                new_rgbs = [f for f in new_files if f.startswith("rgb_") and f.endswith(".png")]
                new_masks = [f for f in new_files if f.startswith("instance_segmentation_") and f.endswith(".png")]
                new_maps = [f for f in new_files if f.startswith("instance_segmentation_mapping_") and f.endswith(".json")]
                new_sems = [f for f in new_files if f.startswith("instance_segmentation_semantics_mapping_") and f.endswith(".json")]

                rgb_indices = {int(fn.split("_")[1].split(".")[0]) for fn in new_rgbs}
                mask_indices = {int(fn.split("_")[-1].split(".")[0]) for fn in new_masks}
                map_indices = {int(fn.split("_")[-1].split(".")[0]) for fn in new_maps}
                sem_indices = {int(fn.split("_")[-1].split(".")[0]) for fn in new_sems}

                common = rgb_indices.intersection(mask_indices).intersection(map_indices)
                # Wenn Semantik vorhanden ist, nur Indizes nehmen, die auch Semantik haben
                if sem_indices:
                    common = common.intersection(sem_indices)

                if common:
                    idx = max(common)
                    break

            if idx is None:
                print("Timeout: Keine passenden neuen RGB/Masken/Mapping-Dateien gefunden!")
                # Alles NEUE in raw verschieben
                for f in (new_files):
                    src = os.path.join(config["output_dir"], f)
                    if os.path.exists(src):
                        shutil.move(src, os.path.join(raw_dir, f))
                continue

            rgb_src = os.path.join(config["output_dir"], f"rgb_{idx}.png")
            mask_src = os.path.join(config["output_dir"], f"instance_segmentation_{idx}.png")
            map_src = os.path.join(config["output_dir"], f"instance_segmentation_mapping_{idx}.json")
            sem_src = os.path.join(config["output_dir"], f"instance_segmentation_semantics_mapping_{idx}.json")

            # 1) BBox aus Original-Dateien berechnen (mit ID-/Semantik-/Farb-Fallback)
            bbox_data = self.bbox_from_instance_mask(
                mask_path=mask_src,
                mapping_path=map_src,
                target_prim_path=config["boundingbox_prim_path"],
                clamp_wh=(config["width"], config["height"]),
                min_area=config.get("min_pixel_area", 0),
                target_hint=config.get("target_hint"),
                implement_path=config.get("implement_path"),
                semantics_mapping_path=sem_src if os.path.exists(sem_src) else None,
                label=config.get("label")
            )

            # 2) Ziel-Dateinamen MIT A_Frame_female Weltkoordinaten
            pose_name = f"img_{i+1:04d}_x{wx:.2f}_y{wy:.2f}_z{wz:.2f}_yaw{wyaw:.1f}.png"
            rgb_dst = os.path.join(config["output_dir"], pose_name)
            mask_dst = os.path.join(config["output_dir"], f"mask_{pose_name}")

            # 3) Umbenennen und im Hauptordner behalten
            if os.path.exists(rgb_src):
                os.rename(rgb_src, rgb_dst)
                print(f"RGB gespeichert als: {os.path.basename(rgb_dst)}")
            else:
                print(f"Achtung: Erwartetes RGB fehlt: {rgb_src}")

            if os.path.exists(mask_src):
                os.rename(mask_src, mask_dst)
                print(f"Maske gespeichert als: {os.path.basename(mask_dst)}")
            else:
                print(f"Achtung: Erwartete Maske fehlt: {mask_src}")

            # 4) CSV MIT A_Frame_female Weltkoordinaten
            if bbox_data:
                min_area = config.get("min_pixel_area", 0)
                max_area = int(config.get("max_pixel_area_frac", 0.3) * config["width"] * config["height"])
                area = bbox_data["width"] * bbox_data["height"]
                if area < min_area or area > max_area:
                    print(f"Boxfläche {area} außerhalb [{min_area}, {max_area}] – CSV-Zeile übersprungen.")
                else:
                    # WICHTIG: Verwende A_Frame_female Weltkoordinaten für CSV
                    pose_row = {"x": wx, "y": wy, "z": wz, "yaw": wyaw}
                    self.save_annotations_to_single_csv(
                        annotations_csv_path,
                        os.path.basename(rgb_dst),
                        bbox_data,
                        pose_row,
                        label=config.get("label", "a_frame_female")
                    )
                    print(f"Bounding Box (final): {bbox_data}")
                    successful_images += 1
            else:
                print("Warnung: Keine gültige Bounding Box erhalten – CSV-Zeile wird NICHT geschrieben.")

            # 5) Nur die in DIESEM Schritt neu entstandenen Dateien aufräumen
            keep_set = {os.path.basename(rgb_dst), os.path.basename(mask_dst), "annotations_all.csv"}
            try:
                for f in list(new_files):
                    if f in keep_set:
                        continue
                    src = os.path.join(config["output_dir"], f)
                    if os.path.exists(src) and os.path.isfile(src):
                        shutil.move(src, os.path.join(raw_dir, f))
            except Exception as e:
                print(f"Move Warnung (Step-Cleanup): {e}")

        print(f"Datengenerierung abgeschlossen! {successful_images}/{config['num_images']} Bilder mit gültigen Boxen (CSV) erstellt.")
        print(f"Alle Annotationen gespeichert in: {annotations_csv_path}")

# Konfiguration – bitte Pfade anpassen
config = {
    "num_images": 10,
    "implement_path": "/Equipment/Anbaugrubber_2",
    "boundingbox_prim_path": "/Equipment/Anbaugrubber_2/base_footprint/visuals/A_Frame_Kat2_65_female_collision_scaled0001/a_frame_kat2_65_female_collisio_002/a_frame_kat2_65_female_collisio_002",
    
    # NEUER PFAD: A_Frame_female_collision für Weltkoordinaten
    "aframe_world_prim_path": "/Equipment/Anbaugrubber_2/base_footprint/mainbody/A_Frame_female_collision",
    
    "target_hint": "a_frame",
    "label": "a_frame_female",

    "camera_path": "/Equipment/Kubota_M7/base_footprint/mainbody/Sensors/ZED_X/base_link/ZED_X/CameraLeft",
    "output_dir": "./data/Trainingpic_with_annotators_objworldcoords_1.0",

    "x_range": [-7.0, -2.0],
    "y_range": [-3.0, 3.0],
    "z_range": [1.2, 2.0],
    "yaw_range": [-180, 180],

    "width": 960,
    "height": 600,

    "min_pixel_area": 300,
    "max_pixel_area_frac": 0.5,
}

async def main():
    generator = TrainingDataGenerator()
    await generator.generate_training_data(config)

if __name__ == "__main__":
    asyncio.ensure_future(main())