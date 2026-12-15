# save as: build_yolo_dataset.py
import os
import csv
import random
import shutil
from pathlib import Path
from PIL import Image

def read_csv_rows(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows

def to_yolo_bbox(xmin, ymin, xmax, ymax, W, H):
    # YOLO expects normalized [x_center, y_center, w, h]
    x_center = (xmin + xmax) / 2.0 / W
    y_center = (ymin + ymax) / 2.0 / H
    w = (xmax - xmin) / W
    h = (ymax - ymin) / H
    # clamp to [0,1]
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))
    return x_center, y_center, w, h

def build_yolo_dataset(
    input_dirs,
    output_dir,
    val_frac=0.1,
    seed=42,
    accepted_class="a_frame_female"
):
    random.seed(seed)
    output_dir = Path(output_dir)
    img_train = output_dir / "images" / "train"
    img_val = output_dir / "images" / "val"
    lbl_train = output_dir / "labels" / "train"
    lbl_val = output_dir / "labels" / "val"
    for p in [img_train, img_val, lbl_train, lbl_val]:
        p.mkdir(parents=True, exist_ok=True)

    # Sammle alle Einträge
    entries = []
    for d in input_dirs:
        d = Path(d)
        csv_path = d / "annotations_all.csv"
        if not csv_path.exists():
            print(f"Warnung: CSV nicht gefunden: {csv_path}")
            continue
        rows = read_csv_rows(csv_path)
        for row in rows:
            if row.get("type","").strip() != accepted_class:
                continue
            img_name = row["image"].strip()
            img_path = d / img_name
            if not img_path.exists():
                print(f"Warnung: Bild fehlt: {img_path}")
                continue
            try:
                xmin = int(float(row["x_min"]))
                ymin = int(float(row["y_min"]))
                xmax = int(float(row["x_max"]))
                ymax = int(float(row["y_max"]))
                # Pose optional für späteren Regessor; hier nicht gebraucht
            except Exception as e:
                print(f"Zeile übersprungen (BBox-Parse-Fehler): {row} | {e}")
                continue
            entries.append({
                "dir": str(d),
                "img_name": img_name,
                "img_path": str(img_path),
                "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax
            })

    print(f"Gesamt verwendbare Einträge: {len(entries)}")
    random.shuffle(entries)
    n_val = max(1, int(len(entries) * val_frac))
    val_set = set(id(entry) for entry in entries[:n_val])

    # Kopieren + YOLO-Labels schreiben
    for entry in entries:
        img_path = Path(entry["img_path"])
        try:
            with Image.open(img_path) as im:
                W, H = im.size
        except Exception as e:
            print(f"Bild kann nicht geöffnet werden, übersprungen: {img_path} | {e}")
            continue
        x_center, y_center, w, h = to_yolo_bbox(entry["xmin"], entry["ymin"], entry["xmax"], entry["ymax"], W, H)
        # Zielpfade
        split = "val" if id(entry) in val_set else "train"
        img_dst_dir = img_val if split == "val" else img_train
        lbl_dst_dir = lbl_val if split == "val" else lbl_train

        # Dateiname ohne Ext für Label
        stem = img_path.stem
        ext = img_path.suffix.lower()
        img_dst_path = img_dst_dir / f"{stem}{ext}"
        label_dst_path = lbl_dst_dir / f"{stem}.txt"

        # Bild kopieren
        shutil.copy2(str(img_path), str(img_dst_path))
        # Label schreiben (eine Zeile, Klasse 0)
        with open(label_dst_path, "w", encoding="utf-8") as f:
            f.write(f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")

    # data.yaml schreiben
    data_yaml = output_dir / "data.yaml"
    with open(data_yaml, "w", encoding="utf-8") as f:
        f.write(f"path: {output_dir.as_posix()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("nc: 1\n")
        f.write("names: [\"a_frame_female\"]\n")

    print(f"Fertig. YOLO Dataset liegt in: {output_dir}")
    print(f"Train images: {len(list(img_train.glob('*.*')))} | Val images: {len(list(img_val.glob('*.*')))}")
    print(f"data.yaml: {data_yaml}")

if __name__ == "__main__":
    input_dirs = [
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_1.0",
        #r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_1.1",
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_2.0",
        #r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_2.1",
    ]
    output_dir = r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\YOLO_a_frame_female_objcoordinates(1.0,2.0)"
    build_yolo_dataset(input_dirs, output_dir, val_frac=0.1, seed=42)