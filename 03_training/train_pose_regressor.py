import os, csv, math, random
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
import torchvision.models as models
import platform

class CsvPoseDataset(Dataset):
    def __init__(self, csv_paths, root_dirs, img_size=224, pad=0.10, label_filter="a_frame_female"):
        self.samples = []
        self.root_dirs = [Path(d) for d in root_dirs]
        for csv_path in csv_paths:
            with open(csv_path, newline="", encoding="utf-8") as f:
                r = csv.DictReader(f)
                for row in r:
                    if row.get("type","").strip() != label_filter:
                        continue
                    try:
                        img_name = row["image"].strip()
                        xmin = int(float(row["x_min"]))
                        ymin = int(float(row["y_min"]))
                        xmax = int(float(row["x_max"]))
                        ymax = int(float(row["y_max"]))
                        px = float(row["pose_x"]); py = float(row["pose_y"]); pz = float(row["pose_z"])
                        yaw_deg = float(row["pose_yaw"])
                    except Exception as e:
                        print(f"Zeile übersprungen (Parse-Fehler): {row} | {e}")
                        continue
                    self.samples.append({
                        "img_name": img_name,
                        "bbox": (xmin,ymin,xmax,ymax),
                        "pose": (px,py,pz,yaw_deg)
                    })
        self.tx = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])
        self.pad = pad

    def _find_image(self, name):
        for rd in self.root_dirs:
            p = rd / name
            if p.exists():
                return p
        return None

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img_path = self._find_image(s["img_name"])
        if img_path is None:
            raise FileNotFoundError(f"Bild nicht gefunden: {s['img_name']}")
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        xmin, ymin, xmax, ymax = s["bbox"]

        # Clamp der BBox, falls mal out-of-range
        xmin = max(0, min(xmin, W-1))
        xmax = max(0, min(xmax, W-1))
        ymin = max(0, min(ymin, H-1))
        ymax = max(0, min(ymax, H-1))
        if xmax < xmin: xmax = xmin
        if ymax < ymin: ymax = ymin

        w = xmax - xmin + 1
        h = ymax - ymin + 1
        px = int(self.pad * w)
        py = int(self.pad * h)
        x0 = max(0, xmin - px)
        y0 = max(0, ymin - py)
        x1 = min(W-1, xmax + px)
        y1 = min(H-1, ymax + py)

        crop = img.crop((x0, y0, x1+1, y1+1))
        x = self.tx(crop)

        tx, ty, tz, yaw_deg = s["pose"]
        yaw = math.radians(yaw_deg)
        target = torch.tensor([tx, ty, tz, math.sin(yaw), math.cos(yaw)], dtype=torch.float32)
        return x, target

class PoseHead(nn.Module):
    def __init__(self, in_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(inplace=True),
            nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 5)
        )
    def forward(self, f): return self.net(f)

class PoseRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(m.children())[:-1])  # -> Bx512x1x1
        self.head = PoseHead(512)
    def forward(self, x):
        f = self.backbone(x).flatten(1)
        return self.head(f)

def pose_loss(pred, tgt, w_xyz=1.0, w_yaw=0.5):
    l_xyz = nn.SmoothL1Loss()(pred[:, :3], tgt[:, :3])
    pred_sc = pred[:, 3:5] / (pred[:, 3:5].norm(dim=1, keepdim=True) + 1e-6)
    tgt_sc = tgt[:, 3:5] / (tgt[:, 3:5].norm(dim=1, keepdim=True) + 1e-6)
    l_yaw = nn.SmoothL1Loss()(pred_sc, tgt_sc)
    return w_xyz*l_xyz + w_yaw*l_yaw

def train_pose_regressor(
    csv_paths,
    root_dirs,
    epochs=60,
    bs=32,
    lr=1e-3,
    device="cuda",
    img_size=224,
    pad=0.10,
    val_frac=0.1,
    seed=123
):
    full_ds = CsvPoseDataset(csv_paths, root_dirs, img_size=img_size, pad=pad)
    n = len(full_ds)
    if n < 2:
        raise RuntimeError(f"Zu wenige Samples ({n}) gefunden.")

    g = torch.Generator().manual_seed(seed)
    val_n = max(1, int(n*val_frac))
    tr_n = n - val_n
    ds_tr, ds_val = random_split(full_ds, [tr_n, val_n], generator=g)

    # Windows: weniger Worker, um Stabilität/Overhead zu reduzieren
    is_windows = platform.system().lower().startswith("win")
    num_workers_tr = 2 if not is_windows else 0
    num_workers_val = 1 if not is_windows else 0

    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=num_workers_tr, pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size=bs, shuffle=False, num_workers=num_workers_val)

    model = PoseRegressor().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best = float("inf")
    for ep in range(1, epochs+1):
        model.train()
        tr_loss = 0.0
        for x, tgt in dl_tr:
            x, tgt = x.to(device), tgt.to(device)
            pred = model(x)
            loss = pose_loss(pred, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item()*x.size(0)
        tr_loss /= len(dl_tr.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, tgt in dl_val:
                x, tgt = x.to(device), tgt.to(device)
                pred = model(x)
                loss = pose_loss(pred, tgt)
                val_loss += loss.item()*x.size(0)
        val_loss /= len(dl_val.dataset)
        sched.step()
        print(f"Epoch {ep}/{epochs} | train {tr_loss:.4f} | val {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), "pose_regressor_best.pt")

    print("Best val loss:", best)

if __name__ == "__main__":
    csvs = [
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_1.0\annotations_all.csv",
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_2.0\annotations_all.csv",
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_1.1\annotations_all.csv",
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_2.1\annotations_all.csv",
    ]
    roots = [
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_1.0",
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_2.0",
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_1.1",
        r"C:\projects\ac_trainingdata\Model_Detektor+Poseregressor\MDP1.objcoordinates\Trainingpic_with_annotators_objworldcoords_2.1",
    ]
    train_pose_regressor(csvs, roots, epochs=60, bs=32, lr=1e-3, device="cuda", img_size=224, pad=0.10)