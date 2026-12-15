import torch
import cv2
import numpy as np
import os
import json
import csv
import argparse
import math
from pathlib import Path
import torch.nn as nn
from ultralytics import YOLO
from torchvision import transforms
import torchvision.models as models
from PIL import Image

class PoseHead(nn.Module):
    def __init__(self, in_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(inplace=True),
            nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 5)  # x, y, z, sin(yaw), cos(yaw)
        )
    def forward(self, f): 
        return self.net(f)

class PoseRegressor(nn.Module):
    """
    Pose Regressor basierend auf ResNet18 - exakt wie im Training
    """
    def __init__(self):
        super().__init__()
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(m.children())[:-1])  # -> Bx512x1x1
        self.head = PoseHead(512)
  
    def forward(self, x):
        f = self.backbone(x).flatten(1)
        return self.head(f)

class DetectionPoseRegressorInference:
    def __init__(self, detector_path, pose_regressor_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Verwende Device: {self.device}")
      
        # YOLO Detector laden
        print(f"Lade YOLO Detector: {detector_path}")
        self.detector = YOLO(detector_path)
      
        # Pose Regressor laden
        print(f"Lade Pose Regressor: {pose_regressor_path}")
        self.pose_regressor = PoseRegressor()
      
        # Lade die Gewichte
        checkpoint = torch.load(pose_regressor_path, map_location=self.device)
      
        # Verschiedene Checkpoint-Formate handhaben
        if 'model_state_dict' in checkpoint:
            self.pose_regressor.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            self.pose_regressor.load_state_dict(checkpoint['state_dict'])
        else:
            # Direktes state_dict
            self.pose_regressor.load_state_dict(checkpoint)
      
        self.pose_regressor.to(self.device)
        self.pose_regressor.eval()
      
        # Transform für Pose Regressor (anpassen an dein Training!)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Anpassen an deine Eingabegröße
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])  # ImageNet Normalisierung
        ])
      
        print("Modelle erfolgreich geladen!")
  
    def detect_objects(self, image):
        """
        Führt Objektdetektion mit YOLO aus
        Returns: Liste von Bounding Boxes [x1, y1, x2, y2, confidence, class]
        """
        results = self.detector(image)
      
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extrahiere Box-Koordinaten
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                  
                    # Filtere nach Klasse (anpassen an deine Klassen-IDs)
                    # Annahme: a_frame_female hat class_id = 0
                    if class_id == 0 and confidence > 0.5:  # Confidence-Threshold anpassen
                        detections.append([x1, y1, x2, y2, confidence, class_id])
      
        return detections
  
    def crop_and_preprocess(self, image, bbox, pad=0.10):
        """
        Croppt Bounding Box aus Bild mit Padding und preprocesst für Pose Regressor
        Exakt wie im Training-Code
        """
        H, W = image.shape[:2]
        x1, y1, x2, y2 = map(int, bbox[:4])
      
        # Clamp der BBox, falls out-of-range
        x1 = max(0, min(x1, W-1))
        x2 = max(0, min(x2, W-1))
        y1 = max(0, min(y1, H-1))
        y2 = max(0, min(y2, H-1))
        if x2 < x1: x2 = x1
        if y2 < y1: y2 = y1

        w = x2 - x1 + 1
        h = y2 - y1 + 1
        px = int(pad * w)
        py = int(pad * h)
        x0 = max(0, x1 - px)
        y0 = max(0, y1 - py)
        x1_pad = min(W-1, x2 + px)
        y1_pad = min(H-1, y2 + py)

        # Crop mit Padding
        cropped = image[y0:y1_pad+1, x0:x1_pad+1]
      
        # Zu PIL konvertieren
        cropped_pil = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
      
        # Transform anwenden
        tensor = self.transform(cropped_pil).unsqueeze(0)  # Batch dimension hinzufügen
      
        return tensor.to(self.device)
  
    def predict_pose(self, cropped_tensor):
        """
        Schätzt Pose mit dem Pose Regressor
        Output: x, y, z, sin(yaw), cos(yaw) -> konvertiere zu x, y, z, yaw_deg
        """
        with torch.no_grad():
            pose_pred = self.pose_regressor(cropped_tensor)
            pose = pose_pred.cpu().numpy()[0]  # Entferne Batch dimension
      
        # Extrahiere x, y, z, sin(yaw), cos(yaw)
        x, y, z = pose[0], pose[1], pose[2]
        sin_yaw, cos_yaw = pose[3], pose[4]
      
        # Konvertiere sin/cos zurück zu Yaw in Grad
        yaw_rad = math.atan2(sin_yaw, cos_yaw)
        yaw_deg = math.degrees(yaw_rad)
      
        return {
            'x': float(x),
            'y': float(y), 
            'z': float(z),
            'yaw': float(yaw_deg)
        }
  
    def process_image(self, image_path):
        """
        Verarbeitet ein einzelnes Bild: Detection + Pose Regression
        """
        # Bild laden
        image = cv2.imread(image_path)
        if image is None:
            print(f"Konnte Bild nicht laden: {image_path}")
            return None
      
        # Objektdetektion
        detections = self.detect_objects(image)
      
        if not detections:
            print(f"Keine Objekte in {os.path.basename(image_path)} detektiert")
            return None
      
        # Nimm die beste Detektion (höchste Confidence)
        best_detection = max(detections, key=lambda x: x[4])
      
        # Crop und preprocess
        cropped_tensor = self.crop_and_preprocess(image, best_detection)
      
        # Pose schätzen
        pose = self.predict_pose(cropped_tensor)
      
        result = {
            'image': os.path.basename(image_path),
            'bbox': [float(x) for x in best_detection[:4]],
            'confidence': float(best_detection[4]),
            'x': pose['x'],
            'y': pose['y'],
            'z': pose['z'],
            'yaw': pose['yaw']
        }
      
        return result
  
    def process_directory(self, input_dir, output_dir):
        """
        Verarbeitet alle Bilder in einem Verzeichnis
        """
        os.makedirs(output_dir, exist_ok=True)
      
        # Alle PNG-Dateien finden
        image_files = list(Path(input_dir).glob('*.png')) + list(Path(input_dir).glob('*.jpg'))
      
        print(f"Verarbeite {len(image_files)} Bilder...")
      
        results = []
        successful = 0
      
        for i, image_path in enumerate(image_files):
            print(f"Verarbeite {i+1}/{len(image_files)}: {image_path.name}")
          
            result = self.process_image(str(image_path))
          
            if result:
                # Einzelnes JSON pro Bild speichern
                json_path = os.path.join(output_dir, f"{image_path.stem}_result.json")
                with open(json_path, 'w') as f:
                    json.dump(result, f, indent=2)
              
                results.append(result)
                successful += 1
          
            # Progress alle 10 Bilder
            if (i + 1) % 10 == 0:
                print(f"Fortschritt: {i+1}/{len(image_files)} ({successful} erfolgreich)")
      
        # Gesamtergebnisse speichern
        summary_path = os.path.join(output_dir, 'all_results.json')
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2)
      
        # CSV-Datei erstellen
        csv_path = os.path.join(output_dir, 'predictions_detector+poseregressor.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # Header schreiben
            writer.writerow(['testimage_name', 'confidence', 'x', 'y', 'z', 'yaw'])
            # Daten schreiben
            for result in results:
                writer.writerow([
                    result['image'],
                    result['confidence'],
                    result['x'],
                    result['y'],
                    result['z'],
                    result['yaw']
                ])
      
        print(f"Verarbeitung abgeschlossen: {successful}/{len(image_files)} Bilder erfolgreich")
        print(f"Ergebnisse gespeichert in: {output_dir}")
        print(f"JSON: {summary_path}")
        print(f"CSV: {csv_path}")
      
        return results

def main():
    parser = argparse.ArgumentParser(description='Detection + Pose Regression Inference')
    parser.add_argument('--input', required=True, help='Input directory with images')
    parser.add_argument('--output', required=True, help='Output directory for results')
    parser.add_argument('--detector', required=True, help='Path to YOLO detector weights (.pt)')
    parser.add_argument('--pose_regressor', required=True, help='Path to pose regressor weights (.pt)')
    parser.add_argument('--device', default='cuda', help='Device to use (cuda/cpu)')
  
    args = parser.parse_args()
  
    # Inference-Objekt erstellen
    inference = DetectionPoseRegressorInference(
        detector_path=args.detector,
        pose_regressor_path=args.pose_regressor,
        device=args.device
    )
  
    # Verzeichnis verarbeiten
    results = inference.process_directory(args.input, args.output)
  
    print(f"Inference abgeschlossen! {len(results)} erfolgreiche Predictions.")

if __name__ == "__main__":
    main()