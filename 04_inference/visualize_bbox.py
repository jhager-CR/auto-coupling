import cv2
import pandas as pd
import os

# Pfade
csv_path = "./data/Model_Detektor+Poseregressor/Trainingpic_with_annotators_17/annotations_all.csv"
img_dir = "./data/Model_Detektor+Poseregressor/Trainingpic_with_annotators_17"
output_dir = "./data/Model_Detektor+Poseregressor/Trainingpic_with_annotators_17/bbox_visualizations"

# Output-Ordner erstellen
os.makedirs(output_dir, exist_ok=True)

# CSV laden
df = pd.read_csv(csv_path)

print(f"Verarbeite {len(df)} Bilder...")

# Durch alle Zeilen iterieren
for idx, row in df.iterrows():
    # Bild laden
    img_path = os.path.join(img_dir, row['image'])
    if not os.path.exists(img_path):
        print(f"Bild nicht gefunden: {img_path}")
        continue
    
    img = cv2.imread(img_path)
    if img is None:
        print(f"Konnte Bild nicht laden: {img_path}")
        continue
    
    # Bounding Box zeichnen (grün, Dicke 2)
    cv2.rectangle(img, 
                  (int(row['x_min']), int(row['y_min'])), 
                  (int(row['x_max']), int(row['y_max'])), 
                  (0, 255, 0), 2)
    
    # Optional: Label hinzufügen
    label = f"a_frame_female"
    cv2.putText(img, label, 
                (int(row['x_min']), int(row['y_min']) - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Speichern
    output_filename = f"bbox_{row['image']}"
    output_path = os.path.join(output_dir, output_filename)
    cv2.imwrite(output_path, img)
    
    # Progress alle 100 Bilder
    if (idx + 1) % 100 == 0:
        print(f"Verarbeitet: {idx + 1}/{len(df)}")

print(f"Fertig! Alle Bilder mit Bounding Boxes gespeichert in: {output_dir}")