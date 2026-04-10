import torch
import torch.optim as optim
import cv2
import numpy as np
import os
import json
from SmallMapNet import SmallMapNet

# Config
IMG_DIR = "minimap_images"
JSON_DIR = "labels_json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def create_target_heatmap(labels, img_shape, target_size=128):
    heatmap = np.zeros((target_size, target_size), dtype=np.float32)
    for lbl in labels:
        # Normalisation des coordonnées
        nx = int((lbl['x'] / img_shape[1]) * target_size)
        ny = int((lbl['y'] / img_shape[0]) * target_size)
        # On dessine un point flou pour aider l'IA à apprendre
        cv2.circle(heatmap, (nx, ny), 3, 1.0, -1)
    return cv2.GaussianBlur(heatmap, (5, 5), 0)

def train():
    model = SmallMapNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()

    json_files = [f for f in os.listdir(JSON_DIR) if f.endswith('.json')]
    
    print(f"Entraînement sur {len(json_files)} images...")
    for epoch in range(50): # 50 époques
        total_loss = 0
        for jf in json_files:
            with open(os.path.join(JSON_DIR, jf)) as f:
                data = json.load(f)
            
            img = cv2.imread(os.path.join(IMG_DIR, data['image_file']))
            if img is None: continue
            
            # Préparation Input
            img_t = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE) / 255.0
            
            # Préparation Target
            target = create_target_heatmap(data['labels'], img.shape)
            target_t = torch.from_numpy(target).unsqueeze(0).to(DEVICE)

            # Optimisation
            optimizer.zero_grad()
            output = model(img_t)
            loss = criterion(output, target_t)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss/len(json_files):.6f}")

    torch.save(model.state_dict(), "minimap_icons_detector.pth")
    print("Modele sauvegardé !")

if __name__ == "__main__":
    train()