import torch
import cv2
import numpy as np
from SmallMapNet import SmallMapNet

MODEL_PATH = "minimap_icons_detector.pth"
CONFIDENCE_THRESHOLD = 0.5

def test_image(img_path):
    model = SmallMapNet()
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    
    # Inférence
    img_t = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        heatmap = model(img_t).squeeze().numpy()

    # Post-traitement : Trouver les pics
    # On cherche les zones où la heatmap est supérieure au seuil
    _, thresh = cv2.threshold(heatmap, CONFIDENCE_THRESHOLD, 1.0, cv2.THRESH_BINARY)
    thresh = (thresh * 255).astype(np.uint8)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    print(f"--- Détections dans {img_path} ---")
    for cnt in contours:
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            # Coordonnées sur la heatmap 128x128
            hx = int(M["m10"] / M["m00"])
            hy = int(M["m01"] / M["m00"])
            
            # Remise à l'échelle pour l'image d'origine
            abs_x = int((hx / 128) * w)
            abs_y = int((hy / 128) * h)
            
            print(f"Icone détectée en: X={abs_x}, Y={abs_y}")
            cv2.circle(img, (abs_x, abs_y), 10, (0, 0, 255), 2)

    cv2.imshow("Detection Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Remplace par le nom d'une de tes images
    test_image("minimap_images/votre_image_test.bmp")