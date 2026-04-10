import mss
import cv2
import numpy as np
import os
from datetime import datetime

OUTPUT_FOLDER = "raw_screenshots"

def take_screenshot():
    # Créer le dossier s'il n'existe pas
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    with mss.mss() as sct:
        # Capture de l'écran principal (Monitor 1)
        # sct.grab est beaucoup plus rapide que les autres méthodes de capture
        img_raw = sct.grab(sct.monitors[1])
        
        # Conversion du format mss vers un tableau numpy exploitable par OpenCV
        img = np.array(img_raw)
        
        # Passage de BGRA (4 canaux) à BGR (3 canaux) pour OpenCV
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # Génération du nom de fichier avec timestamp précis
        dt = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        filepath = os.path.join(OUTPUT_FOLDER, f"shot_{dt}.bmp")
        
        # Sauvegarde de l'image
        cv2.imwrite(filepath, img)
        
        return filepath
    

if __name__ == "__main__":
    take_screenshot()