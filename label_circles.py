import cv2
import os
import json
import numpy as np

# Configuration
INPUT_DIR = "minimap_images"
OUTPUT_DIR = "labels_json"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

class Labeler:
    def __init__(self, image_path):
        self.image_path = image_path
        self.filename = os.path.basename(image_path)
        self.img_orig = cv2.imread(image_path)
        
        self.circles = []  # Liste de [x, y, r]
        self.current_circle = None 
        self.is_drawing = False
        self.is_moving = False
        self.selected_idx = -1
        self.start_point = None

    def mouse_event(self, event, x, y, flags, param):
        # --- CLIC GAUCHE : CRÉATION ---
        if event == cv2.EVENT_LBUTTONDOWN:
            self.is_drawing = True
            self.start_point = (x, y)
            self.current_circle = [x, y, 0]

        elif event == cv2.EVENT_LBUTTONUP:
            if self.is_drawing:
                self.circles.append(self.current_circle)
                self.is_drawing = False
                self.current_circle = None

        # --- CLIC DROIT : DÉPLACEMENT ---
        elif event == cv2.EVENT_RBUTTONDOWN:
            for i in range(len(self.circles)-1, -1, -1):
                cx, cy, cr = self.circles[i]
                dist = np.sqrt((x - cx)**2 + (y - cy)**2)
                if dist <= cr:
                    self.is_moving = True
                    self.selected_idx = i
                    return 

        elif event == cv2.EVENT_RBUTTONUP:
            self.is_moving = False
            self.selected_idx = -1

        # --- MOUVEMENT ---
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.is_drawing:
                radius = int(np.sqrt((x - self.start_point[0])**2 + (y - self.start_point[1])**2))
                self.current_circle = [self.start_point[0], self.start_point[1], radius]
            
            elif self.is_moving and self.selected_idx != -1:
                self.circles[self.selected_idx][0] = x
                self.circles[self.selected_idx][1] = y

    def run(self):
        window_name = f"Labeler: {self.filename}"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self.mouse_event)

        while True:
            temp_img = self.img_orig.copy()
            
            # Affichage des cercles
            for i, (cx, cy, cr) in enumerate(self.circles):
                color = (255, 0, 0) if (self.is_moving and i == self.selected_idx) else (0, 255, 0)
                cv2.circle(temp_img, (cx, cy), cr, color, 2)
            
            # Affichage du cercle en cours de création
            if self.current_circle:
                cv2.circle(temp_img, (self.current_circle[0], self.current_circle[1]), 
                           self.current_circle[2], (0, 255, 255), 2)

            cv2.imshow(window_name, temp_img)
            key = cv2.waitKey(1) & 0xFF

            # --- CONTRÔLES CLAVIER ---
            
            # ESPACE : Sauvegarder et Suivant
            if key == ord(' '):
                self.save_labels()
                cv2.destroyWindow(window_name)
                return True 
            
            # RETOUR ARRIÈRE (Backspace) : Supprimer le dernier cercle
            elif key == 8: # Code ASCII pour Backspace
                if self.circles:
                    self.circles.pop()
                    print("Dernier cercle supprimé.")

            # ECHAP : Quitter
            elif key == 27:
                cv2.destroyAllWindows()
                return False 

    def save_labels(self):
        json_filename = os.path.splitext(self.filename)[0] + ".json"
        json_path = os.path.join(OUTPUT_DIR, json_filename)
        
        label_data = {
            "image_file": self.filename,
            "icons_count": len(self.circles),
            "labels": [{"x": c[0], "y": c[1], "radius": c[2]} for c in self.circles]
        }
        with open(json_path, 'w') as f:
            json.dump(label_data, f, indent=4)
        print(f"Match créé : {json_filename}")

def main():
    files = sorted([f for f in os.listdir(INPUT_DIR) if f.lower().endswith('.bmp')])
    if not files:
        print(f"Aucune image dans {INPUT_DIR}")
        return

    for f in files:
        if not Labeler(os.path.join(INPUT_DIR, f)).run():
            break

if __name__ == "__main__":
    main()