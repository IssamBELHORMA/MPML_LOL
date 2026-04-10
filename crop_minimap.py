# import cv2
# import numpy as np
# import os

# INPUT_ROOT = "raw_images"
# OUTPUT_ROOT = "minimap_images"
# C_SIZE = 500 

# def is_valid_minimap(crop):
#     """
#     Validation de contenu : Texture + Couleurs organiques (Vert, Bleu, Brun).
#     """
#     if crop is None or crop.size == 0: return False
    
#     # Test de Texture (Écart-type) pour ignorer les zones plates/HUD mort
#     if np.std(crop) < 22: return False
    
#     # Test de Couleurs Organiques (Signature visuelle de la carte)
#     hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
#     lower_map = np.array([10, 20, 20])
#     upper_map = np.array([90, 255, 200])
#     map_mask = cv2.inRange(hsv_crop, lower_map, upper_map)
    
#     map_pixel_ratio = np.count_nonzero(map_mask) / crop.size
    
#     # Seuil de 10% de pixels 'nature' pour confirmer qu'il s'agit de la minimap
#     return map_pixel_ratio >= 0.10

# def detect_minimap_v8_elite(zone, global_h):
#     """
#     Détecte le cadre du HUD et renvoie l'extraction si elle est valide.
#     """
#     if zone is None or zone.shape[0] < 50: return None
    
#     hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
#     # Masque pour la bordure dorée/grise du HUD
#     mask = cv2.inRange(hsv, np.array([0, 0, 40]), np.array([180, 80, 150]))
#     mask = cv2.dilate(mask, np.ones((5,5), np.uint8), iterations=1)
    
#     contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
#     for cnt in contours:
#         x, y, w, h = cv2.boundingRect(cnt)
#         ratio = float(w) / h
        
#         # Filtre géométrique : la zone doit être carrée et assez grande
#         if 0.85 < ratio < 1.25 and h > (global_h * 0.15):
#             # Marge de 2% pour capturer l'intérieur du cadre
#             m = int(w * 0.02)
#             temp_crop = zone[y+m : y+h-m, x+m : x+w-m]
            
#             if is_valid_minimap(temp_crop):
#                 return temp_crop
                
#     return None

# def process_folders():
#     for root, dirs, files in os.walk(INPUT_ROOT):
#         bmp_files = [f for f in files if f.lower().endswith('.bmp')]
#         if not bmp_files: continue
            
#         target_dir = os.path.join(OUTPUT_ROOT, os.path.relpath(root, INPUT_ROOT))
#         if not os.path.exists(target_dir): os.makedirs(target_dir)

#         for filename in bmp_files:
#             img = cv2.imread(os.path.join(root, filename))
#             if img is None: continue
            
#             h, w = img.shape[:2]
#             cs_h, cs_w = min(C_SIZE, h), min(C_SIZE, w)

#             # Priorité de recherche (Ordre décroissant de probabilité)
#             order = [
#                 ("BOT_R", img[h-cs_h:h, w-cs_w:w]),
#                 ("BOT_L", img[h-cs_h:h, 0:cs_w]),
#                 ("TOP_R", img[0:cs_h, w-cs_w:w]),
#                 ("TOP_L", img[0:cs_h, 0:cs_w])
#             ]

#             final_crop = None
#             found_corner = ""

#             for name, zone in order:
#                 crop = detect_minimap_v8_elite(zone, h)
#                 if crop is not None:
#                     final_crop = crop
#                     found_corner = name
#                     break # On s'arrête dès qu'un coin est validé (Logique V8)

#             if final_crop is not None:
#                 # Sauvegarde à la taille réelle détectée (pas de resize)
#                 cv2.imwrite(os.path.join(target_dir, filename), final_crop)
#                 print(f"Success [{found_corner}] {final_crop.shape[1]}x{final_crop.shape[0]} : {filename}")
#             else:
#                 print(f"ECHEC : {filename}")

# if __name__ == "__main__":
#     process_folders()


import cv2
import numpy as np
import os

INPUT_ROOT = "raw_images"
OUTPUT_ROOT = "minimap_images"
C_SIZE = 500 

def is_valid_minimap(crop):
    if crop is None or crop.size == 0: return False
    if np.std(crop) < 22: return False
    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lower_map = np.array([10, 20, 20])
    upper_map = np.array([90, 255, 200])
    map_mask = cv2.inRange(hsv_crop, lower_map, upper_map)
    return (np.count_nonzero(map_mask) / crop.size) >= 0.10

def detect_minimap_v8_elite(zone, global_h):
    """
    Renvoie les coordonnées (x, y, w, h) si validé, au lieu du crop.
    """
    if zone is None or zone.shape[0] < 50: return None
    
    hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 40]), np.array([180, 80, 150]))
    mask = cv2.dilate(mask, np.ones((5,5), np.uint8), iterations=1)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # On trie pour tester les plus gros carrés en premier (évite les zooms internes)
    if contours:
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        ratio = float(w) / h
        
        if 0.85 < ratio < 1.25 and h > (global_h * 0.15):
            # Validation sur le contenu interne
            m = int(w * 0.02)
            temp_crop = zone[y+m : y+h-m, x+m : x+w-m]
            
            if is_valid_minimap(temp_crop):
                # On renvoie les coordonnées brutes du cadre doré détecté
                return (x, y, w, h)
                
    return None

def process_folders():
    for root, dirs, files in os.walk(INPUT_ROOT):
        bmp_files = [f for f in files if f.lower().endswith('.bmp')]
        if not bmp_files: continue
            
        target_dir = os.path.join(OUTPUT_ROOT, os.path.relpath(root, INPUT_ROOT))
        if not os.path.exists(target_dir): os.makedirs(target_dir)

        for filename in bmp_files:
            img = cv2.imread(os.path.join(root, filename))
            if img is None: continue
            
            h_orig, w_orig = img.shape[:2]
            cs_h, cs_w = min(C_SIZE, h_orig), min(C_SIZE, w_orig)

            order = [
                ("BOT_R", img[h_orig-cs_h:h_orig, w_orig-cs_w:w_orig], w_orig-cs_w, h_orig-cs_h),
                ("BOT_L", img[h_orig-cs_h:h_orig, 0:cs_w], 0, h_orig-cs_h),
                ("TOP_R", img[0:cs_h, w_orig-cs_w:w_orig], w_orig-cs_w, 0),
                ("TOP_L", img[0:cs_h, 0:cs_w], 0, 0)
            ]

            final_crop = None
            found_corner = ""

            for name, zone, off_x, off_y in order:
                res = detect_minimap_v8_elite(zone, h_orig)
                if res:
                    x, y, w, h = res
                    # On retourne sur l'IMAGE ORIGINALE sans la limite de C_SIZE
                    abs_x, abs_y = off_x + x, off_y + y
                    
                    # Extension optionnelle : on prend 5px de plus pour le bord noir
                    # sans risquer de faux positif de détection
                    ext = 5 
                    y1, y2 = max(0, abs_y - ext), min(h_orig, abs_y + h + ext)
                    x1, x2 = max(0, abs_x - ext), min(w_orig, abs_x + w + ext)
                    
                    final_crop = img[y1:y2, x1:x2]
                    found_corner = name
                    break 

            if final_crop is not None:
                cv2.imwrite(os.path.join(target_dir, filename), final_crop)
                print(f"Success [{found_corner}] {final_crop.shape[1]}x{final_crop.shape[0]} : {filename}")
            else:
                print(f"ECHEC : {filename}")

if __name__ == "__main__":
    process_folders()