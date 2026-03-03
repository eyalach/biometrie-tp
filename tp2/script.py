# TP02 : Reconnaissance d'empreinte digitale
# Nom : Lachheb Eya
# Classe : SSIRF-F
# Partie D - Méthode SSIM + contours

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter, ImageOps
from skimage.metrics import structural_similarity as compare_ssim


def preprocess(image_path: str) -> np.ndarray:
    """
    Prétraitement obligatoire pour la méthode SSIM
    """
    img = Image.open(image_path)
    img = img.convert("L")                      # gris
    img = img.resize((300, 300), Image.Resampling.LANCZOS)
    img = ImageOps.equalize(img)                # égalisation histogramme
    img = img.point(lambda p: 255 if p > 128 else 0)  # binarisation seuil 128
    img = img.filter(ImageFilter.FIND_EDGES)    # extraction contours
    return np.array(img, dtype=np.uint8)


def compare_two_prints(path1, path2, threshold=0.75):
    """
    Compare deux empreintes et retourne le score + décision
    """
    img1 = preprocess(path1)
    img2 = preprocess(path2)
    

    score = compare_ssim(img1, img2, data_range=255)
    
    if score >= threshold:
        decision = "ACCEPTÉE"
    else:
        decision = "REJETÉE"
    
    return score, decision, img1, img2



# ──MAIN───


if __name__ == "__main__":
    
    fichier1 = "tp2/empreinte_1.jpg"     
    fichier2 = "tp2/empreinte_2.jpg"

    
    if not os.path.exists(fichier1) or not os.path.exists(fichier2):
        print("Erreur : un des fichiers est introuvable")
        print("Vérifie les chemins/noms de fichiers")
    else:
        score, decision, img1_proc, img2_proc = compare_two_prints(fichier1, fichier2)
        
        print(f"Score SSIM      : {score:.4f}")
        print(f"Décision         : {decision}")
        print(f"Seuil utilisé   : 0.75")
        
    
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
        ax1.imshow(img1_proc, cmap="gray")
        ax1.set_title("Image 1 (contours)")
        ax1.axis("off")
        
        ax2.imshow(img2_proc, cmap="gray")
        ax2.set_title("Image 2 (contours)")
        ax2.axis("off")
        
        plt.suptitle(f"SSIM = {score:.4f}  →  {decision}", fontsize=14)
        plt.show()