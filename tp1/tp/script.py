# TP01 : Traitement des images avec PIL
# Nom : Lachheb Eya
# Classe : SSIRF-F


from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import matplotlib.pyplot as plt
import os

# Création du dossier results
os.makedirs("results", exist_ok=True)

# Charger l'image
img = Image.open(r"C:\Users\Lenovo\Desktop\biometrie\tp1\tp\image_originale.jpg")

# PARTIE 1 — Lecture et affichage de l’image originale
plt.figure()
plt.imshow(img)
plt.axis("off")
plt.title("Image originale")
plt.show()

img.save("tp1/results/image_originale.png")

# Objectif :
# Charger et afficher l’image originale.
# Effet observé :
# L’image s’affiche sans modification.


# PARTIE 2 — Redimensionnement

img_petite = img.resize((300, 200))

plt.figure()
plt.subplot(1,2,1)
plt.imshow(img)
plt.axis("off")
plt.title("Originale")

plt.subplot(1,2,2)
plt.imshow(img_petite)
plt.axis("off")
plt.title("Redimensionnée")

plt.show()

img_petite.save("tp1/results/image_redimensionnee.png")

# Objectif :
# Modifier la taille de l’image.
# Effet observé :
# L’image devient plus petite et peut être déformée selon les dimensions choisies.


# PARTIE 3 — Ajustement de la luminosité

img_claire = ImageEnhance.Brightness(img).enhance(1.5)

plt.figure()
plt.subplot(1,2,1)
plt.imshow(img)
plt.axis("off")
plt.title("Originale")

plt.subplot(1,2,2)
plt.imshow(img_claire)
plt.axis("off")
plt.title("Plus claire")

plt.show()

img_claire.save("tp1/results/image_luminosite_augmente.png")

# Objectif :
# Augmenter la luminosité de l’image.
# Effet observé :
# L’image devient plus claire.

# PARTIE 4 — Conversion en niveaux de gris


gris = img.convert("L")

plt.figure()
plt.subplot(1,2,1)
plt.imshow(img)
plt.axis("off")
plt.title("Couleur")

plt.subplot(1,2,2)
plt.imshow(gris, cmap="gray")
plt.axis("off")
plt.title("Gris")

plt.show()

gris.save("tp1/results/image_gris.png")

# Objectif :
# Transformer l’image couleur en image en niveaux de gris.
# Effet observé :
# Les couleurs disparaissent et sont remplacées par des nuances de gris.

# PARTIE 5 — Binarisation

binaire = gris.point(lambda x: 0 if x < 128 else 255)

plt.figure()
plt.subplot(1,2,1)
plt.imshow(gris, cmap="gray")
plt.axis("off")
plt.title("Gris")

plt.subplot(1,2,2)
plt.imshow(binaire, cmap="gray")
plt.axis("off")
plt.title("Binaire")

plt.show()

binaire.save("tp1/results/image_binarisee.png")

# Objectif :
# Transformer l’image grise en image noire et blanche selon un seuil.
# Effet observé :
# Les pixels deviennent soit noirs soit blancs.

# PARTIE 6 — Détection des contours


contours = gris.filter(ImageFilter.FIND_EDGES)

plt.figure()
plt.subplot(1,2,1)
plt.imshow(gris, cmap="gray")
plt.axis("off")
plt.title("Gris")

plt.subplot(1,2,2)
plt.imshow(contours, cmap="gray")
plt.axis("off")
plt.title("Contours")

plt.show()

contours.save("tp1/results/image_contours.png")

# Objectif :
# Détecter les contours présents dans l’image.
# Effet observé :
# Les bords des objets apparaissent plus visibles.


# PARTIE 7 — Flou gaussien


flou = img.filter(ImageFilter.GaussianBlur(3))

plt.figure()
plt.subplot(1,2,1)
plt.imshow(img)
plt.axis("off")
plt.title("Originale")

plt.subplot(1,2,2)
plt.imshow(flou)
plt.axis("off")
plt.title("Flou gaussien")

plt.show()

flou.save("tp1/results/image_flou_gaussien.png")

# Objectif :
# Appliquer un flou pour réduire les détails.
# Effet observé :
# L’image devient plus lisse et moins nette.

# PARTIE 8 — Histogramme


plt.figure()
plt.plot(gris.histogram())
plt.title("Histogramme")
plt.xlim(0,255)
plt.show()

# Objectif :
# Visualiser la distribution des niveaux de gris.
# Effet observé :
# Le graphique montre la fréquence des pixels pour chaque intensité.

# PARTIE 9 — Égalisation de l’histogramme


egalise = ImageOps.equalize(gris)

plt.figure()
plt.subplot(1,2,1)
plt.imshow(gris, cmap="gray")
plt.axis("off")
plt.title("Gris")

plt.subplot(1,2,2)
plt.imshow(egalise, cmap="gray")
plt.axis("off")
plt.title("Égalisé")

plt.show()

egalise.save("tp1/results/image_egalisee.png")

# Objectif :
# Améliorer le contraste de l’image.
# Effet observé :
# Les détails deviennent plus visibles grâce à une meilleure répartition des intensités.

print("TP terminé ! Vérifiez le dossier results.")