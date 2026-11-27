from PIL import Image

# Charger l'image
image = Image.open("data/cvs/CV_TEST_1.png")

# Convertir l'image en RGB
image = image.convert("RGB")

# Enregistrer l'image dans un fichier PDF
image.save("data/cvs/cv_scanned.pdf")

print("PDF scanné créé avec succès !")