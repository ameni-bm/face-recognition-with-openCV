import cv2
import numpy as np
import os
from PIL import Image

# Dossier contenant les images d'entraînement
dataset_path = 'visages'
recognizer = cv2.face.LBPHFaceRecognizer_create(radius=2, neighbors=8, grid_x=8, grid_y=8)

# Charger le détecteur de visage
faceCascade = cv2.CascadeClassifier("cascades/haarcascade_frontalface_alt.xml")

# Fonction pour obtenir les images et labels
def get_images_and_labels(dataset_path):
    image_paths = [os.path.join(dataset_path, f) for f in os.listdir(dataset_path)]
    face_samples = []
    ids = []

    for image_path in image_paths:
        filename = os.path.basename(image_path)  # Get only the filename
        parts = filename.split(".")  # Split by "."

        if len(parts) < 3:
            print(f"[WARNING] Nom de fichier invalide ignoré: {filename}")
            continue  # Skip incorrect file formats

        id = int(parts[1])  # Extract ID correctly

        gray_image = Image.open(image_path).convert('L')  # Convertir en niveau de gris
        image_np = np.array(gray_image, 'uint8')

        # Appliquer l'égalisation d'histogramme
        image_np = cv2.equalizeHist(image_np)

        faces = faceCascade.detectMultiScale(image_np)

        for (x, y, w, h) in faces:
            face_samples.append(image_np[y:y+h, x:x+w])
            ids.append(id)

    return face_samples, ids

print("[INFO] Entraînement du modèle...")
faces, ids = get_images_and_labels(dataset_path)
recognizer.train(faces, np.array(ids))

# Sauvegarde du modèle
recognizer.write('trainer/trainer.yml')
print("[INFO] Modèle entraîné et sauvegardé !")
