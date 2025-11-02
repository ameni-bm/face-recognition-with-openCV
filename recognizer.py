import cv2
import numpy as np  
import os
from detector import detect_faces, load_cascades  # Import functions

# Charger le modèle d'entraînement
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer/trainer.yml')

font = cv2.FONT_HERSHEY_SIMPLEX

# Liste des noms correspondant aux ID des visages
names = ['None', 'Oumaima', 'Amani', 'Adim','Radhia' , 'Adam']  # Modifier selon tes fichiers

# Charger les cascades faciales
face_cascade, eye_cascade, smile_cascade = load_cascades()

# Initialiser la capture vidéo
cam = cv2.VideoCapture(0)
cam.set(3, 640)  # Largeur vidéo
cam.set(4, 480)  # Hauteur vidéo

while True:
    ret, img = cam.read()
    if not ret:
        print("[ERROR] Failed to capture image")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(img, face_cascade, eye_cascade, smile_cascade)  # ✅ Correct function call

    for (x, y, w, h, _) in faces:  # `_` ignores the `face_region` part
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        
        # Reconnaissance faciale
        id, confidence = recognizer.predict(roi_gray)

        if confidence < 100:
            id = names[id] if id < len(names) else "Inconnu"
            confidence_text = f"  {100 - confidence:.0f}%"
        else:
            id = "Inconnu"
            confidence_text = f"  {100 - confidence:.0f}%"
            cv2.putText(img, "Accès Refusé !", (x, y - 20), font, 1, (0, 0, 255), 2)

        cv2.putText(img, str(id), (x + 5, y - 5), font, 1, (255, 255, 255), 2)
        cv2.putText(img, confidence_text, (x + 5, y + h - 5), font, 1, (255, 255, 0), 1)

    cv2.imshow('Reconnaissance Faciale', img)

    key = cv2.waitKey(10) & 0xFF
    if key == ord('q') or cv2.getWindowProperty('Reconnaissance Faciale', cv2.WND_PROP_VISIBLE) < 1:
        break

# Fermer la caméra et les fenêtres
print("\n[INFO] Fermeture du programme...")
cam.release()
cv2.destroyAllWindows()
