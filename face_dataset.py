import cv2
import os

# Initialisation de la caméra
cam = cv2.VideoCapture(0)
cam.set(3, 640)  # Largeur vidéo
cam.set(4, 480)  # Hauteur vidéo

# Charger le détecteur de visage
face_detector = cv2.CascadeClassifier("cascades/haarcascade_frontalface_alt.xml")

# Demander l'ID utilisateur (doit être un nombre)
while True:
    try:
        face_id = int(input("\n[INFO] Entrez l'ID utilisateur (nombre) et appuyez sur Entrée ==> "))
        break
    except ValueError:
        print("[ERREUR] Veuillez entrer un nombre valide.")

# Créer le dossier de stockage s'il n'existe pas
dataset_path = "visages/"
os.makedirs(dataset_path, exist_ok=True)

print("\n[INFO] Initialisation de la capture. Regardez la caméra...")
count = 0  # Nombre de photos prises

while True:
    ret, img = cam.read()
    if not ret:
        print("[ERROR] Échec de la capture vidéo")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100))

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        count += 1

        # Enregistrer l'image capturée avec le bon format
        image_path = f"{dataset_path}User.{face_id}.{count}.jpg"
        cv2.imwrite(image_path, gray[y:y+h, x:x+w])

        cv2.putText(img, f"Capture: {count}/30", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow('Capture de visage', img)

    if cv2.waitKey(100) & 0xFF == 27 or count >= 30:  # Quitter avec 'ESC' ou après 30 photos
        break

# Nettoyage
print("\n[INFO] Fin de la capture. Nettoyage en cours...")
cam.release()
cv2.destroyAllWindows()
