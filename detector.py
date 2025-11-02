import cv2
import sys

def load_cascades():
    face_cascade = cv2.CascadeClassifier("cascades/haarcascade_frontalface_alt.xml")
    eye_cascade = cv2.CascadeClassifier("cascades/haarcascade_eye.xml")
    smile_cascade = cv2.CascadeClassifier("cascades/haarcascade_smile.xml")
    
    if face_cascade.empty() or eye_cascade.empty() or smile_cascade.empty():
        print("[ERROR] Could not load Haar cascades. Check the file paths.")
        sys.exit(1)
    
    return face_cascade, eye_cascade, smile_cascade

def detect_faces(image, face_cascade, eye_cascade, smile_cascade):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50))
    
    detected_faces = []
    for (x, y, w, h) in faces:
        face_region = image[y:y+h, x:x+w]
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = image[y:y+h, x:x+w]
        
        # Detect eyes
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(20, 20))
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
        
        # Detect smile
        smiles = smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.7, minNeighbors=20, minSize=(25, 25))
        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(roi_color, (sx, sy), (sx+sw, sy+sh), (0, 255, 255), 2)
        
        detected_faces.append((x, y, w, h, face_region))
    
    return detected_faces

if __name__ == "__main__":
    face_cascade, eye_cascade, smile_cascade = load_cascades()
    cam = cv2.VideoCapture(0)
    cam.set(3, 640)
    cam.set(4, 480)
    
    while True:
        ret, img = cam.read()
        if not ret:
            print("[ERROR] Failed to capture image")
            break
        
        faces = detect_faces(img, face_cascade, eye_cascade, smile_cascade)
        for (x, y, w, h, _) in faces:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        cv2.imshow("Face Detection", img)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    
    cam.release()
    cv2.destroyAllWindows()
