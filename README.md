# Face Recognition with OpenCV

A face recognition system built with Python and OpenCV that detects, captures, and recognizes faces using Haar Cascades and LBPH (Local Binary Patterns Histograms) algorithm.

## Features

- **Face Detection**: Detects faces, eyes, and smiles in real-time using Haar Cascade classifiers
- **Face Dataset Capture**: Captures images of faces from webcam for training
- **Face Training**: Trains the recognizer model on captured face images
- **Face Recognition**: Identifies and recognizes faces from webcam feed or images

## Project Structure

```
face-recognition-with-openCV/
├── detector.py          # Face detection module
├── face_dataset.py      # Captures face images from webcam
├── recognizer.py        # Recognizes faces from images or webcam
├── train.py             # Trains the face recognizer model
├── cascades/            # Haar Cascade XML files
│   ├── haarcascade_frontalface_alt.xml
│   ├── haarcascade_eye.xml
│   └── haarcascade_smile.xml
├── trainer/             # Trained model storage
│   └── trainer.yml      # Trained LBPH recognizer model
└── visages/             # Face dataset (images for training)
```

## Requirements

- Python 3.x
- OpenCV (`opencv-python` and `opencv-contrib-python`)
- NumPy
- Pillow

Install dependencies:
```bash
pip install opencv-python opencv-contrib-python numpy pillow
```

## Usage

### 1. Capture Face Dataset

Run to capture 30 face images for a user:
```bash
python face_dataset.py
```
- Enter a numeric user ID when prompted
- Face images will be saved to `visages/` folder

### 2. Train the Recognizer

Run to train the model on captured images:
```bash
python train.py
```
- Creates a trained model in `trainer/trainer.yml`

### 3. Recognize Faces

Run for real-time face recognition:
```bash
python recognizer.py
```
- Displays recognized faces with their IDs and confidence scores

### 4. Detect Faces

Run for face detection features:
```bash
python detector.py
```

## How It Works

1. **Dataset Capture**: `face_dataset.py` uses your webcam to capture face images with consistent formatting
2. **Face Detection**: Uses Haar Cascade classifiers to locate faces, eyes, and smiles
3. **Model Training**: `train.py` trains an LBPH face recognizer on the captured images
4. **Face Recognition**: `recognizer.py` matches detected faces against the trained model

## Notes

- Ensure good lighting when capturing face images
- Capture at least 20-30 images per person for better accuracy
- The trained model is saved in `trainer.yml` and reused for recognition
- Press ESC to exit any running script

