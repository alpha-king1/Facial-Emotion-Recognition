import os
import numpy as np
import cv2
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from sklearn.preprocessing import LabelEncoder
import joblib
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D

# Setup EfficientNetB0 feature extractor
base_model = EfficientNetB0(include_top=False, input_shape=(224, 224, 3), weights="imagenet")
model = Model(inputs=base_model.input, outputs=GlobalAveragePooling2D()(base_model.output))

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Define valid emotion classes (lock to 5 classes only)
valid_classes = ['angry', 'happy', 'neutral', 'sad', 'surprise']

def detect_and_crop_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
    if len(faces) == 0:
        return None
    x, y, w, h = faces[0]
    face = image[y:y+h, x:x+w]
    return face

def preprocess_folder(folder_path):
    images, labels = [], []
    for emotion in os.listdir(folder_path):
        if emotion not in valid_classes:
            continue
        emotion_path = os.path.join(folder_path, emotion)
        if not os.path.isdir(emotion_path):
            continue
        for img_file in os.listdir(emotion_path):
            img_path = os.path.join(emotion_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            face = detect_and_crop_face(img)
            if face is None:
                continue
            face = cv2.resize(face, (224, 224))
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = img_to_array(face)
            face = preprocess_input(face)
            images.append(face)
            labels.append(emotion)
    return np.array(images), np.array(labels)

def extract_features(images):
    return model.predict(images, batch_size=32, verbose=1)

def process_and_save(dataset_name, folder_path, label_encoder):
    print(f"\n🔄 Processing {dataset_name}...")
    images, labels = preprocess_folder(folder_path)
    features = extract_features(images)
    labels_encoded = label_encoder.transform(labels)
    np.save(f"{dataset_name}_features.npy", features)
    np.save(f"{dataset_name}_labels.npy", labels_encoded)
    print(f"✅ Saved {dataset_name}_features.npy and {dataset_name}_labels.npy")

# Save feature extractor model for use in prediction
model.save("feature_extractor.h5")
print("💾 Feature extractor model saved as feature_extractor.h5")

if __name__ == "__main__":
    # Paths to datasets
    datasets = {
        "train": "fer2013/train",
        "test": "fer2013/test",
        "real": "real_faces"
    }

    # Create a common label encoder from ONLY valid classes found in dataset
    all_emotions = []
    for path in datasets.values():
        for folder in os.listdir(path):
            if folder in valid_classes:
                all_emotions.append(folder)

    unique_emotions = sorted(list(set(all_emotions)))
    le = LabelEncoder()
    le.fit(unique_emotions)
    joblib.dump(le, "label_encoder.pkl")
    print("💾 Saved label_encoder.pkl")

    # Process each dataset
    for name, path in datasets.items():
        process_and_save(name, path, le)