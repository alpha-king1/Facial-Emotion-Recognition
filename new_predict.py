import numpy as np
import cv2
import joblib
from sklearn.preprocessing import StandardScaler
import os
import matplotlib.pyplot as plt
from collections import Counter
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import GlobalAveragePooling2D

# Load the trained model and preprocessing components
print("Loading trained model...")
model = joblib.load('svm_model_balanced.pkl')  # The ensemble model
le = joblib.load('label_encoder.pkl')
valid_classes = ['angry', 'happy', 'neutral', 'sad', 'surprise']

# Load the feature extractor model
print("Loading feature extractor...")
try:
    feature_extractor = load_model("feature_extractor.h5")
    print("Feature extractor loaded from saved model")
except:
    print("Creating new feature extractor...")
    base_model = EfficientNetB0(include_top=False, input_shape=(224, 224, 3), weights="imagenet")
    feature_extractor = Model(inputs=base_model.input, outputs=GlobalAveragePooling2D()(base_model.output))

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

print("Model loaded successfully!")
print(f"Model type: {type(model)}")


def detect_and_crop_face(image):
    """Detect and crop face from image"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
    if len(faces) == 0:
        return None
    # Take the first (largest) face
    x, y, w, h = faces[0]
    face = image[y:y + h, x:x + w]
    return face

def extract_features(image_path):
    """Extract EfficientNetB0 features from image - matches training preprocessing"""
    try:
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        # Detect and crop face
        face = detect_and_crop_face(img)
        if face is None:
            raise ValueError("No face detected in the image")

        # Resize to 224x224 for EfficientNetB0
        face = cv2.resize(face, (224, 224))

        # Convert BGR to RGB
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # Convert to array and preprocess for EfficientNetB0
        face = img_to_array(face)
        face = preprocess_input(face)

        # Add batch dimension
        face = np.expand_dims(face, axis=0)

        # Extract features using EfficientNetB0
        features = feature_extractor.predict(face, verbose=0)

        return features

    except Exception as e:
        raise ValueError(f"Error extracting features: {str(e)}")


def apply_post_processing_rules(probabilities, valid_classes):
    """Apply the refined post-processing rules - NEW DECISION FLOW"""

    # Convert probabilities to percentages for easier comparison
    probs_percent = probabilities * 100

    # Create a dictionary for easy access
    emotion_scores = {}
    for i, class_name in enumerate(valid_classes):
        try:
            class_id = le.transform([class_name])[0]
            emotion_scores[class_name] = probs_percent[class_id]
        except:
            emotion_scores[class_name] = 0.0

    print(f"\n🔍 Raw Predictions:")
    print("-" * 20)
    for emotion, score in emotion_scores.items():
        print(f"{emotion:>8}: {score:5.1f}%")

    # STEP 1: Neutral ≥ 49 → Predict Neutral, EXIT
    if emotion_scores.get('neutral', 0) >= 49:
        print(f"\n✅ Rule 1: Neutral ≥ 49% ({emotion_scores['neutral']:.1f}%) → Predicting NEUTRAL")
        return 'neutral', emotion_scores

    # STEP 2: Filter emotions → Drop those outside thresholds
    print(f"\n🔍 Applying filtering thresholds...")

    valid_emotions = {}

    # Neutral: Keep if ≥ 49, otherwise drop (already handled above, so skip)

    # Happy: Keep if > 18.1
    if emotion_scores.get('happy', 0) > 18.1:
        valid_emotions['happy'] = emotion_scores['happy']
        print(f"✅ Happy valid: {emotion_scores['happy']:.1f}% > 18.1%")
    else:
        print(f"❌ Happy filtered: {emotion_scores.get('happy', 0):.1f}% ≤ 18.1%")

    # Surprise: Keep if > 11 AND < 21.5
    surprise_score = emotion_scores.get('surprise', 0)
    if 11 < surprise_score < 21.5 or 30 < surprise_score:
        valid_emotions['surprise'] = surprise_score
        print(f"✅ Surprise valid: {surprise_score:.1f}% (11 < score < 21.5)")
    else:
        print(f"❌ Surprise filtered: {surprise_score:.1f}% (not in range 11-21.5)")

    # Angry: Keep if > 15
    if emotion_scores.get('angry', 0) > 15:
        valid_emotions['angry'] = emotion_scores['angry']
        print(f"✅ Angry valid: {emotion_scores['angry']:.1f}% > 15%")
    else:
        print(f"❌ Angry filtered: {emotion_scores.get('angry', 0):.1f}% ≤ 15%")

    # Sad: Keep if > 9
    if emotion_scores.get('sad', 0) > 9:
        valid_emotions['sad'] = emotion_scores['sad']
        print(f"✅ Sad valid: {emotion_scores['sad']:.1f}% > 9%")
    else:
        print(f"❌ Sad filtered: {emotion_scores.get('sad', 0):.1f}% ≤ 9%")

    print(f"📋 Valid emotions after filtering: {list(valid_emotions.keys())}")

    # STEP 3: Single emotion left → Predict it, EXIT
    if len(valid_emotions) == 1:
        final_emotion = list(valid_emotions.keys())[0]
        print(f"✅ Rule 3: Single emotion left → Predicting {final_emotion.upper()}")
        return final_emotion, emotion_scores

    # STEP 4: Surprise present → Predict Surprise, EXIT
    if 'surprise' in valid_emotions:
        print(f"✅ Rule 4: Surprise present ({valid_emotions['surprise']:.1f}%) → Predicting SURPRISE")
        return 'surprise', emotion_scores

    # STEP 5: Sad < 10 → Double sad value
    if 'sad' in valid_emotions and valid_emotions['sad'] < 10:
        original_sad = valid_emotions['sad']
        valid_emotions['sad'] = valid_emotions['sad'] * 2
        print(f"🔄 Rule 5: Sad < 10% → Doubling sad value: {original_sad:.1f}% → {valid_emotions['sad']:.1f}%")

    # STEP 6: Happy > (Angry + Sad) → Predict Happy, EXIT
    if 'happy' in valid_emotions:
        happy_score = valid_emotions['happy']
        angry_score = valid_emotions.get('angry', 0)
        sad_score = valid_emotions.get('sad', 0)
        combined_score = angry_score + sad_score

        if happy_score > combined_score:
            print(f"✅ Rule 6: Happy ({happy_score:.1f}%) > (Angry + Sad) ({combined_score:.1f}%) → Predicting HAPPY")
            return 'happy', emotion_scores
        else:
            print(f"❌ Rule 6: Happy ({happy_score:.1f}%) ≤ (Angry + Sad) ({combined_score:.1f}%)")

    # STEP 7: Angry > Sad → Predict Angry, EXIT
    if 'angry' in valid_emotions and 'sad' in valid_emotions:
        angry_score = valid_emotions['angry']
        sad_score = valid_emotions['sad']

        if angry_score > sad_score:
            print(f"✅ Rule 7: Angry ({angry_score:.1f}%) > Sad ({sad_score:.1f}%) → Predicting ANGRY")
            return 'angry', emotion_scores
        else:
            print(f"❌ Rule 7: Angry ({angry_score:.1f}%) ≤ Sad ({sad_score:.1f}%)")
    elif 'angry' in valid_emotions and 'sad' not in valid_emotions:
        print(f"✅ Rule 7: Only Angry present ({valid_emotions['angry']:.1f}%) → Predicting ANGRY")
        return 'angry', emotion_scores

    # STEP 8: Sad remains → Predict Sad, EXIT
    if 'sad' in valid_emotions:
        print(f"✅ Rule 8: Sad remains ({valid_emotions['sad']:.1f}%) → Predicting SAD")
        return 'sad', emotion_scores

    # STEP 9: Nothing left → Predict "Uncertain Emotion"
    print(f"❌ Rule 9: No valid emotions remain → Uncertain Emotion")
    return 'uncertain_emotion', emotion_scores


def predict_emotion(image_path, show_probabilities=True):
    """Predict emotion from image path with post-processing rules"""
    try:
        # Extract features
        features = extract_features(image_path)

        # Get raw probabilities
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features)[0]
        else:
            # Fallback if predict_proba not available
            prediction = model.predict(features)[0]
            probabilities = np.zeros(len(valid_classes))
            probabilities[prediction] = 1.0

        # Apply post-processing rules
        print(f"\n📸 Image: {os.path.basename(image_path)}")
        print(f"🔄 Applying post-processing rules...")
        print("=" * 40)

        final_emotion, emotion_scores = apply_post_processing_rules(probabilities, valid_classes)

        print(f"\n🎭 Final Prediction: {final_emotion.upper()}")

        if show_probabilities:
            print(f"\n📊 All Emotion Scores:")
            print("-" * 25)
            for emotion in valid_classes:
                score = emotion_scores.get(emotion, 0)
                bar = "█" * int(score / 5)  # Visual bar
                print(f"{emotion:>8}: {score:5.1f}% {bar}")

        return final_emotion, probabilities

    except Exception as e:
        print(f"Error predicting emotion: {str(e)}")
        return None, None


def predict_batch(image_folder, show_summary=True):
    """Predict emotions for all images in a folder"""
    if not os.path.exists(image_folder):
        print(f"Folder not found: {image_folder}")
        return

    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []

    for file in os.listdir(image_folder):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(image_folder, file))

    if not image_files:
        print("No image files found in the folder!")
        return

    print(f"\n🔍 Processing {len(image_files)} images...")
    print("=" * 50)

    predictions = []
    results = []

    for img_path in image_files:
        emotion, probs = predict_emotion(img_path, show_probabilities=False)
        if emotion:
            predictions.append(emotion)
            results.append({
                'image': os.path.basename(img_path),
                'emotion': emotion,
                'probabilities': probs
            })

    if show_summary and predictions:
        print(f"\n📈 BATCH PREDICTION SUMMARY")
        print("-" * 30)
        emotion_counts = Counter(predictions)
        total = len(predictions)

        # Include all possible emotions including 'uncertain_emotion'
        all_emotions = valid_classes + ['uncertain_emotion']

        for emotion in all_emotions:
            count = emotion_counts.get(emotion, 0)
            if count > 0:  # Only show emotions that were predicted
                percentage = (count / total) * 100
                print(f"{emotion:>20}: {count:3d} ({percentage:5.1f}%)")

        print(f"\nTotal processed: {total} images")

    return results


def predict_from_webcam():
    """Real-time emotion prediction from webcam"""
    print("\n🎥 Starting webcam emotion detection...")
    print("Press 'q' to quit, 's' to save prediction")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Save frame temporarily
        temp_path = "temp_frame.jpg"
        cv2.imwrite(temp_path, frame)

        # Predict emotion
        emotion, probs = predict_emotion(temp_path, show_probabilities=False)

        # Display result on frame
        if emotion:
            display_emotion = emotion if emotion != 'emotion_not_recognized' else 'Unknown'
            cv2.putText(frame, f"Emotion: {display_emotion.upper()}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Show top 3 emotions with probabilities
            if probs is not None:
                # Get indices of top 3 probabilities
                top_3_idx = np.argsort(probs)[-3:][::-1]
                y_pos = 70
                for i, idx in enumerate(top_3_idx):
                    try:
                        emotion_name = le.inverse_transform([idx])[0]
                        confidence = probs[idx] * 100
                        cv2.putText(frame, f"{emotion_name}: {confidence:.1f}%",
                                    (10, y_pos + i * 30), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (255, 255, 255), 1)
                    except:
                        continue

        # Show face detection box
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        except:
            pass

        cv2.imshow('Emotion Detection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and emotion:
            # Save current prediction
            timestamp = str(int(np.random.random() * 1000))
            save_path = f"prediction_{emotion}_{timestamp}.jpg"
            cv2.imwrite(save_path, frame)
            print(f"Saved: {save_path}")

    cap.release()
    cv2.destroyAllWindows()

    # Clean up
    if os.path.exists("temp_frame.jpg"):
        os.remove("temp_frame.jpg")


# Main execution
if __name__ == "__main__":
    print("🎭 EMOTION PREDICTION SYSTEM WITH POST-PROCESSING")
    print("=" * 50)

    while True:
        print("\nChoose an option:")
        print("1. Predict single image")
        print("2. Predict batch of images")
        print("3. Real-time webcam prediction")
        print("4. Test with sample images")
        print("5. Exit")

        choice = input("\nEnter your choice (1-5): ").strip()

        if choice == '1':
            img_path = input("Enter image path: ").strip()
            if os.path.exists(img_path):
                predict_emotion(img_path)
            else:
                print("Image not found!")

        elif choice == '2':
            folder_path = input("Enter folder path: ").strip()
            predict_batch(folder_path)

        elif choice == '3':
            predict_from_webcam()

        elif choice == '4':
            # Test with common test images
            test_images = ["test_angry.jpg", "test_happy.jpg", "test_sad.jpg"]
            print("Testing with sample images...")
            for img in test_images:
                if os.path.exists(img):
                    predict_emotion(img)
                else:
                    print(f"Sample image not found: {img}")

        elif choice == '5':
            print("Goodbye! 👋")
            break

        else:
            print("Invalid choice! Please try again.")


# Quick test function
def quick_test(image_path):
    """Quick test function for single image"""
    return predict_emotion(image_path)

# Example usage:
# quick_test("path/to/your/image.jpg")