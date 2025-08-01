import numpy as np
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN
from collections import Counter
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load label encoder
le = joblib.load("label_encoder.pkl")

# Load extracted features and labels
X_train = np.load('train_features.npy')
y_train = np.load('train_labels.npy')
X_test = np.load('test_features.npy')
y_test = np.load('test_labels.npy')
X_real = np.load('real_features.npy')
y_real = np.load('real_labels.npy')

# Filter to valid classes
valid_classes = ['angry', 'happy', 'neutral', 'sad', 'surprise']


def filter_valid(X, y_decoded):
    mask = np.isin(y_decoded, valid_classes)
    return X[mask], y_decoded[mask]


# Decode and filter
y_train_decoded = le.inverse_transform(y_train)
y_real_decoded = le.inverse_transform(y_real)
y_test_decoded = le.inverse_transform(y_test)

X_train_filt, y_train_filt = filter_valid(X_train, y_train_decoded)
X_real_filt, y_real_filt = filter_valid(X_real, y_real_decoded)
X_test_filt, y_test_filt = filter_valid(X_test, y_test_decoded)

# Re-encode
y_train_enc = le.transform(y_train_filt)
y_real_enc = le.transform(y_real_filt)
y_test_enc = le.transform(y_test_filt)

# Combine training data
X_combined = np.concatenate((X_train_filt, X_real_filt), axis=0)
y_combined = np.concatenate((y_train_enc, y_real_enc), axis=0)

print("📊 ORIGINAL CLASS DISTRIBUTION")
print("-" * 40)
original_dist = Counter(le.inverse_transform(y_combined))
for emotion, count in original_dist.items():
    print(f"{emotion}: {count}")

# Calculate imbalance ratio
max_count = max(original_dist.values())
min_count = min(original_dist.values())
imbalance_ratio = max_count / min_count
print(f"\nImbalance ratio: {imbalance_ratio:.2f}")

# Scale features first
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_combined)
X_test_scaled = scaler.transform(X_test_filt)

# SOLUTION 1: Fixed Aggressive Resampling Strategy
print("\n🔄 APPLYING AGGRESSIVE RESAMPLING")
print("-" * 40)

# Step 1: Undersample majority classes - FIX: ensure target is <= original count
target_samples = min_count  # Use min_count directly or a reasonable fraction

# Create undersampling strategy - only undersample classes that have more samples than target
undersampling_strategy = {}
for emotion in valid_classes:
    class_id = le.transform([emotion])[0]
    current_count = original_dist[emotion]

    # Only undersample if current count is greater than target
    if current_count > target_samples:
        undersampling_strategy[class_id] = target_samples
    else:
        # Keep original count if it's already at or below target
        undersampling_strategy[class_id] = current_count

print(f"Undersampling strategy: {undersampling_strategy}")

undersampler = RandomUnderSampler(
    sampling_strategy=undersampling_strategy,
    random_state=42
)

X_under, y_under = undersampler.fit_resample(X_train_scaled, y_combined)

print(f"After undersampling: {Counter(le.inverse_transform(y_under))}")

# Step 2: Apply SMOTE to balance remaining classes
smote = SMOTE(random_state=42, k_neighbors=3)
X_balanced, y_balanced = smote.fit_resample(X_under, y_under)

print(f"After SMOTE: {Counter(le.inverse_transform(y_balanced))}")

# SOLUTION 2: Custom Class Weights (more aggressive)
print("\n⚖️ COMPUTING CUSTOM CLASS WEIGHTS")
print("-" * 40)

# Calculate even more aggressive weights for underrepresented classes
class_counts = Counter(y_combined)
total_samples = len(y_combined)

# Custom weight calculation - heavily penalize majority classes
custom_weights = {}
for class_id, count in class_counts.items():
    # Inverse frequency with exponential penalty for majority classes
    base_weight = total_samples / (len(class_counts) * count)

    # Apply extra penalty to majority classes
    emotion_name = le.inverse_transform([class_id])[0]
    # Apply EXTRA aggressive penalty to majority classes
    if emotion_name == 'neutral':
        penalty = 0.2  # Much stronger penalty for happy
    elif emotion_name in 'happy':
        penalty = 0.4  # Strong penalty for other majority classes
    else:
        penalty = 3.0  # Even stronger boost for minority classes

    custom_weights[class_id] = base_weight * penalty

print("Custom class weights:")
for class_id, weight in custom_weights.items():
    emotion = le.inverse_transform([class_id])[0]
    print(f"{emotion}: {weight:.3f}")

# SOLUTION 3: Multiple SVM Models with Different Strategies
print("\n🎯 TRAINING MULTIPLE SVM MODELS")
print("-" * 40)

models = {}
results = {}

# Model 1: Balanced data with standard weights
print("Training Model 1: Balanced data...")
svm1 = SVC(C=10, gamma='scale', kernel='rbf', probability=True,
           class_weight='balanced', random_state=42)
svm1.fit(X_balanced, y_balanced)
models['balanced_data'] = svm1

# Model 2: Original data with custom weights
print("Training Model 2: Custom weights...")
svm2 = SVC(C=10, gamma='scale', kernel='rbf', probability=True,
           class_weight=custom_weights, random_state=42)
svm2.fit(X_train_scaled, y_combined)
models['custom_weights'] = svm2

# Model 3: Calibrated SVM with balanced data
print("Training Model 3: Calibrated SVM...")
base_svm = SVC(C=10, gamma='scale', kernel='rbf', probability=True,
               class_weight='balanced', random_state=42)
svm3 = CalibratedClassifierCV(base_svm, cv=3)
svm3.fit(X_balanced, y_balanced)
models['calibrated'] = svm3

# Evaluate all models
print("\n📊 EVALUATING ALL MODELS")
print("-" * 30)

for name, model in models.items():
    print(f"\n{name.upper()} MODEL:")
    print("-" * 20)

    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test_enc, y_pred)

    print(f"Accuracy: {accuracy:.4f}")

    # Classification report
    report = classification_report(y_test_enc, y_pred, target_names=valid_classes, output_dict=True)

    # Focus on minority classes (angry, sad)
    angry_f1 = report['angry']['f1-score']
    sad_f1 = report['sad']['f1-score']
    happy_f1 = report['happy']['f1-score']

    print(f"Angry F1: {angry_f1:.3f}")
    print(f"Sad F1: {sad_f1:.3f}")
    print(f"Happy F1: {happy_f1:.3f}")

    # Store results
    results[name] = {
        'accuracy': accuracy,
        'angry_f1': angry_f1,
        'sad_f1': sad_f1,
        'happy_f1': happy_f1,
        'predictions': y_pred,
        'model': model
    }

# Choose best model based on minority class performance
print("\n🏆 SELECTING BEST MODEL")
print("-" * 25)

# Score models based on minority class performance
best_score = 0
best_model_name = None

for name, result in results.items():
    # Score: weighted combination of minority class F1 scores
    minority_score = (result['angry_f1'] + result['sad_f1']) / 2
    overall_score = (minority_score * 0.7) + (result['accuracy'] * 0.3)

    print(f"{name}: Overall={overall_score:.3f}, Minority F1={minority_score:.3f}")

    if overall_score > best_score:
        best_score = overall_score
        best_model_name = name

print(f"\nBest model: {best_model_name}")
best_model = results[best_model_name]['model']

# Final evaluation of best model
print(f"\n🎯 FINAL EVALUATION - {best_model_name.upper()}")
print("-" * 50)

y_final_pred = results[best_model_name]['predictions']
final_accuracy = results[best_model_name]['accuracy']

print(f"Final Accuracy: {final_accuracy:.4f}")
print("\nDetailed Classification Report:")
print(classification_report(y_test_enc, y_final_pred, target_names=valid_classes))

# Confusion matrix
cm = confusion_matrix(y_test_enc, y_final_pred)
print("\nConfusion Matrix:")
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=valid_classes, yticklabels=valid_classes)
plt.title(f'Confusion Matrix - {best_model_name.title()} Model')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Check prediction distribution
pred_dist = Counter(le.inverse_transform(y_final_pred))
print(f"\nPrediction distribution:")
total_preds = len(y_final_pred)
for emotion in valid_classes:
    count = pred_dist.get(emotion, 0)
    percentage = (count / total_preds) * 100
    print(f"{emotion}: {count} ({percentage:.1f}%)")

# Save the best model
joblib.dump(best_model, 'svm_model_balanced.pkl')
joblib.dump(scaler, 'scaler_balanced.pkl')
print(f"\n💾 Best model saved as svm_model_balanced.pkl")

# BONUS: Create ensemble model
print("\n🎭 CREATING ENSEMBLE MODEL")
print("-" * 30)


def ensemble_predict(X):
    predictions = []
    probabilities = []

    for name, model in models.items():
        pred = model.predict(X)
        prob = model.predict_proba(X)
        predictions.append(pred)
        probabilities.append(prob)

    # Weighted voting (give more weight to balanced model)
    weights = {'balanced_data': 0.4, 'custom_weights': 0.3, 'calibrated': 0.3}

    ensemble_probs = np.zeros_like(probabilities[0])
    for i, (name, model) in enumerate(models.items()):
        ensemble_probs += probabilities[i] * weights[name]

    ensemble_pred = np.argmax(ensemble_probs, axis=1)
    return ensemble_pred, ensemble_probs


# Evaluate ensemble
ensemble_pred, ensemble_probs = ensemble_predict(X_test_scaled)
ensemble_accuracy = accuracy_score(y_test_enc, ensemble_pred)

print(f"Ensemble Accuracy: {ensemble_accuracy:.4f}")
print("\nEnsemble Classification Report:")
print(classification_report(y_test_enc, ensemble_pred, target_names=valid_classes))

# Compare all approaches
print("\n📈 FINAL COMPARISON")
print("-" * 25)
print(f"Original Model: 75.55%")
print(f"Best Single Model ({best_model_name}): {final_accuracy:.2%}")
print(f"Ensemble Model: {ensemble_accuracy:.2%}")


# Save ensemble function
def save_ensemble_predictor():
    import pickle

    ensemble_data = {
        'models': models,
        'scaler': scaler,
        'label_encoder': le,
        'weights': {'balanced_data': 0.4, 'custom_weights': 0.3, 'calibrated': 0.3}
    }

    with open('ensemble_model.pkl', 'wb') as f:
        pickle.dump(ensemble_data, f)

    print("💾 Ensemble model saved as ensemble_model.pkl")


save_ensemble_predictor()
