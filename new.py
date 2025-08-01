import numpy as np
import joblib
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


class BiasAnalyzer:
    def __init__(self):
        # Load the models and data
        self.load_models()
        self.load_test_data()

    def load_models(self):
        """Load all models and encoders"""
        self.svm_model = joblib.load('svm_model_balanced.pkl')
        self.scaler = joblib.load('scaler_balanced.pkl')
        self.label_encoder = joblib.load('label_encoder.pkl')
        self.valid_classes = ['angry', 'happy', 'neutral', 'sad', 'surprise']

    def load_test_data(self):
        """Load test data for analysis"""
        self.X_test = np.load('test_features.npy')
        self.y_test = np.load('test_labels.npy')

        # Filter to valid classes
        y_test_decoded = self.label_encoder.inverse_transform(self.y_test)
        mask = np.isin(y_test_decoded, self.valid_classes)
        self.X_test = self.X_test[mask]
        self.y_test = self.y_test[mask]

    def analyze_model_bias(self):
        """Comprehensive bias analysis"""
        print("🔍 COMPREHENSIVE BIAS ANALYSIS")
        print("=" * 60)

        # Scale test data
        X_test_scaled = self.scaler.transform(self.X_test)

        # Get predictions and probabilities
        y_pred = self.svm_model.predict(X_test_scaled)
        y_proba = self.svm_model.predict_proba(X_test_scaled)

        # 1. Overall accuracy
        accuracy = np.mean(y_pred == self.y_test)
        print(f"Overall Test Accuracy: {accuracy:.3f}")

        # 2. Class distribution analysis
        print(f"\n📊 CLASS DISTRIBUTION ANALYSIS")
        print("-" * 40)

        # True distribution
        true_dist = Counter(self.label_encoder.inverse_transform(self.y_test))
        pred_dist = Counter(self.label_encoder.inverse_transform(y_pred))

        print("True vs Predicted Distribution:")
        for emotion in self.valid_classes:
            true_count = true_dist.get(emotion, 0)
            pred_count = pred_dist.get(emotion, 0)
            true_pct = (true_count / len(self.y_test)) * 100
            pred_pct = (pred_count / len(y_pred)) * 100

            print(f"  {emotion:8}: True={true_count:3d} ({true_pct:5.1f}%) | Pred={pred_count:3d} ({pred_pct:5.1f}%)")

        # 3. Per-class performance
        print(f"\n📈 PER-CLASS PERFORMANCE")
        print("-" * 40)

        report = classification_report(self.y_test, y_pred,
                                       target_names=self.valid_classes,
                                       output_dict=True)

        for emotion in self.valid_classes:
            if emotion in report:
                precision = report[emotion]['precision']
                recall = report[emotion]['recall']
                f1 = report[emotion]['f1-score']
                support = report[emotion]['support']

                print(f"  {emotion:8}: P={precision:.3f} R={recall:.3f} F1={f1:.3f} Support={support}")

        # 4. Probability distribution analysis
        print(f"\n📊 PROBABILITY DISTRIBUTION ANALYSIS")
        print("-" * 40)

        avg_probs = np.mean(y_proba, axis=0)
        std_probs = np.std(y_proba, axis=0)

        print("Average probabilities across all test samples:")
        for i, emotion in enumerate(self.valid_classes):
            print(f"  {emotion:8}: {avg_probs[i]:.3f} ± {std_probs[i]:.3f}")

        # 5. Bias metrics
        print(f"\n🚨 BIAS METRICS")
        print("-" * 40)

        max_prob_idx = np.argmax(avg_probs)
        min_prob_idx = np.argmin(avg_probs)

        most_biased = self.valid_classes[max_prob_idx]
        least_predicted = self.valid_classes[min_prob_idx]

        bias_ratio = avg_probs[max_prob_idx] / avg_probs[min_prob_idx]

        print(f"Most biased toward: {most_biased} (avg prob: {avg_probs[max_prob_idx]:.3f})")
        print(f"Least predicted: {least_predicted} (avg prob: {avg_probs[min_prob_idx]:.3f})")
        print(f"Bias ratio: {bias_ratio:.2f}x")

        # 6. Confusion matrix
        self.plot_confusion_matrix(self.y_test, y_pred)

        # 7. Probability heatmap
        self.plot_probability_heatmap(y_proba)

        return {
            'accuracy': accuracy,
            'bias_ratio': bias_ratio,
            'most_biased': most_biased,
            'least_predicted': least_predicted,
            'avg_probs': avg_probs,
            'confusion_matrix': confusion_matrix(self.y_test, y_pred)
        }

    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.valid_classes,
                    yticklabels=self.valid_classes)
        plt.title('Confusion Matrix - Current Model')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()

    def plot_probability_heatmap(self, y_proba):
        """Plot probability distribution heatmap"""
        plt.figure(figsize=(10, 6))

        # Create heatmap of probabilities
        sns.heatmap(y_proba[:100].T,  # Show first 100 samples
                    cmap='viridis',
                    yticklabels=self.valid_classes,
                    cbar_kws={'label': 'Probability'})
        plt.title('Probability Distribution Across Test Samples (First 100)')
        plt.xlabel('Sample Index')
        plt.ylabel('Emotion')
        plt.tight_layout()
        plt.show()

    def suggest_fixes(self, analysis_results):
        """Suggest fixes based on bias analysis"""
        print(f"\n💡 SUGGESTED FIXES")
        print("=" * 50)

        bias_ratio = analysis_results['bias_ratio']
        most_biased = analysis_results['most_biased']
        least_predicted = analysis_results['least_predicted']

        if bias_ratio > 3.0:
            print("🚨 SEVERE BIAS DETECTED!")
            print("\nRecommended fixes:")
            print("1. RETRAIN with more aggressive class balancing:")
            print("   - Increase penalty for majority class")
            print("   - Use more aggressive undersampling")
            print("   - Try different sampling strategies")

            print("\n2. THRESHOLD ADJUSTMENT:")
            print("   - Lower threshold for minority classes")
            print("   - Use class-specific thresholds")

            print("\n3. ENSEMBLE APPROACH:")
            print("   - Train separate models for minority classes")
            print("   - Use weighted voting")

        elif bias_ratio > 2.0:
            print("⚠️ MODERATE BIAS detected")
            print("\nRecommended fixes:")
            print("1. Adjust class weights")
            print("2. Use threshold tuning")
            print("3. Post-processing calibration")

        else:
            print("✅ Model seems reasonably balanced")
            print("Consider minor threshold adjustments if needed")

        # Specific fixes for your case
        if most_biased in ['happy', 'surprise'] and least_predicted in ['sad', 'angry']:
            print(f"\n🎯 SPECIFIC FIXES FOR YOUR CASE:")
            print(f"Your model is heavily biased toward {most_biased} and rarely predicts {least_predicted}")
            print("\nImmediate fixes:")
            print("1. Retrain with custom class weights:")
            print(f"   - {most_biased}: 0.1 (heavy penalty)")
            print(f"   - {least_predicted}: 5.0 (strong boost)")

            print("\n2. Use prediction threshold adjustment:")
            print(f"   - Lower threshold for {least_predicted}")
            print(f"   - Raise threshold for {most_biased}")

            print("\n3. Check your training data:")
            print(f"   - Ensure {least_predicted} samples are good quality")
            print(f"   - Add more diverse {least_predicted} samples")


class BiasCorrector:
    def __init__(self):
        self.analyzer = BiasAnalyzer()

    def create_threshold_adjusted_model(self, thresholds=None):
        """Create a model with adjusted thresholds"""
        if thresholds is None:
            # Default aggressive thresholds to fix happy/surprise bias
            thresholds = {
                'angry': 0.15,  # Lower threshold
                'happy': 0.35,  # Higher threshold
                'neutral': 0.25,  # Moderate threshold
                'sad': 0.15,  # Lower threshold
                'surprise': 0.35  # Higher threshold
            }

        class ThresholdAdjustedModel:
            def __init__(self, base_model, scaler, label_encoder, thresholds):
                self.base_model = base_model
                self.scaler = scaler
                self.label_encoder = label_encoder
                self.thresholds = thresholds
                self.valid_classes = ['angry', 'happy', 'neutral', 'sad', 'surprise']

            def predict(self, X):
                # Get probabilities
                X_scaled = self.scaler.transform(X)
                proba = self.base_model.predict_proba(X_scaled)

                # Apply threshold adjustment
                predictions = []
                for prob_row in proba:
                    # Check if any emotion meets its threshold
                    valid_emotions = []
                    for i, emotion in enumerate(self.valid_classes):
                        if prob_row[i] >= self.thresholds[emotion]:
                            valid_emotions.append((i, prob_row[i]))

                    if valid_emotions:
                        # Choose the one with highest probability among valid
                        best_emotion = max(valid_emotions, key=lambda x: x[1])
                        predictions.append(best_emotion[0])
                    else:
                        # Fall back to highest probability
                        predictions.append(np.argmax(prob_row))

                return np.array(predictions)

            def predict_proba(self, X):
                X_scaled = self.scaler.transform(X)
                return self.base_model.predict_proba(X_scaled)

        # Create adjusted model
        base_model = joblib.load('svm_model_balanced.pkl')
        scaler = joblib.load('scaler_balanced.pkl')
        label_encoder = joblib.load('label_encoder.pkl')

        adjusted_model = ThresholdAdjustedModel(base_model, scaler, label_encoder, thresholds)

        # Save the adjusted model
        joblib.dump(adjusted_model, 'svm_model_threshold_adjusted.pkl')

        print(f"💾 Threshold-adjusted model saved as 'svm_model_threshold_adjusted.pkl'")
        print(f"Thresholds used: {thresholds}")

        return adjusted_model

    def test_threshold_adjustment(self):
        """Test different threshold configurations"""
        print("🧪 TESTING THRESHOLD ADJUSTMENTS")
        print("=" * 50)

        # Test different threshold sets
        threshold_configs = {
            'conservative': {
                'angry': 0.2, 'happy': 0.3, 'neutral': 0.25, 'sad': 0.2, 'surprise': 0.3
            },
            'aggressive': {
                'angry': 0.15, 'happy': 0.4, 'neutral': 0.25, 'sad': 0.15, 'surprise': 0.4
            },
            'minority_boost': {
                'angry': 0.1, 'happy': 0.35, 'neutral': 0.25, 'sad': 0.1, 'surprise': 0.35
            }
        }

        base_model = joblib.load('svm_model_balanced.pkl')
        scaler = joblib.load('scaler_balanced.pkl')

        X_test_scaled = scaler.transform(self.analyzer.X_test)
        y_proba = base_model.predict_proba(X_test_scaled)

        for config_name, thresholds in threshold_configs.items():
            print(f"\n📊 Testing {config_name} configuration:")
            print(f"Thresholds: {thresholds}")

            # Apply thresholds
            predictions = []
            for prob_row in y_proba:
                valid_emotions = []
                for i, emotion in enumerate(self.analyzer.valid_classes):
                    if prob_row[i] >= thresholds[emotion]:
                        valid_emotions.append((i, prob_row[i]))

                if valid_emotions:
                    best_emotion = max(valid_emotions, key=lambda x: x[1])
                    predictions.append(best_emotion[0])
                else:
                    predictions.append(np.argmax(prob_row))

            predictions = np.array(predictions)

            # Calculate metrics
            accuracy = np.mean(predictions == self.analyzer.y_test)
            pred_dist = Counter(self.analyzer.label_encoder.inverse_transform(predictions))

            print(f"Accuracy: {accuracy:.3f}")
            print("Prediction distribution:")
            for emotion in self.analyzer.valid_classes:
                count = pred_dist.get(emotion, 0)
                pct = (count / len(predictions)) * 100
                print(f"  {emotion:8}: {count:3d} ({pct:5.1f}%)")


if __name__ == "__main__":
    # Run bias analysis
    analyzer = BiasAnalyzer()
    results = analyzer.analyze_model_bias()
    analyzer.suggest_fixes(results)

    # Test threshold corrections
    corrector = BiasCorrector()
    corrector.test_threshold_adjustment()

    # Create corrected model
    corrected_model = corrector.create_threshold_adjusted_model()

    print("\n🎉 NEXT STEPS:")
    print("1. Use the new threshold-adjusted model in your prediction script")
    print("2. Update your prediction script to load 'svm_model_threshold_adjusted.pkl'")
    print("3. Test on your sad images again")
