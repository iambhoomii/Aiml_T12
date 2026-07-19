import joblib
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# -------------------------
# 1. Load Dataset
# -------------------------
data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------
# 2. Pipeline
# -------------------------
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

# -------------------------
# 3. Probability Calibration
# -------------------------
calibrated_model = CalibratedClassifierCV(
    pipeline,
    method="sigmoid",
    cv=5
)

calibrated_model.fit(X_train, y_train)

# -------------------------
# 4. Calibration Curve
# -------------------------
CalibrationDisplay.from_estimator(
    calibrated_model,
    X_test,
    y_test
)

plt.title("Calibration Curve")
plt.savefig("calibration_curve.png")
plt.close()

# -------------------------
# 5. Threshold Selection
# -------------------------
probabilities = calibrated_model.predict_proba(X_test)[:, 1]

threshold = 0.60

predictions = (probabilities >= threshold).astype(int)

# -------------------------
# 6. Metrics
# -------------------------
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)
roc = roc_auc_score(y_test, probabilities)

print("\nClassification Metrics")
print("----------------------")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC AUC  : {roc:.4f}")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, predictions))

# -------------------------
# 7. Cross Validation
# -------------------------
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    calibrated_model,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("\nCross Validation Accuracy")
print(scores)
print("Average:", scores.mean())

# -------------------------
# 8. Segment Evaluation
# -------------------------
median_radius = X_test[:, 0]

mask = median_radius > median_radius.mean()

print("\nSegment Evaluation")

for name, m in [("High Radius", mask), ("Low Radius", ~mask)]:

    preds = (calibrated_model.predict_proba(X_test[m])[:,1] >= threshold).astype(int)

    acc = accuracy_score(y_test[m], preds)

    print(f"{name}: Accuracy = {acc:.4f}")

# -------------------------
# 9. Operating Point
# -------------------------
print("\nOperating Threshold:", threshold)
print("Expected False Positives and False Negatives shown above.")

# -------------------------
# 10. Save Model
# -------------------------
joblib.dump(
    calibrated_model,
    "calibrated_classifier.pkl"
)

print("\nModel saved as calibrated_classifier.pkl")