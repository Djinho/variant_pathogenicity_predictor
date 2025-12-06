import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import pickle

# Load data
df = pd.read_csv('../data/ml_ready.csv')
print(f"Total samples: {len(df)}")

# Features and label
feature_cols = ['sift_score', 'polyphen2_score', 'revel_score']
X = df[feature_cols]
y = df['label']

# Fill missing values with median
X = X.fillna(X.median())

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f"\n=== Results ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"AUC: {roc_auc_score(y_test, y_prob):.3f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Pathogenic']))

# Feature importance
print(f"\nFeature Importance:")
for feat, imp in zip(feature_cols, model.feature_importances_):
    print(f"  {feat}: {imp:.3f}")

# Save model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("\nSaved model.pkl")
