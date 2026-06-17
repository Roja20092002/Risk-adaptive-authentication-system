# ml/train_model.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

DATA_PATH = "data/synthetic_sessions.csv"
MODEL_PATH = "models/risk_model.pkl"

os.makedirs("models", exist_ok=True)

print("📦 Loading synthetic data...")
df = pd.read_csv(DATA_PATH)

# Drop non-feature columns
drop_cols = ['timestamp', 'session_id', 'client_id', 'state']
df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

# Encode categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    df[col] = df[col].astype('category').cat.codes

# Define features and target
X = df.drop(columns=['risk_score'])
y = df['risk_score']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train RandomForest
print("🌲 Training RandomForest model...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, MODEL_PATH)
print(f"✅ Model saved to {MODEL_PATH}")

# Evaluate
score = model.score(X_test, y_test)
print(f"📊 Model R^2 score: {score:.3f}")
