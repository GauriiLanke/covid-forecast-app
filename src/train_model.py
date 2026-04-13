import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from preprocess import load_data, preprocess
from feature_engineering import create_features

# Load dataset
df = load_data("../data/covid_data.csv")

# Preprocess
df = preprocess(df)

# Feature engineering
df = create_features(df)

# Split data
X = df.drop('Cases', axis=1)
y = df['Cases']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Accuracy
print("Model Score:", model.score(X_test, y_test))

# Save model
joblib.dump(model, "../models/covid_model.joblib", compress=3)

print("✅ Model trained & saved successfully!")