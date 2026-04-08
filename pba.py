import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("downtime_prediction_dataset.csv")

# Features and target
X = df[["cpu_usage", "memory_usage", "latency", "error_rate"]]
y = df["status"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Test prediction
sample = [[90, 70, 400, 15]]  # high risk case
prediction = model.predict(sample)

if prediction[0] == 1:
    print("⚠️ Risk of Downtime!")
else:
    print("✅ System is Safe")

from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

