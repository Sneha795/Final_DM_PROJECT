import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier

# Load dataset
df = pd.read_csv("phishing.csv")

# Check column names
print(df.columns)

# Features and target
X = df.iloc[:, 1:-1]
y = df.iloc[:, -1]

print(X.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = GradientBoostingClassifier()

model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("new_model.pkl", "wb"))

print("New model trained successfully!")