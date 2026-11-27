
# LOGISTIC REGRESSION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# STEP 1: LOAD DATASET
# CHANGE DATASET NAME HERE
data = pd.read_csv("data.csv")

# STEP 2: SELECT FEATURES AND TARGET
# CHANGE 'target' TO YOUR TARGET COLUMN
X = data.drop('target', axis=1)
y = data['target']

# Convert categorical input columns into numerical columns
X = pd.get_dummies(X, drop_first=True)

# Handle missing values
X = X.fillna(X.mean())

# STEP 3: SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# STEP 4: FEATURE SCALING
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# STEP 5: CREATE MODEL
model = LogisticRegression()

# STEP 6: TRAIN MODEL
model.fit(X_train, y_train)

# STEP 7: PREDICTION
y_pred = model.predict(X_test)

# STEP 8: EVALUATION
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# STEP 9: GRAPH
plt.scatter(range(len(y_test)), y_test, label="Actual")
plt.scatter(range(len(y_pred)), y_pred, label="Predicted")

plt.xlabel("Data Points")
plt.ylabel("Classes")
plt.title("Logistic Regression")
plt.legend()
plt.show()
