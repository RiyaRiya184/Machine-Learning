
# LASSO AND RIDGE REGRESSION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score

# STEP 1: LOAD DATASET
# CHANGE THE DATASET NAME HERE
data = pd.read_csv("data.csv")

# STEP 2: SELECT FEATURES AND TARGET
# CHANGE 'target' to your dependent column name
X = data.drop('target', axis=1)
y = data['target']

# Use only numerical columns
X = X.select_dtypes(include=np.number)

# Handle missing values
X = X.fillna(X.mean())
y = y.fillna(y.mean())

# STEP 3: SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# STEP 4: FEATURE SCALING
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# STEP 5: LASSO REGRESSION
lasso = Lasso(alpha=1.0)
lasso.fit(X_train, y_train)

lasso_pred = lasso.predict(X_test)

print("LASSO REGRESSION")
print("MSE:", mean_squared_error(y_test, lasso_pred))
print("R2 Score:", r2_score(y_test, lasso_pred))

# STEP 6: RIDGE REGRESSION
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)

ridge_pred = ridge.predict(X_test)

print("\nRIDGE REGRESSION")
print("MSE:", mean_squared_error(y_test, ridge_pred))
print("R2 Score:", r2_score(y_test, ridge_pred))

# STEP 7: COMPARISON GRAPH
plt.scatter(y_test, lasso_pred, label="Lasso")
plt.scatter(y_test, ridge_pred, label="Ridge")

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Lasso vs Ridge Regression")
plt.legend()
plt.show()
