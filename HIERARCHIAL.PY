
# HIERARCHICAL CLUSTERING

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# STEP 1: LOAD DATASET
# CHANGE DATASET NAME HERE
data = pd.read_csv("data.csv")

# STEP 2: SELECT NUMERICAL FEATURES
# CHANGE OR REMOVE ID/COLUMN NAMES IF REQUIRED
X = data.select_dtypes(include=np.number)

# Remove missing values
X = X.fillna(X.mean())

# STEP 3: FEATURE SCALING
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 4: CREATE DENDROGRAM
linked = linkage(X_scaled, method='ward')

plt.figure(figsize=(10, 6))
dendrogram(linked)

plt.title("Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.show()

# STEP 5: APPLY HIERARCHICAL CLUSTERING
# CHANGE NUMBER OF CLUSTERS IF REQUIRED
model = AgglomerativeClustering(
    n_clusters=3,
    linkage='ward'
)

clusters = model.fit_predict(X_scaled)

# STEP 6: ADD CLUSTER LABELS
data['Cluster'] = clusters

print(data)

# STEP 7: VISUALIZE CLUSTERS
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=clusters,
    cmap='rainbow'
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Hierarchical Clustering")
plt.show()
