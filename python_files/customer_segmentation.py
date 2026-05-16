import pandas as pd
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("../dataset/Mall_Customers.csv")

# Select important features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Apply K-Means clustering
kmeans = KMeans(n_clusters=5, random_state=42)

# Predict clusters
df['Cluster'] = kmeans.fit_predict(X)

# Save clustered dataset
df.to_csv("../dataset/segmented_customers.csv", index=False)

print("Clustered dataset saved successfully!")