import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# 1. Load the data
data = pd.read_csv("C:/nikhitha/project/python/Mall_Customers.csv")

# 2. Basic data exploration
print("First 5 records:")
print(data.head())
print("\nData Info:")
print(data.info())
print("\nMissing values per column:")
print(data.isnull().sum())

# 3. Visualize Gender Distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Genre', data=data)
plt.title('Gender Distribution')
plt.savefig('gender_distribution.png')
plt.show()

# 4. Analyze Spending Score vs. Annual Income
plt.figure(figsize=(8,5))
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', hue='Gender', data=data)
plt.title('Spending Score vs Annual Income')
plt.savefig('spending_vs_income.png')
plt.show()

# 5. Prepare data for clustering
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# 6. Find optimal number of clusters using Elbow Method
inertia = []
K = range(1,11)
for k in K:
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(X)
    inertia.append(model.inertia_)

plt.figure(figsize=(8,5))
plt.plot(K, inertia, 'bx-')
plt.xlabel('No. of Clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.savefig('elbow_method.png')
plt.show()

# 7. From the elbow plot, let's select k=5 (you can change based on the plot)
k = 5
kmeans = KMeans(n_clusters=k, random_state=42)
data['Cluster'] = kmeans.fit_predict(X)

# 8. Visualize the clusters
plt.figure(figsize=(8,5))
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)',
                hue='Cluster', palette='tab10', data=data, s=100)
plt.scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1],
            s=300, c='black', marker='X', label='Centroids')
plt.title('Customer Segments')
plt.legend()
plt.savefig('customer_segments.png')
plt.show()

# 9. Analyze cluster characteristics
print("\nCluster Centers (Annual Income, Spending Score):")
print(kmeans.cluster_centers_)

print("\nNumber of customers per segment:")
print(data['Cluster'].value_counts())

# 10. Save clustered data to CSV
data.to_csv('Mall_Customers_with_clusters.csv', index=False)
print("\nClustered data saved to Mall_Customers_with_clusters.csv")