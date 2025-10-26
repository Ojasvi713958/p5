#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# Full Project: Telecom User Segmentation (Unsupervised Learning)
# 1. Setup & Import

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Load your dataset
df = pd.read_excel('telcom_data (2).xlsx')


# In[ ]:


# 2 Data Cleaning 

# Fill missing values with column means
df.fillna(df.mean(numeric_only=True), inplace=True)

# Optional: drop irrelevant columns
# df.drop(['Unnamed: 0'], axis=1, inplace=True)


# In[ ]:


#3. User Overview Aggregation
# Aggregate user behavior per MSISDN (user ID)
user_df = df.groupby('MSISDN/Number').agg({
    'Dur. (ms)': 'sum',
    'Total DL (Bytes)': 'sum',
    'Total UL (Bytes)': 'sum',
    'Social Media DL (Bytes)': 'sum',
    'Google UL (Bytes)': 'sum',
    'Email DL (Bytes)': 'sum',
    'YouTube UL (Bytes)': 'sum',
    'Netflix DL (Bytes)': 'sum',
    'Gaming UL (Bytes)': 'sum',
    'Other DL (Bytes)': 'sum'
}).reset_index()

# Create total traffic column
user_df['Total Traffic'] = user_df['Total DL (Bytes)'] + user_df['Total UL (Bytes)']


# In[ ]:


#4.  Clustering Users (KMeans)

# Normalize data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(user_df.drop(['MSISDN/Number'], axis=1))

# Elbow method to find optimal k
inertia = []
for k in range(1, 10):
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(scaled_data)
    inertia.append(km.inertia_)

plt.plot(range(1, 10), inertia, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.show()


# In[ ]:


#5. Apply KMeans & PCA
# Apply KMeans with chosen k (e.g., k=3)
kmeans = KMeans(n_clusters=3, random_state=42)
user_df['Cluster'] = kmeans.fit_predict(scaled_data)

# PCA for dimensionality reduction
pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)
user_df['PCA1'] = pca_result[:, 0]
user_df['PCA2'] = pca_result[:, 1]

# Visualize clusters
sns.scatterplot(data=user_df, x='PCA1', y='PCA2', hue='Cluster', palette='Set2')
plt.title('User Clusters via PCA')
plt.show()


# In[ ]:


#Top engaged user

# Top users by traffic
top_traffic_users = user_df.sort_values(by='Total Traffic', ascending=False).head(10)

# Top users by duration
top_duration_users = user_df.sort_values(by='Dur. (ms)', ascending=False).head(10)

print("Top 10 Users by Traffic:")
print(top_traffic_users[['MSISDN/Number', 'Total Traffic']])

print("\nTop 10 Users by Duration:")
print(top_duration_users[['MSISDN/Number', 'Dur. (ms)']])


# In[ ]:


#Experience analysis

# Create speed metrics
df['Download Speed'] = df['Total DL (Bytes)'] / df['Dur. (ms)']
df['Upload Speed'] = df['Total UL (Bytes)'] / df['Dur. (ms)']

# Aggregate experience per user
experience_df = df.groupby('MSISDN/Number').agg({
    'Download Speed': 'mean',
    'Upload Speed': 'mean',
    'Dur. (ms)': 'mean'
}).reset_index()

# Normalize and cluster
scaled_exp = StandardScaler().fit_transform(experience_df.drop(['MSISDN/Number'], axis=1))
kmeans_exp = KMeans(n_clusters=3, random_state=42)
experience_df['Experience Cluster'] = kmeans_exp.fit_predict(scaled_exp)

# Visualize
sns.scatterplot(data=experience_df, x='Download Speed', y='Upload Speed', hue='Experience Cluster')
plt.title('User Experience Clusters')
plt.show()


# In[ ]:


# Satisfaction analysis

# Aggregate app usage
satisfaction_df = df.groupby('MSISDN/Number').agg({
    'Social Media DL (Bytes)': 'sum',
    'Google DL (Bytes)': 'sum',
    'Email DL (Bytes)': 'sum',
    'YouTube DL (Bytes)': 'sum',
    'Netflix DL (Bytes)': 'sum',
    'Gaming DL (Bytes)': 'sum',
    'Other DL (Bytes)': 'sum',
    'Dur. (ms)': 'mean'
}).reset_index()

# Normalize and cluster
scaled_sat = StandardScaler().fit_transform(satisfaction_df.drop(['MSISDN/Number'], axis=1))
kmeans_sat = KMeans(n_clusters=3, random_state=42)
satisfaction_df['Satisfaction Cluster'] = kmeans_sat.fit_predict(scaled_sat)

# Visualize
sns.scatterplot(data=satisfaction_df, x='YouTube DL (Bytes)', y='Netflix DL (Bytes)', hue='Satisfaction Cluster')
plt.title('User Satisfaction Clusters')
plt.show()


# In[ ]:




