import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

# Step 1️⃣: Create the dataset
data = {
    "Customer": ["Shan Masood", "Imam Ul Haqq", "Rizwan", "Salman", "Shaheen"],
    "Income": [50000, 53000, 100000, 85000, 80000],
    "Score": [52, 92, 100, 100, 10]
}

df = pd.DataFrame(data)

# Step 2️⃣: Select only numeric columns
numeric_df = df[["Income", "Score"]]

# Step 3️⃣: Standardize the numeric data
standard_scaler = StandardScaler()
Scaled_data = standard_scaler.fit_transform(numeric_df)

# Step 4️⃣: Apply PCA (reduce to 2 dimensions)
pca = PCA(n_components=2)
pca_result = pca.fit_transform(Scaled_data)

# Step 5️⃣: Create a DataFrame for PCA results
df_pca = pd.DataFrame(pca_result, columns=['PCA1', 'PCA2'])
df_pca['Customer'] = df['Customer']  # Add back customer names

# Step 6️⃣: Check explained variance
explained_variance = pca.explained_variance_ratio_
print(f"Variance Explained: {np.round(explained_variance * 100, 2)}%")

# Step 7️⃣: Visualize results
plt.figure(figsize=(8, 6))
plt.scatter(df_pca["PCA1"], df_pca["PCA2"], color="black")

# Label each point with customer name
for i in range(len(df_pca)):
    plt.text(df_pca["PCA1"][i] + 0.05, df_pca["PCA2"][i], df_pca["Customer"][i])

plt.xlabel('PCA1')
plt.ylabel('PCA2')
plt.title('PCA Projection (2D View)')
plt.grid(True)
plt.show()
