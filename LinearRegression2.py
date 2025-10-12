import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

# Data
data = {
    "id": [1, 2, 3, 4],
    "Name": ["Shafqat Ullah", "Muhammad Salman Taj", "Muhammad Ayaz", "Shoaib Khan"],
    "marks": [60, 65, 70, 67]
}
df = pd.DataFrame(data)

# Encode the names
le = LabelEncoder()
df["Name"] = le.fit_transform(df["Name"])

# Separate features (X) and target (y)
X = df[["id", "Name"]]   # independent variables (2D)
y = df["marks"]          # dependent variable (1D)

# Train model
model = LinearRegression()
model.fit(X, y)



# Predict (on the same data just for demo)
predictions = model.predict(X)
print("Predicted marks:", predictions)
