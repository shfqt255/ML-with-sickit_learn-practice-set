import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data={
    "Customer" : ["Shafqat Ullah", "Muhammad Hamza", "Muhammad Yaman", "Muhammad Furqan", "Shafiq Jan"],
    "Income":["30000-50000", "55000-70000", "100000-120000", "10000-15000","8000-9000"],
    "Spending": [10000,20000, 50000,500,300]
}

df=pd.DataFrame(data)

def range_to_avg(value):
    low, high=value.split("-")
    return (int(low) +int(high))/2
df["Income"]=df["Income"].apply(range_to_avg)

modal=KMeans(n_clusters=3, random_state=42, n_init=10)
pred_data=df[["Income" ,"Spending"]]

df["clusters"]=modal.fit_predict(pred_data)
print(df)

plt.scatter(df["Income"], df["Spending"], c=df["clusters"], cmap="rainbow")
plt.title("Customer Segmentation using K-Means")
plt.xlabel("Income")
plt.ylabel("Spending")
plt.show()

