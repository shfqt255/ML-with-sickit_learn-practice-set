import pandas as pd
from sklearn.preprocessing import OneHotEncoder

# it makes multiple column from the single column
df = pd.read_csv(r"sales_data_sample.csv", encoding="latin1")

print(df.head())

df_copy=df.copy()

df_one_hot_encoded=pd.get_dummies(df_copy, columns=["CITY"], dtype=int)
print(df_one_hot_encoded[["CITY_NYC", "CITY_London", "CITY_Oulu"]].head())