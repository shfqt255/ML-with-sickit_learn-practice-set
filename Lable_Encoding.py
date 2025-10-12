from sklearn.preprocessing import LabelEncoder
import pandas as pd

# Label encoding works with categorical data
df = pd.read_csv("sales_data_sample.csv", encoding="latin1")

print(df.head())

df_copy=df.copy()

le=LabelEncoder()

df_copy["DEALSIZE"]=le.fit_transform(df_copy["DEALSIZE"])
print(df_copy)