import pandas as pd
import numpy as np

df = pd.read_csv("Banglore_traffic_Dataset.csv")

df = df.drop_duplicates()

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

for col in df.columns:
    if df[col].dtype in ["int64", "float64"]:
        df[col] = df[col].fillna(df[col].median())
        df[col] = df[col].apply(lambda x: df[col].median() if x < 0 else x)
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = np.where(df[col] < lower, Q1, df[col])
    df[col] = np.where(df[col] > upper, Q3, df[col])

df.columns = (
    df.columns.str.lower()
    .str.replace(" ", "_")
    .str.replace("[^a-z0-9_]", "", regex=True)
)

df.reset_index(drop=True, inplace=True)

df.to_csv("Bangalore_Traffic_Final_Cleaned.csv", index=False)

print("Data cleaning completed successfully")
