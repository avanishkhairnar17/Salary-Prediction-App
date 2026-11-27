import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.read_csv("exp_salary.csv")
#3- understand the dataset
print(df.info())
print(df.head())
print(df.tail())
print(df.describe())
print(df.shape)
print(df.size)

# Find the outliers
# Select numerical columns
num_cols = df.select_dtypes(include="number").columns

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    count = ((df[col] < lower) | (df[col] > upper)).sum()
    # step 4- find the missing values
print(df.isnull().sum())
# step 5- handle the missing values

for i in df.columns:
    if df[i].dtypes=="number":
        Q1 = df[i].quantile(0.25)
        Q3 = df[i].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((df[i] < lower) | (df[i] > upper)).sum()
        if outliers>0:
            df[i]=df[i].fillna(df[i].median())
        else:
            df[i]=df[i].fillna(df[i].mean())
    else:
        df[i]=df[i].fillna(df[i].mode()[0])

    print(col, "Outliers:", count)

    # step-5 Handle the outliers
# By using capping method to handle outliers
for i in num_cols:
    Q1=df[i].quantile(0.25)
    Q3=df[i].quantile(0.75)
    IQR=Q3-Q1
    LL = Q1 - 1.5 * IQR
    UL = Q3 + 1.5 * IQR
    df[i]=df[i].apply(lambda x:LL if x<LL else UL if x>UL else x)


    # step -8 splitting of the dataset
from sklearn.model_selection import train_test_split
X=df[["Experience"]]
y=df["Salary"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# step-9: train the model on training data
from sklearn.linear_model import LinearRegression
reg=LinearRegression()
model=reg.fit(X_train,y_train)
model

import joblib
joblib.dump(model,"salary_training_model.pkl")
print("Model saved successfully")