from sklearn.ensemble import RandomForestClassifier
import pandas as pd


data = pd.read_excel("iris-train.xlsx")

x = data.iloc[:,:-1]
y = data.iloc[: , -1]

model = RandomForestClassifier()
model.fit(x,y)

predictions = model.predict([[5.4 , 3 , 4.5,1.5]])
print(predictions)