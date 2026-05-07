from sklearn.ensemble import RandomForestClassifier
import pandas as pd


data = pd.read_excel("iris-train.xlsx")

x = data.iloc[:,:-1]
y = data.iloc[: , -1]

model = RandomForestClassifier()
model.fit(x,y)


data_test = pd.read_excel("iris-test.xlsx")
x_test = data_test.iloc[: , :-1] 
y_test = data_test.iloc[:,-1]

predictions = model.predict(x_test)
print(predictions)



 