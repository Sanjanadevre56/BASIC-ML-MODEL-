from sklearn.ensemble import RandomForestClassifier
import pandas as pd


data = pd.read_excel("iris-train.xlsx")

x = data.iloc[:,:-1]
y = data.iloc[: , -1]

model = RandomForestClassifier()
model.fit(x,y)

#testing 
data_test = pd.read_excel("iris-test.xlsx")
x_test = data_test.iloc[: , :-1]
y_test = data_test.iloc[:,-1]
actual = y_test.values

predictions = model.predict(x_test)

count = 0
for i in range(0 , len(actual)):
    if predictions[i]==actual[i]:
        count+=1
print((count*100)/len(actual))


