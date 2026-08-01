import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import joblib

######                  data
data = pd.DataFrame({
    "time" : [1, 2, 3, 4, 5, 6, 7, 8 ,9, 10, 11 ,12 ,13 ,14 ,15 ,16 ,17 , 18 , 19, 20],
    "solar": [120 ,250 , 430,600 , 800, 500, 200, 100, 750,650 ,900 , 300 , 450, 700, 150, 1000,850 ,400 , 250,950],
    "load" : [180 ,200, 250 ,300, 400, 450 ,500, 600 , 350, 500,420, 400, 380, 450 , 500,300 ,350, 500, 450,320],
    "price" : [900, 1000,1300, 2500, 3000, 1700, 900, 3500, 3200, 1800, 2800, 1100, 2100, 2900, 800, 3500, 2700, 1400, 1000, 3300],
    "battery" : [40,45, 50 ,60 ,75, 70 ,55, 30 , 80, 65, 90, 40, 55, 70, 25, 95, 88, 50, 35, 92],
    "action" : [0, 0, 1,1,1, 0 ,0, 1, 1 ,0 ,1 ,0 ,1, 1, 0, 1, 1, 0 , 0 ,1]
})
data["surplus"] = data["solar"] - data["load"]
data["ratio"] = data["solar"] / data["load"]
data.to_csv("battery_data.csv" , index=False)
data =pd.read_csv("battery_data.csv")


#####                     EDA
print(data.corr(numeric_only=True))
print(data.describe())

#####                       Visualization
plt.plot(data["time"] , data["solar"])
plt.title("solar")
plt.savefig("images/solar.png")
plt.close()
plt.plot(data["time"] , data["price"])
plt.title("price")
plt.savefig("images/price.png")
plt.close()
plt.plot(data["time"] , data["battery"])
plt.title("battery")
plt.savefig("images/battery.png")
plt.close()
plt.scatter(data["price"] , data["solar"])
plt.savefig("images/price_solar.png")
plt.close()
plt.hist(data["battery"])
plt.savefig("images/battery_hist.png")
plt.close()
plt.bar(data["time"] , data["action"])
plt.savefig("images/action.png")
plt.close()

#########                         آماده سازی داده
x = data[["solar" , "load" , "price" , "battery" , "surplus" , "ratio"]]
y = data["action"]

########                          split
x_train , x_test , y_train , y_test = train_test_split(x , y , test_size= 0.30 , random_state=42)

###################                  model
pipe = Pipeline([
    ("scaler" , StandardScaler()),
    ("model" , DecisionTreeClassifier())
])
pipe.fit(x_train ,y_train)
prediction = pipe.predict(x_test)
print(prediction)
print("accuracy_decisiontree:")
print(accuracy_score(y_test , prediction))

pipe = Pipeline([
    ("scaler" , StandardScaler()),
    ("model" , LogisticRegression())
])
pipe.fit(x_train ,y_train)
prediction = pipe.predict(x_test)
print(prediction)
print("accuracy_logistic:")
print(accuracy_score(y_test , prediction))

pipe = Pipeline([
    ("scaler" , StandardScaler()),
    ("model" , RandomForestClassifier(n_estimators=100,
                                      max_depth=5,
                                      random_state=42))
])
pipe.fit(x_train ,y_train)
prediction = pipe.predict(x_test)
print(prediction)
print("accuracy_randomforest:")
print(accuracy_score(y_test , prediction))

##############            new_predict
solar = int(input("solar:"))
load = int(input("load:"))
battery = int(input("battery:"))
price = int(input("price:"))
surplus = solar - load
ratio = solar / load
new_data = pd.DataFrame({
    "solar" :[solar],
    "load" :[load],
    "price" :[price],
    "battery" :[battery],
    "surplus" : [surplus],
    "ratio" : [ratio]
})
prediction = pipe.predict(new_data)
if prediction==0:
    print("Charge Battery")
else:
    print("Discharge Battery")

######                                  joblib
joblib.dump(pipe,"models/model_battery.pkl") 
joblib.load("model_battery.pkl") 