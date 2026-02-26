import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score

data = pd.read_csv("bob.csv")

plt.scatter(data["hours_studied"], data["test_grade"])
plt.title("Study Hours and Student Test Score")
plt.xlabel("Study Hours")
plt.ylabel("Student Test Scores")
plt.show()

def train_model(data_path, tolerance):
  data = pd.read_csv(data_path)

  X = data["hours_studied"].values.reshape(-1, 1)
  y = data["test_grade"].values

  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,)

  model = LinearRegression()

  model.fit(X_train, y_train)

  y_pred = model.predict(X_test)

  accurate_predictions = np.sum(np.abs(y_test - y_pred) <= tolerance)
  accuracy = accurate_predictions / len(y_test)

  return model, accuracy

model, accuracy = train_model("bob.csv", tolerance = 5)

print(f"Model Accuracy : {accuracy*100:.2f}%")

hours_studied = float(input("How many hours did you study: "))

def predict_grade(model, study_hours):
  predicted_grade = model.predict([[study_hours]])
  return predicted_grade[0]

predicted_score = predict_grade(model, hours_studied)

print(f"Predicted score for {hours_studied} study hours: {predicted_score}.")
