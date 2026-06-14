import pandas as pd

df = pd.read_csv("data/salary.csv")

print(df)

X = df[['Experience']]
y = df['Salary']

print("\nFeatures (X):")
print(X)

print("\nTarget (y):")
print(y)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:")
print(X_train)

print("\nTesting Data:")
print(X_test)
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

print("Model Training Complete")

predictions = model.predict(X_test)

print("Predictions:")
print(predictions)
print("\nActual Values:")
print(y_test.values)

print("\nPredicted Values:")
print(predictions)

from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, predictions)

print("\nMean Squared Error:")
print(mse)

new_salary = model.predict([[5]])

print("\nPredicted Salary for 5 Years Experience:")
print(new_salary)

import matplotlib.pyplot as plt

plt.scatter(X, y)

plt.plot(X, model.predict(X))

plt.xlabel("Experience")

plt.ylabel("Salary")

plt.title("Salary Prediction")

plt.show()