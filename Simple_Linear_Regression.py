import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

"""
Simple Linear Regression implemented from scratch using gradient descent.
Includes feature normalization, learning rate decay, convergence check,
confidence interval visualization and residual analysis.
"""
"""Simple Linear Regression model using gradient descent."""
class SimpleLinearRegression:

    def __init__(self, lr=0.1, iterations=5000, tolerance=1e-6):
        self.initial_lr = lr
        self.iterations = iterations
        self.tolerance = tolerance

    def fit(self, X, y):

        X = np.array(X).reshape(-1,1)
        y = np.array(y).reshape(-1,1)

        self.mean = X.mean()
        self.std = X.std()

        X = (X - self.mean) / self.std
        X = np.c_[np.ones(len(X)), X]

        m,n = X.shape
        self.theta = np.zeros((n,1))

        lr = self.initial_lr
        self.cost_history = []

        for i in range(self.iterations):

            predictions = X @ self.theta
            error = predictions - y
            gradients = (1/m) * X.T @ error

            self.theta = self.theta - lr * gradients

            cost = (1/(2*m))*np.sum(error**2)
            self.cost_history.append(cost)

            lr = lr * 0.999

            if i>1 and abs(self.cost_history[-1]-self.cost_history[-2]) < self.tolerance:
                break

    def predict(self,X):

        X = np.array(X).reshape(-1,1)
        X = (X - self.mean) / self.std
        X = np.c_[np.ones(len(X)),X]

        return X @ self.theta


def remove_outliers(data):

    Q1 = data["price"].quantile(0.25)
    Q3 = data["price"].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5*IQR
    upper = Q3 + 1.5*IQR

    return data[(data["price"]>=lower) & (data["price"]<=upper)]


df = pd.read_csv("Dataset.csv")
df = df.apply(pd.to_numeric, errors="coerce")
df = df.fillna(df.median())

df_mean = df.copy()
df_median = df.copy()

df_mean["area"] = df_mean["area"].fillna(df_mean["area"].mean())
df_mean["price"] = df_mean["price"].fillna(df_mean["price"].mean())

df_median["area"] = df_median["area"].fillna(df_median["area"].median())
df_median["price"] = df_median["price"].fillna(df_median["price"].median())

df_mean_clean = remove_outliers(df_mean)
df_median_clean = remove_outliers(df_median)

model = SimpleLinearRegression()

X = df_mean_clean["area"]
y = df_mean_clean["price"]

model.fit(X,y)

predictions = model.predict(X)

plt.plot(model.cost_history)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Cost Function Convergence")
plt.show()

plt.scatter(X,y)

sorted_index = np.argsort(X.values)
plt.plot(X.iloc[sorted_index], predictions.flatten()[sorted_index], color="red")

plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Regression Line")
plt.show()

residuals = y.values.reshape(-1,1) - predictions

plt.scatter(predictions,residuals)
plt.axhline(0)

plt.xlabel("Predicted Price")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

m = len(X)

X_scaled = (X.values.reshape(-1,1)-model.mean)/model.std
X_scaled = np.c_[np.ones(m),X_scaled]

sigma = np.sqrt(np.sum(residuals**2)/(m-2))

XTX_inv = np.linalg.inv(X_scaled.T @ X_scaled)

se = np.sqrt(np.diagonal(XTX_inv))*sigma

z = 1.96

lower = model.theta.flatten() - z*se
upper = model.theta.flatten() + z*se

print("Model Parameters:",model.theta)
print("Confidence Interval Lower:",lower)
print("Confidence Interval Upper:",upper)

x_line = np.linspace(X.min(),X.max(),100)
y_line = model.predict(x_line)

x_scaled = (x_line-model.mean)/model.std
x_scaled = np.c_[np.ones(len(x_line)),x_scaled]

pred_var = np.sum(x_scaled @ XTX_inv * x_scaled,axis=1)

ci = z*sigma*np.sqrt(pred_var)

plt.scatter(X,y)
plt.plot(x_line,y_line,color="red")

plt.fill_between(x_line.flatten(),
                 y_line.flatten()-ci,
                 y_line.flatten()+ci,
                 alpha=0.3)

plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Regression with Confidence Band")
plt.show()

test_area = [2500]

pred_price = model.predict(test_area)

print("Predicted price for area 2500:",pred_price[0][0])