import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Multi_Linear_Regression import MultipleLinearRegression
"""
Final model comparison for housing price prediction.
Compares Simple Linear Regression, Polynomial Regression
and Multiple Linear Regression using metrics such as
R2, Adjusted R2, RMSE, MAE and MAPE. Includes bootstrap
confidence intervals, ensemble averaging, stacking
and statistical significance testing.
"""
np.random.seed(42)

df = pd.read_csv("Dataset.csv")
df = df.apply(pd.to_numeric, errors="coerce")
df = df.fillna(df.median())

X = df["area"].values.reshape(-1,1)
y = df["price"].values.reshape(-1,1)


def polynomial_features(X, degree):

    features = [np.ones(len(X))]

    for d in range(1, degree+1):
        features.append(X[:,0]**d)

    return np.vstack(features).T


def fit_model(X, y, degree):

    Xp = polynomial_features(X, degree)

    theta = np.linalg.pinv(Xp.T @ Xp) @ (Xp.T @ y)

    return theta


def predict(X, theta, degree):

    Xp = polynomial_features(X, degree)

    return Xp @ theta


theta_linear = fit_model(X, y, 1)
theta_poly = fit_model(X, y, 3)

pred_linear = predict(X, theta_linear, 1)
pred_poly = predict(X, theta_poly, 3)


mlr_model = MultipleLinearRegression(method="normal", reg="ridge", lam=1)
mlr_model.fit(np.c_[np.ones(len(X)), X], y)
pred_mlr = mlr_model.predict(np.c_[np.ones(len(X)), X])


def metrics(y, y_pred, p):

    n = len(y)

    rss = np.sum((y - y_pred)**2)
    tss = np.sum((y - np.mean(y))**2)

    r2 = 1 - rss/tss
    adj_r2 = 1 - (1-r2)*(n-1)/(n-p-1)

    rmse = np.sqrt(np.mean((y-y_pred)**2))
    mae = np.mean(np.abs(y-y_pred))
    mape = np.mean(np.abs((y-y_pred)/y))*100

    return r2, adj_r2, rmse, mae, mape


linear_metrics = metrics(y, pred_linear, 1)
poly_metrics = metrics(y, pred_poly, 3)

print("Linear Model Metrics:", linear_metrics)
print("Polynomial Model Metrics:", poly_metrics)


def bootstrap_ci(y, y_pred, metric_func, B=100):

    values = []
    n = len(y)

    for i in range(B):

        idx = np.random.choice(n, n, replace=True)

        values.append(metric_func(y[idx], y_pred[idx]))

    lower = np.percentile(values, 2.5)
    upper = np.percentile(values, 97.5)

    return lower, upper


rmse_func = lambda y,y_pred: np.sqrt(np.mean((y-y_pred)**2))

print("RMSE CI Linear:", bootstrap_ci(y, pred_linear, rmse_func))
print("RMSE CI Poly:", bootstrap_ci(y, pred_poly, rmse_func))


residuals = y - pred_poly
sigma = np.std(residuals)

x_line = np.linspace(X.min(), X.max(), 200).reshape(-1,1)

y_line = predict(x_line, theta_poly, 3)

upper = y_line + 1.96*sigma
lower = y_line - 1.96*sigma

plt.scatter(X, y, s=10)
plt.plot(x_line, y_line)

plt.fill_between(
    x_line.flatten(),
    lower.flatten(),
    upper.flatten(),
    alpha=0.3
)

plt.title("Prediction Interval")
plt.xlabel("Area")
plt.ylabel("Price")

plt.show()


ensemble_pred = (pred_linear + pred_poly + pred_mlr) / 3


stack_X = np.hstack([pred_linear, pred_poly, pred_mlr])

stack_theta = np.linalg.pinv(stack_X.T @ stack_X) @ (stack_X.T @ y)

stack_pred = stack_X @ stack_theta


results = pd.DataFrame({

"Model":["Linear","Polynomial","MLR","Ensemble","Stacking"],

"RMSE":[
np.sqrt(np.mean((y-pred_linear)**2)),
np.sqrt(np.mean((y-pred_poly)**2)),
np.sqrt(np.mean((y-pred_mlr)**2)),
np.sqrt(np.mean((y-ensemble_pred)**2)),
np.sqrt(np.mean((y-stack_pred)**2))
]

})

print(results)


error_linear = (y-pred_linear).flatten()
error_poly = (y-pred_poly).flatten()

d = error_linear - error_poly

n = len(d)
mean_d = np.mean(d)
std_d = np.std(d, ddof=1)

t_stat = mean_d / (std_d / np.sqrt(n))

print("Paired t-test between Linear and Polynomial Models")
print("t-statistic:", t_stat)

critical_value = 1.96

if abs(t_stat) > critical_value:
    print("Difference between models is statistically significant (approx 95% confidence)")
else:
    print("No statistically significant difference between models")