import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

"""
Polynomial Regression implemented from scratch.
Includes polynomial feature generation, regularization,
k-fold cross validation for degree selection,
learning curves, AIC/BIC metrics and spline regression.
"""

df = pd.read_csv("Dataset.csv")
df = df.apply(pd.to_numeric, errors="coerce")
df = df.fillna(df.median())

df = df.apply(pd.to_numeric, errors="coerce")
df["area"] = df["area"].fillna(df["area"].median())
df["price"] = df["price"].fillna(df["price"].median())
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna()

X = df["area"].values.reshape(-1,1)
y = df["price"].values.reshape(-1,1)


def polynomial_features(X, degree):
    features = [np.ones(len(X))]
    for d in range(1,degree+1):
        features.append(X[:,0]**d)
    return np.vstack(features).T


def scale(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std==0] = 1
    X_scaled = (X-mean)/std
    X_scaled[:,0] = 1
    return X_scaled, mean, std

"""Polynomial Regression model using gradient descent with regularization."""

class PolynomialRegression:

    def __init__(self, degree=1, lam=1, lr=0.001, iterations=5000):
        self.degree = degree
        self.lam = lam
        self.lr = lr
        self.iterations = iterations

    def fit(self,X,y):

        Xp = polynomial_features(X,self.degree)

        Xp,self._mean,self._std = scale(Xp)

        m,n = Xp.shape

        self.theta = np.zeros((n,1))

        prev_cost = 1e20

        for i in range(self.iterations):

            pred = Xp @ self.theta
            error = pred - y

            grad = (1/m)*(Xp.T @ error)
            grad[1:] += (self.lam/m)*self.theta[1:]

            self.theta -= self.lr*grad

            cost = np.mean(error**2)

            if abs(prev_cost-cost) < 1e-6:
                break

            prev_cost = cost

    def predict(self,X):

        Xp = polynomial_features(X,self.degree)

        Xp = (Xp-self._mean)/self._std
        Xp[:,0] = 1

        return Xp @ self.theta


def kfold_cv(X,y,degree,k=5):

    perm = np.random.permutation(len(X))
    X = X[perm]
    y = y[perm]

    n = len(X)
    fold = n//k
    mse_list = []

    for i in range(k):

        start = i*fold
        end = start+fold

        X_test = X[start:end]
        y_test = y[start:end]

        X_train = np.vstack((X[:start],X[end:]))
        y_train = np.vstack((y[:start],y[end:]))

        model = PolynomialRegression(degree)
        model.fit(X_train,y_train)

        pred = model.predict(X_test)

        mse = np.mean((pred-y_test)**2)

        mse_list.append(mse)

    return np.mean(mse_list)


degrees = range(1,6)

cv_scores = []

for d in degrees:
    score = kfold_cv(X,y,d)
    cv_scores.append(score)

plt.plot(degrees,cv_scores,marker="o")
plt.xlabel("Polynomial Degree")
plt.ylabel("CV MSE")
plt.title("Validation Curve")
plt.show()

best_degree = degrees[np.argmin(cv_scores)]

print("Best Degree:",best_degree)


train_sizes = [0.2,0.4,0.6,0.8]

train_error = []
val_error = []

for frac in train_sizes:

    size = int(len(X)*frac)

    X_train = X[:size]
    y_train = y[:size]

    X_val = X[size:]
    y_val = y[size:]

    model = PolynomialRegression(best_degree)

    model.fit(X_train,y_train)

    pred_train = model.predict(X_train)
    pred_val = model.predict(X_val)

    train_error.append(np.mean((pred_train-y_train)**2))
    val_error.append(np.mean((pred_val-y_val)**2))

plt.plot(train_sizes,train_error,label="Train")
plt.plot(train_sizes,val_error,label="Validation")
plt.xlabel("Training Size")
plt.ylabel("MSE")
plt.title("Learning Curve")
plt.legend()
plt.show()


model = PolynomialRegression(best_degree)
model.fit(X,y)

pred = model.predict(X)

rss = np.sum((y-pred)**2)

n = len(y)
k = best_degree+1

AIC = n*np.log(rss/n)+2*k
BIC = n*np.log(rss/n)+k*np.log(n)

print("AIC:",AIC)
print("BIC:",BIC)


x_line = np.linspace(X.min(),X.max(),200).reshape(-1,1)
y_line = model.predict(x_line)

plt.scatter(X,y,s=10)
plt.plot(x_line,y_line,color="red")
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Polynomial Regression")
plt.show()


def spline_regression(X,y,knot):

    Xs = np.column_stack([X[:,0],np.maximum(0,X[:,0]-knot)**3])
    Xs = np.c_[np.ones(len(Xs)),Xs]

    theta = np.linalg.pinv(Xs.T@Xs)@(Xs.T@y)

    return theta


theta_spline = spline_regression(X,y,2000)

print("Spline model parameters:",theta_spline)


X_small = X[:500]
y_small = y[:500]

def polynomial_kernel(X1,X2,degree):
    return (X1@X2.T + 1)**degree


K = polynomial_kernel(X_small,X_small,3)

alpha = np.linalg.pinv(K + 1e-6*np.eye(len(K))) @ y_small

pred_kernel = K @ alpha

print("Kernel regression MSE:",np.mean((pred_kernel-y_small)**2))


bias = np.mean((pred - y)**2)
variance = np.var(pred)

print("Bias:",bias)
print("Variance:",variance)