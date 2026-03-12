import numpy as np
import pandas as pd

"""
Multiple Linear Regression implemented from scratch.
Includes ridge and lasso regularization, feature engineering,
forward selection, backward elimination, VIF analysis,
and k-fold cross validation for lambda tuning.
"""

np.random.seed(42)
df = pd.read_csv("Dataset.csv")

df = df.apply(pd.to_numeric, errors="coerce")
df = df.fillna(df.median())

df["garage_cat"] = df["garage"].astype(str)
df = pd.get_dummies(df, columns=["garage_cat"], drop_first=True)

df["area_bedrooms"] = df["area"] * df["bedrooms"]
df["area_bathrooms"] = df["area"] * df["bathrooms"]

X_df = df.drop(columns=["price"])
y = df["price"].values.reshape(-1,1)

X_df = X_df.apply(pd.to_numeric, errors="coerce")
X_df = X_df.fillna(0)
X_df = X_df.astype(float)

X = X_df.values

mean = X.mean(axis=0)
std = X.std(axis=0)
std[std == 0] = 1

X = (X - mean) / std
X = np.c_[np.ones(len(X)), X]


def calculate_vif(df_features):

    df_features = df_features.apply(pd.to_numeric, errors="coerce")
    df_features = df_features.fillna(0)
    df_features = df_features.astype(float)

    vif_data = pd.DataFrame()
    vif_data["Feature"] = df_features.columns

    vif_values = []

    for i in range(df_features.shape[1]):

        X_temp = df_features.drop(df_features.columns[i], axis=1).values.astype(float)
        y_temp = df_features.iloc[:, i].values.reshape(-1,1).astype(float)

        X_temp = np.c_[np.ones(len(X_temp)), X_temp]

        theta = np.linalg.pinv(X_temp) @ y_temp

        y_pred = X_temp @ theta

        rss = np.sum((y_temp - y_pred) ** 2)
        tss = np.sum((y_temp - np.mean(y_temp)) ** 2)

        r2 = 1 - rss / tss
        vif = 1 / (1 - r2)

        vif_values.append(vif)

    vif_data["VIF"] = vif_values

    return vif_data


def forward_selection(X, y):

    remaining = list(range(X.shape[1]))
    selected = []

    while remaining:

        best_feature = None
        best_error = 1e20

        for feature in remaining:

            cols = selected + [feature]

            X_sub = X[:, cols]

            theta = np.linalg.pinv(X_sub.T @ X_sub) @ (X_sub.T @ y)

            pred = X_sub @ theta

            error = np.mean((y - pred) ** 2)

            if error < best_error:
                best_error = error
                best_feature = feature

        selected.append(best_feature)
        remaining.remove(best_feature)

    return selected


def backward_elimination(X, y):

    features = list(range(X.shape[1]))

    while len(features) > 1:

        errors = []

        for f in features:

            cols = [c for c in features if c != f]

            X_sub = X[:, cols]

            theta = np.linalg.pinv(X_sub.T @ X_sub) @ (X_sub.T @ y)

            pred = X_sub @ theta

            error = np.mean((y - pred) ** 2)

            errors.append((error, f))

        errors.sort()

        worst_feature = errors[-1][1]

        features.remove(worst_feature)

    return features


def p_values(X, y):

    m, n = X.shape

    theta = np.linalg.pinv(X.T @ X) @ (X.T @ y)

    pred = X @ theta

    residuals = y - pred

    sigma2 = np.sum(residuals ** 2) / (m - n)

    cov_matrix = sigma2 * np.linalg.inv(X.T @ X)

    se = np.sqrt(np.diagonal(cov_matrix))

    t_stats = theta.flatten() / se

    return t_stats

"""Multiple Linear Regression model supporting normal equation and gradient descent."""

class MultipleLinearRegression:

    def __init__(self, method="normal", reg=None, alpha=0.01, iterations=5000, lam=1):
        self.method = method
        self.reg = reg
        self.alpha = alpha
        self.iterations = iterations
        self.lam = lam

    def fit(self, X, y):

        m, n = X.shape

        if self.method == "normal":

            I = np.eye(n)
            I[0,0] = 0

            self.theta = np.linalg.inv(X.T @ X + self.lam * I) @ (X.T @ y)

        else:

            self.theta = np.zeros((n,1))

            for i in range(self.iterations):

                pred = X @ self.theta
                error = pred - y

                grad = (1/m) * (X.T @ error)

                if self.reg == "ridge":
                    grad[1:] += (self.lam/m) * self.theta[1:]

                if self.reg == "lasso":
                    grad[1:] += (self.lam/m) * np.sign(self.theta[1:])

                self.theta = self.theta - self.alpha * grad

    def predict(self, X):
        return X @ self.theta


def kfold_cv(X, y, k=5, lam_values=[0.01,0.1,1,10], reg="ridge"):

    np.random.seed(42)

    m = len(X)

    indices = np.random.permutation(m)

    fold_size = m // k

    results = []

    for lam in lam_values:

        fold_errors = []

        for i in range(k):

            start = i * fold_size
            end = start + fold_size

            val_idx = indices[start:end]

            train_idx = np.concatenate((indices[:start], indices[end:]))

            X_train = X[train_idx]
            y_train = y[train_idx]

            X_val = X[val_idx]
            y_val = y[val_idx]

            model = MultipleLinearRegression(method="normal", reg=reg, lam=lam)

            model.fit(X_train, y_train)

            pred = model.predict(X_val)

            mse = np.mean((y_val - pred) ** 2)

            fold_errors.append(mse)

        avg_error = np.mean(fold_errors)

        results.append((lam, avg_error))

    return results


if __name__ == "__main__":

    print("VIF Analysis:")
    print(calculate_vif(X_df))

    print("\nForward Selection Features:")
    print(forward_selection(X[:,1:], y))

    print("\nBackward Elimination Features:")
    print(backward_elimination(X[:,1:], y))

    print("\nt-statistics:")
    print(p_values(X, y))

    print("\nK-Fold Cross Validation Results:")

    cv_results = kfold_cv(X, y, k=5, lam_values=[0.01,0.1,1,10], reg="ridge")

    for lam, error in cv_results:
        print("Lambda:", lam, "CV MSE:", error)

    best_lambda = min(cv_results, key=lambda x: x[1])[0]

    print("\nBest Lambda from CV:", best_lambda)

    model = MultipleLinearRegression(method="normal", reg="ridge", lam=best_lambda)

    model.fit(X, y)

    predictions = model.predict(X)

    print("\nFirst 5 Predictions:")
    print(predictions[:5])

    print("\nModel Parameters (Theta):")
    print(model.theta)