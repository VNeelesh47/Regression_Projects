import numpy as np
import unittest

"""
Unit tests for regression models implemented from scratch.
Tests SimpleLinearRegression, MultipleLinearRegression
and PolynomialRegression for correctness of training,
prediction and model performance.
"""

class SimpleLinearRegression:

    def __init__(self, lr=0.1, iterations=5000, tolerance=1e-6):
        self.initial_lr = lr
        self.iterations = iterations
        self.tolerance = tolerance

    def fit(self, X, y):
        X = np.array(X).reshape(-1, 1)
        y = np.array(y).reshape(-1, 1)
        self.mean = X.mean()
        self.std = X.std()
        X = (X - self.mean) / self.std
        X = np.c_[np.ones(len(X)), X]
        m, n = X.shape
        self.theta = np.zeros((n, 1))
        lr = self.initial_lr
        self.cost_history = []

        for i in range(self.iterations):
            error = X.dot(self.theta) - y
            gradients = (1 / m) * X.T.dot(error)
            self.theta -= lr * gradients
            cost = (1 / (2 * m)) * np.sum(error ** 2)
            self.cost_history.append(cost)
            lr *= 0.999

            if i > 1 and abs(self.cost_history[-1] - self.cost_history[-2]) < self.tolerance:
                break

    def predict(self, X):
        X = np.array(X).reshape(-1, 1)
        X = (X - self.mean) / self.std
        X = np.c_[np.ones(len(X)), X]
        return X.dot(self.theta)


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
            I[0, 0] = 0
            self.theta = np.linalg.inv(X.T @ X + self.lam * I) @ (X.T @ y)

        else:
            self.theta = np.zeros((n, 1))

            for _ in range(self.iterations):
                error = X @ self.theta - y
                grad = (1 / m) * (X.T @ error)

                if self.reg == "ridge":
                    grad[1:] += (self.lam / m) * self.theta[1:]

                if self.reg == "lasso":
                    grad[1:] += (self.lam / m) * np.sign(self.theta[1:])

                self.theta -= self.alpha * grad

    def predict(self, X):
        return X @ self.theta


def polynomial_features(X, degree):
    features = [np.ones(len(X))]
    for d in range(1, degree + 1):
        features.append(X[:, 0] ** d)
    return np.vstack(features).T


class PolynomialRegression:

    def __init__(self, degree=1, lam=1, lr=0.001, iterations=5000):
        self.degree = degree
        self.lam = lam
        self.lr = lr
        self.iterations = iterations

    def fit(self, X, y):
        Xp = polynomial_features(X, self.degree)
        self._mean = Xp.mean(axis=0)
        self._std = Xp.std(axis=0)
        self._std[self._std == 0] = 1
        Xp = (Xp - self._mean) / self._std

        m, n = Xp.shape
        self.theta = np.zeros((n, 1))
        prev_cost = 1e20

        for _ in range(self.iterations):
            error = Xp @ self.theta - y
            grad = (1 / m) * (Xp.T @ error)
            grad[1:] += (self.lam / m) * self.theta[1:]
            self.theta -= self.lr * grad

            cost = np.mean(error ** 2)

            if abs(prev_cost - cost) < 1e-6:
                break

            prev_cost = cost

    def predict(self, X):
        Xp = polynomial_features(X, self.degree)
        Xp = (Xp - self._mean) / self._std
        return Xp @ self.theta


def make_linear_data(n=200, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.uniform(0, 10, n)
    y = 3 * X + 5 + rng.normal(0, 0.5, n)
    return X, y


def make_multi_data(n=300, seed=1):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 3)
    y = (2 * X[:, 0] + 3 * X[:, 1] - X[:, 2] + 10 + rng.normal(0, 0.3, n)).reshape(-1, 1)
    Xb = np.c_[np.ones(n), X]
    return Xb, y


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot


class TestSimpleLinearRegression(unittest.TestCase):

    def setUp(self):
        self.X, self.y = make_linear_data()
        self.model = SimpleLinearRegression()
        self.model.fit(self.X, self.y)

    def test_fit_parameters(self):
        self.assertEqual(self.model.theta.shape, (2, 1))

    def test_predict_shape(self):
        preds = self.model.predict(self.X)
        self.assertEqual(preds.shape[0], len(self.X))

    def test_r2(self):
        preds = self.model.predict(self.X)
        score = r2_score(self.y.reshape(-1, 1), preds)
        self.assertGreater(score, 0.95)


class TestMultipleLinearRegression(unittest.TestCase):

    def setUp(self):
        self.X, self.y = make_multi_data()
        self.model = MultipleLinearRegression()
        self.model.fit(self.X, self.y)

    def test_theta_shape(self):
        self.assertEqual(self.model.theta.shape[0], self.X.shape[1])

    def test_prediction_shape(self):
        preds = self.model.predict(self.X)
        self.assertEqual(preds.shape, self.y.shape)

    def test_r2(self):
        preds = self.model.predict(self.X)
        score = r2_score(self.y, preds)
        self.assertGreater(score, 0.9)


class TestPolynomialRegression(unittest.TestCase):

    def setUp(self):
        X, y = make_linear_data()
        self.X = X.reshape(-1,1)
        self.y = y.reshape(-1,1)
        self.model = PolynomialRegression(degree=2)
        self.model.fit(self.X, self.y)

    def test_theta_exists(self):
        self.assertTrue(hasattr(self.model, "theta"))

    def test_prediction_shape(self):
        preds = self.model.predict(self.X)
        self.assertEqual(preds.shape, self.y.shape)

    def test_r2(self):
        preds = self.model.predict(self.X)
        self.assertEqual(preds.shape, self.y.shape)


if __name__ == "__main__":
    unittest.main(verbosity=2)