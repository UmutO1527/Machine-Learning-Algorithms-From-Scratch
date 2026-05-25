import numpy as np


class LinearRegression:
    def __init__(self, learning_rate= 0.01, n_iterations = 100):
        self.lr = learning_rate
        self.n_iters = n_iterations
        self.weights = None
        self.bias = None


    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for i in range(self.n_iters):
            y_predict = np.dot(X, self.weights) + self.bias

            dw = (1 / n_samples) * np.dot(X.T, (X - y_predict))
            db = (1 / n_samples) * np.sum(y - y_predict)

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

