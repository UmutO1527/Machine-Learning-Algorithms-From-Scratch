import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import datasets


class SVM:

    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate

        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        y_ = np.where(y <= 0, -1, 1)

        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            margins = y_ * (np.dot(X, self.w) - self.b)

            violations = margins < 1

            dw = 2 * self.lambda_param * self.w - np.dot(X.T, y_ * violations) / n_samples

            db = np.sum(y_ * violations) / n_samples

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        approx = np.dot(X, self.w) - self.b

        return np.where(np.sign(approx) == -1, 0, 1)


X, y = datasets.make_blobs(n_samples=250, n_features=2, centers=2, cluster_std=1.05, random_state=40)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=123)

clf = SVM(learning_rate=0.01, lambda_param=0.01, n_iters=1000)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)


def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)


print(f"Sıfırdan Yazılan SVM Başarısı: {accuracy(y_test, predictions) * 100:.2f}%")