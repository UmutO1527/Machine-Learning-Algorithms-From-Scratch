import numpy as np


class KNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):

        self.X_train = X
        self.y_train = y

    def predict(self, X):

        y_pred = [self._predict(x) for x in X]
        return np.array(y_pred)

    def _predict(self, x):

        distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        k_indices = np.argsort(distances)[:self.k]

        k_nearest_labels = self.y_train[k_indices]

        unique_labels, counts = np.unique(k_nearest_labels, return_counts=True)
        most_common = unique_labels[np.argmax(counts)]

        return most_common

if __name__ == "__main__":
    X_train = np.array([
        [1.0, 2.0], [1.5, 1.8], [2.0, 2.2],
        [8.0, 8.0], [9.0, 7.5], [8.5, 9.0]
    ])


    y_train = np.array([0, 0, 0, 1, 1, 1])

    X_test = np.array([
        [1.2, 1.9],
        [8.2, 8.5],
        [5.0, 5.0]
    ])

    model = KNN(k=3)

    model.fit(X_train, y_train)

    tahminler = model.predict(X_test)

    print("Test Verileri:")
    print(X_test)
    print("\nTahmin Edilen Sınıflar:")
    print(tahminler)