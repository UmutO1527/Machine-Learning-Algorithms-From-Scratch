import numpy as np


class KMeans:
    def __init__(self, k=3, max_iters=100, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None

    def fit(self, X):
        random_indices = np.random.choice(X.shape[0], self.k, replace=False)
        self.centroids = X[random_indices]

        for _ in range(self.max_iters):
            labels = self._assign_clusters(X)

            old_centroids = self.centroids.copy()
            self._update_centroids(X, labels)
            diff = np.linalg.norm(self.centroids - old_centroids)

            if diff < self.tol:
                break

    def predict(self, X):
        return self._assign_clusters(X)

    def _assign_clusters(self, X):
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)

        return np.argmin(distances, axis=1)

    def _update_centroids(self, X, labels):
        new_centroids = np.zeros((self.k, X.shape[1]))

        for k in range(self.k):
            cluster_points = X[labels == k]

            if len(cluster_points) > 0:
                new_centroids[k] = np.mean(cluster_points, axis=0)
            else:
                new_centroids[k] = X[np.random.choice(X.shape[0])]

        self.centroids = new_centroids


if __name__ == "__main__":
    X_train = np.array([
        [1.0, 1.5], [1.2, 1.3], [0.8, 1.0], [1.1, 1.6],
        [8.0, 1.0], [8.5, 1.2], [7.8, 0.9], [8.2, 1.5],
        [8.0, 8.0], [8.3, 8.5], [7.9, 8.1], [8.5, 7.8]
    ])

    model = KMeans(k=3, max_iters=100)

    model.fit(X_train)

    print("Bulunan Merkez Noktaları (Centroids):")
    print(model.centroids)

    kumeler = model.predict(X_train)
    print("\nEğitim Verilerinin Atandığı Kümeler (0, 1 veya 2):")
    print(kumeler)