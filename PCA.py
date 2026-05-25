import numpy as np


class PCA:
    def __init__(self, n_components):

        self.n_components = n_components
        self.components = None
        self.mean = None

    def fit(self, X):

        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        cov_matrix = np.cov(X_centered.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

        eigenvectors = eigenvectors.T
        idxs = np.argsort(eigenvalues)[::-1]

        eigenvalues = eigenvalues[idxs]
        eigenvectors = eigenvectors[idxs]

        self.components = eigenvectors[0:self.n_components]

    def transform(self, X):
        X_centered = X - self.mean

        return np.dot(X_centered, self.components.T)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

if __name__ == "__main__":
    np.random.seed(42)
    X = np.random.rand(10, 3)

    print("Orijinal Veri Seti (İlk 3 Satır, 3 Boyutlu):")
    print(X[:3])
    print(f"Orijinal Veri Boyutu: {X.shape}\n")

    pca = PCA(n_components=2)

    X_projected = pca.fit_transform(X)

    print("İndirgenmiş Veri Seti (İlk 3 Satır, 2 Boyutlu):")
    print(X_projected[:3])
    print(f"İndirgenmiş Veri Boyutu: {X_projected.shape}")