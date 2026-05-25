import numpy as np


class NeuralNetwork:

    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        self.lr = learning_rate

        np.random.seed(42)
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

    def _sigmoid(self, Z):
        Z = np.clip(Z, -250, 250)
        return 1 / (1 + np.exp(-Z))

    def _sigmoid_derivative(self, A):
        return A * (1 - A)

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self._sigmoid(self.Z1)

        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self._sigmoid(self.Z2)

        return self.A2

    def backward(self, X, Y):
        m = X.shape[0]

        dZ2 = self.A2 - Y

        dW2 = (1 / m) * np.dot(self.A1.T, dZ2)
        db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)

        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self._sigmoid_derivative(self.A1)

        dW1 = (1 / m) * np.dot(X.T, dZ1)
        db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, Y, epochs=10000):
        for epoch in range(epochs):
            self.forward(X)
            self.backward(X, Y)

            if epoch % 1000 == 0:
                loss = -np.mean(Y * np.log(self.A2 + 1e-8) + (1 - Y) * np.log(1 - self.A2 + 1e-8))
                print(f"Epoch {epoch} | Hata (Loss): {loss:.4f}")

    def predict(self, X):
        A2 = self.forward(X)
        return (A2 > 0.5).astype(int)


X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

Y = np.array([[0],
              [1],
              [1],
              [0]])

print("Ağ Eğitiliyor...\n")
nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1, learning_rate=0.5)
nn.train(X, Y, epochs=5000)

print("\n--- EĞİTİM SONRASI TAHMİNLER ---")
tahminler = nn.predict(X)
for i in range(len(X)):
    print(f"Girdi: {X[i]} | Gerçek: {Y[i][0]} | Ağın Tahmini: {tahminler[i][0]}")