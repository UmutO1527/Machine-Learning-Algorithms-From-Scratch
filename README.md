# Machine-Learning-Algorithms-From-Scratch
A collection of machine learning algorithms implemented from scratch using only NumPy. This repository was created to deeply understand the mathematical foundations and internal mechanics of machine learning models instead of relying on high-level libraries.

* Testing
* Validation
* Performance comparison

---

## Algorithms Included

### Supervised Learning

* Linear Regression
* Logistic Regression
* K-Nearest Neighbors (KNN)
* Decision Tree
* Random Forest
* Neural Network
* Support Vector Machine (SVM)

### Unsupervised Learning

* K-Means Clustering
* Principal Component Analysis (PCA)

---

## Goals of This Repository

This project focuses on:

* Understanding ML algorithms mathematically
* Implementing models manually with NumPy
* Learning optimization and vectorization
* Building intuition for AI systems
* Recreating core ML systems without frameworks

---

## Technologies Used

* Python
* NumPy
* Scikit-learn (testing only)
* Matplotlib *(optional for visualization)*

---

## Repository Structure

```bash
MachineLearningFromScratch/
│
├── DecisionTree/
├── KMeans/
├── KNN/
├── Linear Regression/
├── Logistic Regression/
├── Neural Network/
├── PCA/
├── Random Forest/
├── Support Vector Machine/
│
└── README.md
```

---

## Philosophy

Most machine learning libraries hide the internal workings of algorithms behind a few lines of code.

This repository takes the opposite approach.

Every algorithm here is written manually to understand:

* Gradient descent
* Information gain
* Backpropagation
* Distance metrics
* Entropy
* Eigenvectors
* Ensemble learning
* Optimization

The goal is not convenience.
The goal is understanding.

---

## Example

Example of training a model manually:

```python
model = LinearRegression(
    learning_rate=0.01,
    n_iterations=1000
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
```

---

## Why NumPy?

Using only NumPy forces the implementation to stay close to:

* Linear algebra
* Matrix operations
* Real ML computations

This helps build strong fundamentals for:

* Deep Learning
* AI Engineering
* Research
* Model Optimization

---

## Future Plans

* Gradient Boosting
* XGBoost-style trees
* Transformers from scratch
* CNN implementation
* RNN/LSTM implementation
* Reinforcement Learning
* CUDA/GPU acceleration experiments

---

## Learning Outcomes

By building these algorithms manually, this repository explores:

* How machine learning models actually work
* Why optimization techniques matter
* Computational tradeoffs
* Bias vs variance
* Numerical stability
* Vectorized programming

---

## Disclaimer

These implementations are educational projects focused on learning and understanding machine learning systems.

They are not optimized for production use.

---

## License

MIT License

---

## Author

Developed by Umut

AI & Engineering Student passionate about building intelligent systems from first principles.
