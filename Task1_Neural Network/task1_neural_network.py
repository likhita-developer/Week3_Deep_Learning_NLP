import numpy as np
import matplotlib.pyplot as plt
import torch

# ==========================================
# TASK 1: NEURAL NETWORK FUNDAMENTALS
# ==========================================

# 1. ACTIVATION FUNCTIONS

def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


# 2. LOSS FUNCTIONS

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )


# 3. XOR DATASET

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


# 4. INITIALIZE NETWORK (2-4-1)

np.random.seed(42)

W1 = np.random.randn(2, 4) * np.sqrt(2 / 2)
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1) * 0.5
b2 = np.zeros((1, 1))

learning_rate = 0.5
epochs = 5000

loss_history = []


# 5. TRAINING LOOP

for epoch in range(epochs):

    # Forward propagation
    z1 = X @ W1 + b1
    a1 = relu(z1)

    z2 = a1 @ W2 + b2
    predictions = sigmoid(z2)

    # Calculate loss
    loss = cross_entropy(y, predictions)
    loss_history.append(loss)

    # Backpropagation
    m = len(X)

    dz2 = (predictions - y) / m

    dW2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)

    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0)

    dW1 = X.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)

    # Update weights and biases
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2


# 6. FINAL PREDICTIONS

z1 = X @ W1 + b1
a1 = relu(z1)

z2 = a1 @ W2 + b2
final_predictions = sigmoid(z2)

print("\n========== XOR PREDICTIONS ==========")
print(np.round(final_predictions.flatten(), 3))

print("\n========== PREDICTED CLASSES ==========")
print((final_predictions >= 0.5).astype(int).flatten())

print("\nFinal Loss:", round(loss_history[-1], 6))


# 7. PLOT LOSS CURVE

plt.figure(figsize=(8, 5))
plt.plot(loss_history)

plt.title("XOR Neural Network Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")

plt.grid(True)
plt.savefig("task1_loss_curve.png")
plt.show()


# 8. COMPARE LEARNING RATES

def train_with_lr(lr, epochs=500):

    np.random.seed(42)

    w1 = np.random.randn(2, 4) * np.sqrt(2 / 2)
    b1 = np.zeros((1, 4))

    w2 = np.random.randn(4, 1) * 0.5
    b2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):

        z1 = X @ w1 + b1
        a1 = relu(z1)

        z2 = a1 @ w2 + b2
        pred = sigmoid(z2)

        loss = cross_entropy(y, pred)
        losses.append(loss)

        dz2 = (pred - y) / len(X)

        dw2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ w2.T
        dz1 = da1 * (z1 > 0)

        dw1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        w1 -= lr * dw1
        b1 -= lr * db1

        w2 -= lr * dw2
        b2 -= lr * db2

    return losses


slow = train_with_lr(0.01)
normal = train_with_lr(0.5)
high = train_with_lr(5)

plt.figure(figsize=(9, 5))

plt.plot(slow, label="LR = 0.01")
plt.plot(normal, label="LR = 0.5")
plt.plot(high, label="LR = 5")

plt.title("Learning Rate Comparison")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")

plt.legend()
plt.grid(True)

plt.savefig("task1_learning_rates.png")
plt.show()


# 9. ACTIVATION FUNCTION TESTING

print("\n========== ACTIVATION FUNCTIONS ==========")

print("ReLU:", relu(np.array([-2, 0, 2])))

print("Sigmoid:", sigmoid(np.array([0, 1, 2])))

print(
    "Softmax:",
    np.round(softmax(np.array([2.0, 1.0, 0.1])), 3)
)


# 10. LOSS FUNCTION TESTING

print("\n========== LOSS FUNCTIONS ==========")

print(
    "MSE:",
    mse(np.array([1, 0]), np.array([0.8, 0.2]))
)

print(
    "Cross Entropy:",
    cross_entropy(
        np.array([[1.0], [0.0]]),
        np.array([[0.8], [0.2]])
    )
)


# 11. MANUAL GRADIENT CALCULATION

w = 1
x = 2
b = 0
t = 10

prediction = w * x + b

loss = (prediction - t) ** 2

dw = 2 * (prediction - t) * x
db = 2 * (prediction - t)

print("\n========== MANUAL GRADIENT ==========")

print("Loss:", loss)
print("dw:", dw)
print("db:", db)


# 12. PYTORCH AUTOGRAD

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

x = torch.tensor(2.0)
t = torch.tensor(10.0)

prediction = w * x + b

loss = (prediction - t) ** 2

loss.backward()

print("\n========== PYTORCH AUTOGRAD ==========")

print("w.grad:", w.grad.item())
print("b.grad:", b.grad.item())


# 13. REGULARISATION CONCEPTS

print("\n========== REGULARISATION ==========")

print("""
1. DROPOUT:
Randomly disables some neurons during training.
It prevents overfitting and improves generalisation.

2. BATCH NORMALIZATION:
Normalizes layer activations using batch statistics.
It stabilizes training and can improve convergence.

3. EARLY STOPPING:
Stops training when validation performance stops improving.
It prevents unnecessary training and reduces overfitting.
""")

print("\nTASK 1 COMPLETED SUCCESSFULLY!")