import numpy as np

np.random.seed(1)

input_size = 2
hidden_size = 3
output_size = 1

# XOR problem
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
Y = np.array([[0], [1], [1], [0]], dtype=np.float32)

m = X.shape[0]

W1 = np.random.uniform(0, 1, (2, 3))
b1 = np.zeros((1, 3))

W2 = np.random.uniform(0, 1, (3, 1))
b2 = np.zeros((1, 1))

Z1 = None
A1 = None

Z2 = None
Y_hat = None

dL_dZ2 = None
dL_dW2 = None
dL_db2 = None

dL_dA1 = None
dL_dZ1 = None
dL_dW1 = None
dL_db1 = None

def relu(z):
    return np.maximum(z, 0)

def relu_derivative(z):
    return (z > 0).astype(np.float32)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def binary_cross_entropy(y, y_hat):
    epsilon = 1e-08
    y_hat = np.clip(y_hat, epsilon, 1 - epsilon)
    return -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

def forward():
    global Z1, A1, Z2, Y_hat
    
    Z1 = X @ W1 + b1
    A1 = relu(Z1)
    
    Z2 = A1 @ W2 + b2
    Y_hat = sigmoid(Z2)

    return Y_hat

def backward():
    global dL_dZ2, dL_dW2, dL_db2
    global dL_dA1, dL_dZ1, dL_dW1, dL_db1
    
    dL_dZ2 = (Y_hat - Y) / m
    dL_dW2 = A1.T @ dL_dZ2
    dL_db2 = np.sum(dL_dZ2, axis=0, keepdims=True)

    dL_dA1 = dL_dZ2 @ W2.T
    dL_dZ1 = dL_dA1 * relu_derivative(Z1)
    dL_dW1 = X.T @ dL_dZ1
    dL_db1 = np.sum(dL_dZ1, axis=0, keepdims=True)

def update_parameters(learning_rate):
    global W1, b1, W2, b2
    W2 -= learning_rate * dL_dW2
    b2 -= learning_rate * dL_db2
    W1 -= learning_rate * dL_dW1
    b1 -= learning_rate * dL_db1

epochs = 1000
learning_rate = 0.4

for epoch in range(epochs):
    y_pred = forward()
    loss = binary_cross_entropy(Y, y_pred)
    backward()
    update_parameters(learning_rate)
    accuracy = np.mean((y_pred > 0.5).astype(np.float32) == Y) * 100
    if (epoch+1) % 100 == 0:
        print(f"Epoch: [{epoch+1}/{epochs}], Loss: {loss:.4f}, Accuracy: {accuracy:.2f}%")
