import numpy as np

def relu(x):
    return np.maximum(0, x)

x = np.array([1, 2, 3])
y = np.array([4, 5, 6])

z = np.dot(x, y)

result = relu(z)
print(result)