import sys, os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
from dataset.mnist import load_mnist

def get_data():
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True,flatten=True, one_hot_label=False)
    return torch.from_numpy(x_test).float(), \
           torch.from_numpy(t_test).long()

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        with open(os.path.dirname(__file__) + "/sample_weight.pkl", 'rb') as f:
            network = pickle.load(f)

        self.W1 = torch.from_numpy(network['W1'])
        self.W2 = torch.from_numpy(network['W2'])
        self.W3 = torch.from_numpy(network['W3'])

        self.b1 = torch.from_numpy(network['b1'])
        self.b2 = torch.from_numpy(network['b2'])
        self.b3 = torch.from_numpy(network['b3'])

        
    def forward(self, x):
        a1 = torch.matmul(x, self.W1) + self.b1
        z1 = torch.sigmoid(a1)
        a2 = torch.matmul(z1, self.W2) + self.b2
        z2 = torch.sigmoid(a2)
        a3 = torch.matmul(z2, self.W3) + self.b3
        y = torch.softmax(a3, dim=1)
        return y

model = NeuralNetwork();
model.eval()

x, t = get_data()

batch_size = 100 # 배치 크기
accuracy_cnt = 0

for i in range(0, len(x), batch_size):
    x_batch = x[i:i+batch_size]
    y_batch = model(x_batch)
    p = torch.argmax(y_batch, dim=1)
    accuracy_cnt += torch.sum(p == t[i:i+batch_size])

print("Accuracy: " + str(float(accuracy_cnt) / len(x)))    
