import numpy as np

# 순전파
def forward(x, w, b):
    return x*w+b

x = np.array([1,2,3,4,5]) # 입력
y = np.array([3,5,7,9,11]) # 정답

w = 0.0 # 가중치 초기화
b = 0.0 # 편향 초기화

y_hat = forward(x, w, b)

print(f'y_hat')