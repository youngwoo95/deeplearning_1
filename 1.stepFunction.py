import numpy as np

# 계단 함수 직접 구현
def step_function(x):
    return (x>0).astype(np.int64)
        

# 입력값(Input)
x = np.array([1, 0])

# 가중치(Weight)
w = np.array([10, 1])

# 편향(Bias)
b = -2

# 가중합 계산
#z = np.dot(x, w) + b
#z = np.matmul(x, w) + b

# 활성화 함수 (Step Function)
#y = np.int64(z > 0)
y = step_function(z)

print(z)
print(y)