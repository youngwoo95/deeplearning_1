def numerical_diff(f, x):
    h = 1e-4
    return (f(x+h) - f(x-h)) / (2 * h)

def function_1(x):
    a =  0.01*x**2 + 0.1*x
    #print(f'{a=}')
    return a

def function_2(x):
    return x[0]**2 + x[1]**2

def numerical_gradient(f, x):
    h = 1e-4 # 0.0001
    grad = np.zeros_like(x) # x와 형상이 같은 배열을 생성

    for idx in range(x.size):
        tmp_val = x[idx]

        # f(x+h) 계산
        x[idx] = tmp_val + h # x[0] = 3.0001
        fxh1 = f(x) # 3.0001 4.0 -> 3.0001**2 + 4.0**2 = 25.00060001

        # f(x-h) 계산
        x[idx] = tmp_val - h # x[0] = 2.9999
        fxh2 = f(x) # 2.9999 4.0 -> 2.9999**2 + 4.0**2 = 24.99940001
        grad[idx] = (fxh1 - fxh2) / (2*h) # 2 * 0.0001 = (25.00060001 - 24.99940001) / 0.0002 = 6.0
        x[idx] = tmp_val # 값 복원

    return grad

import numpy as np
import matplotlib.pylab as plt

x = np.arange(0.0, 20.0, 0.1) # 0에서 20까지 0.1 간격의 배열 x를 만든다. (20은 미포함.)
y = function_1(x)
#print(f'{y=}')


#print(f'{numerical_diff(function_1, 5)=}')
#print(f'{numerical_diff(function_1, 10)=}')

print(f'{numerical_gradient(function_2, np.array([3.0, 4.0]))}')

point = np.array([3.0, 4.0])
grad = numerical_gradient(function_2, point)

plt.scatter(point[0], point[1], color='black')
plt.quiver(
    point[0], point[1],  # 화살표 시작점 (3, 4)
    grad[0], grad[1],    # 오른쪽으로 약 6, 위로 약 8
    angles='xy', scale_units='xy', scale=1,
    color='red',
)

plt.xlim(0, 11)
plt.ylim(0, 14)
plt.gca().set_aspect('equal')  # 가로 한 칸과 세로 한 칸의 크기를 같게
plt.xlabel('x[0]')
plt.ylabel('x[1]')
plt.grid()
plt.show()
#print(f'{numerical_gradient(function_2, np.array([0.0, 2.0]))}')
#print(f'{numerical_gradient(function_2, np.array([3.0, 0.0]))}')

