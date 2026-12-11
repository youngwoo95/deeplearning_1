def numerical_diff(f, x):
    h = 1e-4
    return (f(x+h) - f(x-h)) / (2 * h)

def function_1(x):
    a =  0.01*x**2 + 0.1*x
    #print(f'{a=}')
    return a

def function_2(x):
    return x[0]**2 + x[1]**2

import numpy as np
import matplotlib.pylab as plt

x = np.arange(0.0, 20.0, 0.1) # 0에서 20까지 0.1 간격의 배열 x를 만든다. (20은 미포함.)
y = function_1(x)
#print(f'{y=}')

print(f'{numerical_diff(function_1, 5)=}')
print(f'{numerical_diff(function_1, 10)=}')

plt.xlabel('x')
plt.ylabel('f(x)')
plt.plot(x, y)
plt.show()