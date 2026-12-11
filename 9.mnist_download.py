import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dataset.mnist import load_mnist

# 처음 한 번은 몇분 정도 걸림
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=True, normalize=False)

# 각 데이터 형상 출력
print(f'{x_train.shape=}')
print(f'{t_train.shape=}')
print(f'{x_test.shape=}')
print(f'{t_test.shape=}')