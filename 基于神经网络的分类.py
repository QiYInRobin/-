"""
手写一个简单的前馈神经网络进行分类（纯 NumPy 实现）。

功能：
- 生成三类高斯点云数据
- 实现一个两层（1 个隐藏层）全连接网络（ReLU + Softmax）
- 使用交叉熵损失和小批量 SGD 训练
- 输出训练损失/准确率，并绘制决策边界和训练数据

运行：
python 基于神经网络的分类.py

依赖：`numpy`，可选 `matplotlib`（用于可视化）
"""

import numpy as np
import math
import sys

try:
	import matplotlib.pyplot as plt
	_HAS_MATPLOTLIB = True
except Exception:
	_HAS_MATPLOTLIB = False


def generate_blobs(n_per_class=150, std=0.5, seed=0):
	"""生成 3 类二维高斯分布点。

	返回：X (N,2), y (N,) 整数标签 0/1/2
	"""
	rng = np.random.RandomState(seed)
	centers = [(-2.0, 0.0), (2.0, 0.0), (0.0, 2.5)]
	Xs = []
	ys = []
	for i, c in enumerate(centers):
		pts = rng.normal(loc=c, scale=std, size=(n_per_class, 2))
		Xs.append(pts)
		ys.append(np.full(n_per_class, i, dtype=np.int64))
		
	X = np.vstack(Xs)
	y = np.concatenate(ys)
	# 打乱
	idx = rng.permutation(len(y))
	return X[idx], y[idx]


def one_hot(y, C):
	Y = np.zeros((y.shape[0], C), dtype=np.float32)
	Y[np.arange(y.shape[0]), y] = 1.0
	return Y


def softmax(z):
	z = z - np.max(z, axis=1, keepdims=True)
	exp = np.exp(z)
	return exp / np.sum(exp, axis=1, keepdims=True)


def relu(x):
	return np.maximum(0, x)


def drelu(x):
	return (x > 0).astype(x.dtype)


class SimpleNN:
	"""纯 NumPy 的简单前馈神经网络：输入 -> ReLU(hidden) -> Softmax(output)

	参数：
	- n_in: 输入维度
	- n_hidden: 隐藏层神经元数量
	- n_out: 输出类别数
	"""

	def __init__(self, n_in, n_hidden, n_out, seed=0):
		rng = np.random.RandomState(seed)
		# Xavier 初始化
		self.W1 = rng.randn(n_in, n_hidden) * math.sqrt(2.0 / (n_in + n_hidden))
		self.b1 = np.zeros((1, n_hidden))
		self.W2 = rng.randn(n_hidden, n_out) * math.sqrt(2.0 / (n_hidden + n_out))
		self.b2 = np.zeros((1, n_out))

	def forward(self, X):
		z1 = X.dot(self.W1) + self.b1
		a1 = relu(z1)
		z2 = a1.dot(self.W2) + self.b2
		y_pred = softmax(z2)
		cache = (X, z1, a1, z2, y_pred)
		return y_pred, cache

	def compute_loss(self, y_pred, y_onehot, reg=1e-4):
		# 平均交叉熵 + L2
		N = y_pred.shape[0]
		eps = 1e-12
		loss_ce = -np.sum(y_onehot * np.log(y_pred + eps)) / N
		reg_term = 0.5 * reg * (np.sum(self.W1 * self.W1) + np.sum(self.W2 * self.W2))
		return loss_ce + reg_term

	def backward(self, cache, y_onehot, reg=1e-4):
		X, z1, a1, z2, y_pred = cache
		N = X.shape[0]
		# 输出层梯度
		dz2 = (y_pred - y_onehot) / N
		dW2 = a1.T.dot(dz2) + reg * self.W2
		db2 = np.sum(dz2, axis=0, keepdims=True)
		# 隐藏层
		da1 = dz2.dot(self.W2.T)
		dz1 = da1 * drelu(z1)
		dW1 = X.T.dot(dz1) + reg * self.W1
		db1 = np.sum(dz1, axis=0, keepdims=True)
		grads = {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}
		return grads

	def update(self, grads, lr=1e-2):
		self.W1 -= lr * grads['W1']
		self.b1 -= lr * grads['b1']
		self.W2 -= lr * grads['W2']
		self.b2 -= lr * grads['b2']


def accuracy(y_pred_probs, y_true):
	preds = np.argmax(y_pred_probs, axis=1)
	return np.mean(preds == y_true)


def train(model, X, y, epochs=200, batch_size=64, lr=1e-2, reg=1e-4, verbose=True):
	N = X.shape[0]
	C = np.max(y) + 1
	y_onehot = one_hot(y, C)
	for epoch in range(1, epochs + 1):
		# 小批量随机
		idx = np.random.permutation(N)
		X_shuf = X[idx]
		Y_shuf = y_onehot[idx]
		for i in range(0, N, batch_size):
			xb = X_shuf[i:i+batch_size]
			yb = Y_shuf[i:i+batch_size]
			y_pred, cache = model.forward(xb)
			grads = model.backward(cache, yb, reg=reg)
			model.update(grads, lr=lr)

		# 评估
		y_pred_all, _ = model.forward(X)
		loss = model.compute_loss(y_pred_all, y_onehot, reg=reg)
		acc = accuracy(y_pred_all, y)
		if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == 1):
			print(f"Epoch {epoch:3d}/{epochs}  loss={loss:.4f}  acc={acc*100:.2f}%")


def plot_decision_boundary(model, X, y, res=200):
	if not _HAS_MATPLOTLIB:
		print("matplotlib 未安装，跳过可视化。")
		return
	x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
	y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
	xx, yy = np.meshgrid(np.linspace(x_min, x_max, res), np.linspace(y_min, y_max, res))
	grid = np.c_[xx.ravel(), yy.ravel()]
	probs, _ = model.forward(grid)
	preds = np.argmax(probs, axis=1).reshape(xx.shape)
	plt.figure(figsize=(7, 6))
	plt.contourf(xx, yy, preds, alpha=0.3, cmap='viridis')
	plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k', cmap='viridis')
	plt.title('Decision boundary')
	plt.show()


def main():
	# 生成数据
	X, y = generate_blobs(n_per_class=200, std=0.6, seed=1)
	# 训练/测试分割（手动）
	N = X.shape[0]
	split = int(0.8 * N)
	X_train, y_train = X[:split], y[:split]
	X_test, y_test = X[split:], y[split:]

	n_in = X.shape[1]
	n_hidden = 32
	n_out = int(np.max(y) + 1)

	model = SimpleNN(n_in=n_in, n_hidden=n_hidden, n_out=n_out, seed=123)
	print('开始训练...')
	train(model, X_train, y_train, epochs=200, batch_size=64, lr=0.05, reg=1e-4)

	# 最终评估
	y_pred_test, _ = model.forward(X_test)
	test_acc = accuracy(y_pred_test, y_test)
	print(f"测试集准确率: {test_acc*100:.2f}%")

	# 可视化决策边界
	plot_decision_boundary(model, X, y)


# ------------------------
# 线性模型实现：感知机/Logistic/Softmax 回归
# ------------------------

def sigmoid(z):
	return 1.0 / (1.0 + np.exp(-z))


class Perceptron:
	"""简单感知机（使用阶跃激活），适用于线性可分二分类，只演示学习规则。"""

	def __init__(self, n_in):
		self.w = np.zeros((n_in,))
		self.b = 0.0

	def predict(self, X):
		return (X.dot(self.w) + self.b > 0).astype(np.int64)

	def fit(self, X, y, epochs=10, lr=1.0):
		# y 应为 {0,1}
		for epoch in range(epochs):
			for xi, yi in zip(X, y):
				pred = 1 if xi.dot(self.w) + self.b > 0 else 0
				if pred != yi:
					# 感知机学习规则
					update = lr * (yi - pred)
					self.w += update * xi
					self.b += update


class LogisticRegression:
	"""二分类 Logistic 回归（带 L2 正则），使用批量梯度下降。"""

	def __init__(self, n_in):
		rng = np.random.RandomState(0)
		self.w = rng.randn(n_in) * 0.01
		self.b = 0.0

	def predict_proba(self, X):
		return sigmoid(X.dot(self.w) + self.b)

	def predict(self, X, thresh=0.5):
		return (self.predict_proba(X) >= thresh).astype(np.int64)

	def fit(self, X, y, epochs=200, lr=0.1, reg=1e-4, loss='ce'):
		N = X.shape[0]
		for epoch in range(1, epochs + 1):
			z = X.dot(self.w) + self.b
			p = sigmoid(z)
			if loss == 'mse':
				# MSE 对概率 p
				error = p - y
				grad_w = X.T.dot(error) * (1.0 / N) + reg * self.w
				grad_b = np.mean(error)
				# 注意：对 logit 的梯度需要链式法则，这里简化为对 p 的直接更新近似，以示对比
			else:
				# 交叉熵损失的标准梯度
				grad_w = X.T.dot(p - y) / N + reg * self.w
				grad_b = np.sum(p - y) / N
			self.w -= lr * grad_w
			self.b -= lr * grad_b
			if epoch == 1 or epoch % (epochs // 5) == 0:
				if loss == 'mse':
					loss_val = np.mean((p - y) ** 2) / 2.0 + 0.5 * reg * np.sum(self.w * self.w)
				else:
					eps = 1e-12
					loss_val = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + 0.5 * reg * np.sum(self.w * self.w)
				acc = np.mean((p >= 0.5).astype(np.int64) == y)
				print(f"Logistic epoch {epoch}/{epochs} loss={loss_val:.4f} acc={acc*100:.2f}%")


class SoftmaxRegression:
	"""多分类 Softmax 回归（多项逻辑回归），使用交叉熵。"""

	def __init__(self, n_in, n_out):
		rng = np.random.RandomState(1)
		self.W = rng.randn(n_in, n_out) * 0.01
		self.b = np.zeros((1, n_out))

	def predict_proba(self, X):
		z = X.dot(self.W) + self.b
		return softmax(z)

	def predict(self, X):
		return np.argmax(self.predict_proba(X), axis=1)

	def fit(self, X, y, epochs=200, lr=0.1, reg=1e-4):
		N = X.shape[0]
		C = np.max(y) + 1
		Y = one_hot(y, C)
		for epoch in range(1, epochs + 1):
			probs = self.predict_proba(X)
			loss = -np.sum(Y * np.log(probs + 1e-12)) / N + 0.5 * reg * (np.sum(self.W * self.W))
			dZ = (probs - Y) / N
			dW = X.T.dot(dZ) + reg * self.W
			db = np.sum(dZ, axis=0, keepdims=True)
			self.W -= lr * dW
			self.b -= lr * db
			if epoch == 1 or epoch % (epochs // 5) == 0:
				acc = np.mean(np.argmax(probs, axis=1) == y)
				print(f"Softmax epoch {epoch}/{epochs} loss={loss:.4f} acc={acc*100:.2f}%")


def demo_linear_models(X_train, y_train, X_test, y_test):
	# 只演示二分类（把类别 0 与 1,2 合并为负类）
	yb_train = (y_train == 0).astype(np.int64)
	yb_test = (y_test == 0).astype(np.int64)

	print('\n=== Perceptron Demo ===')
	p = Perceptron(n_in=X_train.shape[1])
	p.fit(X_train, yb_train, epochs=10, lr=0.5)
	acc_p = np.mean(p.predict(X_test) == yb_test)
	print(f'Perceptron test acc: {acc_p*100:.2f}%')

	print('\n=== Logistic Regression (CE) Demo ===')
	lr_model = LogisticRegression(n_in=X_train.shape[1])
	lr_model.fit(X_train, yb_train, epochs=200, lr=0.2, reg=1e-4, loss='ce')
	acc_lr = np.mean(lr_model.predict(X_test) == yb_test)
	print(f'Logistic (CE) test acc: {acc_lr*100:.2f}%')

	print('\n=== Softmax Regression Demo ===')
	sm = SoftmaxRegression(n_in=X_train.shape[1], n_out=int(np.max(y_train) + 1))
	sm.fit(X_train, y_train, epochs=200, lr=0.2, reg=1e-4)
	acc_sm = np.mean(sm.predict(X_test) == y_test)
	print(f'Softmax test acc: {acc_sm*100:.2f}%')


def main():
	# 生成数据
	X, y = generate_blobs(n_per_class=200, std=0.6, seed=1)
	# 训练/测试分割（手动）
	N = X.shape[0]
	split = int(0.8 * N)
	X_train, y_train = X[:split], y[:split]
	X_test, y_test = X[split:], y[split:]

	# 根据命令行参数选择要运行的模型：nn/logistic/softmax/perceptron/all
	choice = 'all'
	if len(sys.argv) > 1:
		choice = sys.argv[1].lower()

	if choice in ('nn', 'all'):
		print('\n>>> 训练 SimpleNN (原实现)')
		n_in = X.shape[1]
		n_hidden = 32
		n_out = int(np.max(y) + 1)
		model = SimpleNN(n_in=n_in, n_hidden=n_hidden, n_out=n_out, seed=123)
		train(model, X_train, y_train, epochs=200, batch_size=64, lr=0.05, reg=1e-4)
		y_pred_test, _ = model.forward(X_test)
		test_acc = accuracy(y_pred_test, y_test)
		print(f"SimpleNN 测试集准确率: {test_acc*100:.2f}%")
		plot_decision_boundary(model, X, y)

	if choice in ('perceptron', 'logistic', 'softmax', 'all'):
		print('\n>>> 线性模型演示')
		demo_linear_models(X_train, y_train, X_test, y_test)


if __name__ == '__main__':
	main()

