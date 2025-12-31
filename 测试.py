import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Microsoft YaHei']

# ==================== 1. 从CSV文件加载MNIST数据 ====================

def load_mnist_from_csv(csv_file='minst-demo.csv', n_samples=None):
    """
    从CSV文件加载MNIST格式数据
    
    参数:
    - csv_file: CSV文件名
    - n_samples: 要加载的样本数量（None表示全部）
    
    返回:
    - X: 特征矩阵 (n_samples, n_features)
    - y: 标签向量 (n_samples,)
    """
    
    print(f"正在从 {csv_file} 加载MNIST数据...")
    
    if not os.path.exists(csv_file):
        print(f"错误: 文件 {csv_file} 不存在！")
        print("请确保CSV文件格式正确：")
        print("1. 第一列是标签 (0-9)")
        print("2. 后续列是像素值 (0-255)")
        print("3. 像素值范围通常为0-255或0-1")
        return None, None
    
    try:
        # 读取CSV文件
        df = pd.read_csv(csv_file)
        print(f"CSV文件形状: {df.shape}")
        
        # 检查列数
        if df.shape[1] == 785:
            # 标准MNIST格式：1个标签列 + 784个像素列 (28x28)
            print("检测到标准MNIST格式 (784像素)")
        elif df.shape[1] == 257:
            # 可能是16x16的小型MNIST
            print("检测到16x16 MNIST格式 (256像素)")
        elif df.shape[1] == 65:
            # 可能是8x8的小型MNIST
            print("检测到8x8 MNIST格式 (64像素)")
        else:
            print(f"警告: 列数 {df.shape[1]} 不是标准MNIST格式")
        
        # 提取标签和特征
        y = df.iloc[:, 0].values  # 第一列是标签
        X = df.iloc[:, 1:].values  # 后续列是特征
        
        # 限制样本数量
        if n_samples is not None and n_samples < len(X):
            X = X[:n_samples]
            y = y[:n_samples]
        
        print(f"加载成功: {X.shape[0]} 个样本, {X.shape[1]} 个特征")
        print(f"标签范围: {y.min()} 到 {y.max()}, 共 {len(np.unique(y))} 个类别")
        print(f"特征范围: {X.min():.1f} 到 {X.max():.1f}")
        
        # 标准化特征值到0-1范围
        if X.max() > 1.0:
            print("将像素值标准化到0-1范围")
            X = X / 255.0
        
        # 显示类别分布
        unique, counts = np.unique(y, return_counts=True)
        print("\n类别分布:")
        for cls, count in zip(unique, counts):
            print(f"  类别 {cls}: {count} 个样本 ({count/len(y)*100:.1f}%)")
        
        return X, y
    
    except Exception as e:
        print(f"加载CSV文件时出错: {e}")
        return None, None

def visualize_mnist_samples(X, y, n_samples=10, title="MNIST样本"):
    """
    可视化MNIST样本
    
    参数:
    - X: 特征矩阵
    - y: 标签向量
    - n_samples: 要显示的样本数量
    - title: 图表标题
    """
    
    # 确定图像尺寸
    n_features = X.shape[1]
    if n_features == 784:  # 28x28
        img_size = 28
    elif n_features == 256:  # 16x16
        img_size = 16
    elif n_features == 64:  # 8x8
        img_size = 8
    else:
        # 尝试推测尺寸
        img_size = int(np.sqrt(n_features))
        if img_size * img_size != n_features:
            print(f"无法确定图像尺寸: {n_features} 个特征")
            return
    
    # 随机选择样本
    indices = np.random.choice(len(X), min(n_samples, len(X)), replace=False)
    
    # 创建子图
    n_cols = 5
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        img = X[idx].reshape(img_size, img_size)
        label = int(y[idx])
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"Label: {label}")
        axes[i].axis('off')
    
    # 隐藏多余的子图
    for i in range(len(indices), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f"{title} (尺寸: {img_size}x{img_size})")
    plt.tight_layout()
    plt.show()

# ==================== 2. 数据预处理函数 ====================

def preprocess_mnist_data(X, y, test_size=0.2, random_seed=42):
    """
    预处理MNIST数据
    
    参数:
    - X: 特征矩阵
    - y: 标签向量
    - test_size: 测试集比例
    - random_seed: 随机种子
    
    返回:
    - X_train, X_test, y_train, y_test
    """
    
    np.random.seed(random_seed)
    
    n_samples = len(X)
    n_test = int(n_samples * test_size)
    
    # 打乱数据
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    # 分割训练集和测试集
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    print(f"\n数据分割:")
    print(f"训练集: {X_train.shape[0]} 个样本")
    print(f"测试集: {X_test.shape[0]} 个样本")
    
    return X_train, X_test, y_train, y_test

def create_one_hot_labels(y, n_classes=None):
    """
    创建one-hot编码标签
    
    参数:
    - y: 原始标签
    - n_classes: 类别数量
    
    返回:
    - y_one_hot: one-hot编码标签
    """
    
    if n_classes is None:
        n_classes = len(np.unique(y))
    
    y_one_hot = np.zeros((len(y), n_classes))
    y_one_hot[np.arange(len(y)), y.astype(int)] = 1
    
    return y_one_hot

# ==================== 3. 神经网络模型 ====================

class MNISTNeuralNetwork:
    """专为MNIST设计的神经网络"""
    
    def __init__(self, input_size, hidden_sizes, output_size=10, 
                 learning_rate=0.01, activation='relu', dropout_rate=0.0):
        """
        初始化神经网络
        
        参数:
        - input_size: 输入层大小
        - hidden_sizes: 隐藏层大小列表
        - output_size: 输出层大小
        - learning_rate: 学习率
        - activation: 激活函数 ('relu', 'sigmoid', 'tanh')
        - dropout_rate: dropout比率
        """
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.lr = learning_rate
        self.dropout_rate = dropout_rate
        
        # 设置激活函数
        if activation == 'relu':
            self.activation = self.relu
            self.activation_derivative = self.relu_derivative
        elif activation == 'sigmoid':
            self.activation = self.sigmoid
            self.activation_derivative = self.sigmoid_derivative
        else:
            self.activation = self.tanh
            self.activation_derivative = self.tanh_derivative
        
        # 初始化参数
        self.parameters = {}
        self.initialize_parameters()
        
        # 训练历史
        self.loss_history = []
        self.accuracy_history = []
        self.val_loss_history = []
        self.val_accuracy_history = []
    
    # ========== 激活函数 ==========
    
    @staticmethod
    def sigmoid(x):
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    @staticmethod
    def sigmoid_derivative(x):
        sig = MNISTNeuralNetwork.sigmoid(x)
        return sig * (1 - sig)
    
    @staticmethod
    def relu(x):
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        return (x > 0).astype(float)
    
    @staticmethod
    def tanh(x):
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x):
        return 1 - np.tanh(x) ** 2
    
    @staticmethod
    def softmax(x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    # ========== 网络初始化 ==========
    
    def initialize_parameters(self):
        """初始化网络参数"""
        np.random.seed(42)
        
        layer_sizes = [self.input_size] + self.hidden_sizes + [self.output_size]
        
        for l in range(1, len(layer_sizes)):
            # He初始化（适用于ReLU）
            scale = np.sqrt(2.0 / layer_sizes[l-1])
            self.parameters[f'W{l}'] = np.random.randn(layer_sizes[l-1], layer_sizes[l]) * scale
            self.parameters[f'b{l}'] = np.zeros((1, layer_sizes[l]))
    
    # ========== 前向传播 ==========
    
    def forward(self, X, training=True):
        """前向传播"""
        cache = {'A0': X}
        L = len(self.hidden_sizes) + 1  # 总层数
        
        # 隐藏层
        for l in range(1, L):
            Z = np.dot(cache[f'A{l-1}'], self.parameters[f'W{l}']) + self.parameters[f'b{l}']
            cache[f'Z{l}'] = Z
            A = self.activation(Z)
            
            # Dropout（仅在训练时）
            if training and self.dropout_rate > 0:
                dropout_mask = (np.random.rand(*A.shape) > self.dropout_rate) / (1 - self.dropout_rate)
                A *= dropout_mask
                cache[f'D{l}'] = dropout_mask
            
            cache[f'A{l}'] = A
        
        # 输出层（softmax）
        Z_out = np.dot(cache[f'A{L-1}'], self.parameters[f'W{L}']) + self.parameters[f'b{L}']
        cache[f'Z{L}'] = Z_out
        A_out = self.softmax(Z_out)
        cache[f'A{L}'] = A_out
        
        return A_out, cache
    
    # ========== 反向传播 ==========
    
    def backward(self, X, y, cache):
        """反向传播"""
        L = len(self.hidden_sizes) + 1
        m = X.shape[0]
        gradients = {}
        
        # 将标签转换为one-hot编码
        y_one_hot = np.zeros((m, self.output_size))
        y_one_hot[np.arange(m), y.astype(int)] = 1
        
        # 输出层梯度
        A_out = cache[f'A{L}']
        dZ = A_out - y_one_hot
        
        gradients[f'dW{L}'] = np.dot(cache[f'A{L-1}'].T, dZ) / m
        gradients[f'db{L}'] = np.sum(dZ, axis=0, keepdims=True) / m
        
        # 隐藏层梯度（反向传播）
        for l in reversed(range(1, L)):
            dA = np.dot(dZ, self.parameters[f'W{l+1}'].T)
            
            # 应用dropout mask
            if f'D{l}' in cache:
                dA *= cache[f'D{l}']
            
            dZ = dA * self.activation_derivative(cache[f'A{l}'])
            gradients[f'dW{l}'] = np.dot(cache[f'A{l-1}'].T, dZ) / m
            gradients[f'db{l}'] = np.sum(dZ, axis=0, keepdims=True) / m
        
        return gradients
    
    # ========== 参数更新 ==========
    
    def update_parameters(self, gradients):
        """更新参数"""
        L = len(self.hidden_sizes) + 1
        for l in range(1, L+1):
            self.parameters[f'W{l}'] -= self.lr * gradients[f'dW{l}']
            self.parameters[f'b{l}'] -= self.lr * gradients[f'db{l}']
    
    # ========== 损失函数 ==========
    
    def compute_loss(self, y_true, y_pred):
        """计算交叉熵损失"""
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        y_one_hot = np.zeros((len(y_true), self.output_size))
        y_one_hot[np.arange(len(y_true)), y_true.astype(int)] = 1
        
        loss = -np.mean(np.sum(y_one_hot * np.log(y_pred), axis=1))
        
        # L2正则化
        L2_reg = 0
        L = len(self.hidden_sizes) + 1
        for l in range(1, L+1):
            L2_reg += np.sum(self.parameters[f'W{l}'] ** 2)
        
        loss += 0.001 * L2_reg  # 正则化系数
        
        return loss
    
    # ========== 训练函数 ==========
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, 
            epochs=50, batch_size=32, verbose=True):
        """
        训练神经网络
        
        参数:
        - X_train, y_train: 训练数据
        - X_val, y_val: 验证数据
        - epochs: 训练轮数
        - batch_size: 批次大小
        - verbose: 是否显示训练信息
        """
        
        n_samples = X_train.shape[0]
        n_batches = int(np.ceil(n_samples / batch_size))
        
        for epoch in range(epochs):
            # 打乱训练数据
            indices = np.arange(n_samples)
            np.random.shuffle(indices)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            epoch_loss = 0
            
            # 分批训练
            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, n_samples)
                
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                # 前向传播
                y_pred, cache = self.forward(X_batch, training=True)
                
                # 计算损失
                batch_loss = self.compute_loss(y_batch, y_pred)
                epoch_loss += batch_loss * (end - start)
                
                # 反向传播
                gradients = self.backward(X_batch, y_batch, cache)
                
                # 更新参数
                self.update_parameters(gradients)
            
            # 计算平均损失
            epoch_loss /= n_samples
            self.loss_history.append(epoch_loss)
            
            # 计算训练准确率
            train_acc = self.evaluate(X_train, y_train)
            self.accuracy_history.append(train_acc)
            
            # 验证集评估
            if X_val is not None and y_val is not None:
                val_loss = self.compute_validation_loss(X_val, y_val)
                val_acc = self.evaluate(X_val, y_val)
                
                self.val_loss_history.append(val_loss)
                self.val_accuracy_history.append(val_acc)
            
            # 显示训练信息
            if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
                msg = f"Epoch {epoch:3d}/{epochs}: "
                msg += f"Loss = {epoch_loss:.4f}, "
                msg += f"Train Acc = {train_acc:.4f}"
                
                if X_val is not None and y_val is not None:
                    msg += f", Val Acc = {val_acc:.4f}"
                
                print(msg)
    
    # ========== 评估函数 ==========
    
    def compute_validation_loss(self, X_val, y_val):
        """计算验证集损失"""
        y_pred, _ = self.forward(X_val, training=False)
        return self.compute_loss(y_val, y_pred)
    
    def evaluate(self, X, y):
        """评估模型准确率"""
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
    
    def predict(self, X):
        """预测"""
        y_pred, _ = self.forward(X, training=False)
        return np.argmax(y_pred, axis=1)
    
    def predict_proba(self, X):
        """预测概率"""
        y_pred, _ = self.forward(X, training=False)
        return y_pred
    
    # ========== 模型保存和加载 ==========
    
    def save_model(self, filename='mnist_model.npz'):
        """保存模型参数"""
        model_data = {
            'input_size': self.input_size,
            'hidden_sizes': self.hidden_sizes,
            'output_size': self.output_size,
            'lr': self.lr,
            'dropout_rate': self.dropout_rate,
            'parameters': self.parameters,
            'loss_history': self.loss_history,
            'accuracy_history': self.accuracy_history
        }
        
        np.savez(filename, **model_data)
        print(f"模型已保存到: {filename}")
    
    @classmethod
    def load_model(cls, filename='mnist_model.npz'):
        """加载模型"""
        if not os.path.exists(filename):
            print(f"模型文件不存在: {filename}")
            return None
        
        data = np.load(filename, allow_pickle=True)
        
        model = cls(
            input_size=data['input_size'].item(),
            hidden_sizes=data['hidden_sizes'].tolist(),
            output_size=data['output_size'].item(),
            learning_rate=data['lr'].item(),
            dropout_rate=data['dropout_rate'].item()
        )
        
        model.parameters = data['parameters'].item()
        model.loss_history = data['loss_history'].tolist()
        model.accuracy_history = data['accuracy_history'].tolist()
        
        print(f"模型已从 {filename} 加载")
        return model

# ==================== 4. 训练和评估函数 ====================

def train_mnist_model(csv_file='minst-demo.csv', n_samples=None):
    """
    从CSV文件加载MNIST数据并训练模型
    
    参数:
    - csv_file: CSV文件名
    - n_samples: 加载的样本数量
    """
    
    print("="*60)
    print("MNIST手写数字识别 - 从CSV文件训练")
    print("="*60)
    
    # 1. 加载数据
    X, y = load_mnist_from_csv(csv_file, n_samples)
    
    if X is None or y is None:
        print("数据加载失败，程序退出")
        return None
    
    # 2. 可视化样本
    visualize_mnist_samples(X, y, n_samples=15, title="MNIST训练样本")
    
    # 3. 数据预处理
    X_train, X_test, y_train, y_test = preprocess_mnist_data(X, y, test_size=0.2)
    
    # 4. 确定网络结构
    input_size = X.shape[1]
    n_classes = len(np.unique(y))
    
    print(f"\n网络配置:")
    print(f"输入层: {input_size} 个神经元")
    print(f"输出层: {n_classes} 个神经元 (0-9)")
    
    # 根据数据量选择网络结构
    if len(X) < 1000:
        hidden_sizes = [64, 32]  # 小数据集用简单网络
    else:
        hidden_sizes = [256, 128, 64]  # 大数据集用深层网络
    
    print(f"隐藏层: {hidden_sizes}")
    
    # 5. 创建神经网络
    model = MNISTNeuralNetwork(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=n_classes,
        learning_rate=0.01,
        activation='relu',
        dropout_rate=0.2
    )
    
    # 6. 训练模型
    print(f"\n开始训练...")
    model.fit(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        epochs=30,
        batch_size=32,
        verbose=True
    )
    
    # 7. 最终评估
    print(f"\n最终评估:")
    train_acc = model.evaluate(X_train, y_train)
    test_acc = model.evaluate(X_test, y_test)
    
    print(f"训练集准确率: {train_acc:.4f}")
    print(f"测试集准确率: {test_acc:.4f}")
    
    # 8. 可视化训练历史
    plot_training_history(model)
    
    # 9. 保存模型
    model.save_model('mnist_trained_model.npz')
    
    return model

def plot_training_history(model):
    """绘制训练历史"""
    if len(model.loss_history) == 0:
        print("没有训练历史数据")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # 损失曲线
    axes[0].plot(model.loss_history, label='训练损失')
    if model.val_loss_history:
        axes[0].plot(model.val_loss_history, label='验证损失')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('损失')
    axes[0].set_title('训练损失曲线')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[1].plot(model.accuracy_history, label='训练准确率')
    if model.val_accuracy_history:
        axes[1].plot(model.val_accuracy_history, label='验证准确率')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('准确率')
    axes[1].set_title('准确率曲线')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def evaluate_model_on_test_set(model, csv_file='minst-demo.csv'):
    """在测试集上评估模型"""
    print("\n" + "="*60)
    print("模型测试集评估")
    print("="*60)
    
    # 加载完整数据
    X, y = load_mnist_from_csv(csv_file)
    
    if X is None or y is None:
        return
    
    # 分割测试集（使用后20%作为测试集）
    test_size = 0.2
    n_samples = len(X)
    n_test = int(n_samples * test_size)
    
    X_test = X[-n_test:]
    y_test = y[-n_test:]
    
    # 评估模型
    test_acc = model.evaluate(X_test, y_test)
    
    print(f"测试集准确率: {test_acc:.4f}")
    print(f"测试样本数: {len(X_test)}")
    
    # 显示混淆矩阵（简化的）
    y_pred = model.predict(X_test)
    
    print("\n各类别准确率:")
    n_classes = len(np.unique(y_test))
    
    for cls in range(n_classes):
        cls_indices = y_test == cls
        if np.sum(cls_indices) > 0:
            cls_acc = np.mean(y_pred[cls_indices] == cls)
            print(f"  数字 {cls}: {cls_acc:.4f} ({np.sum(cls_indices)} 个样本)")

def demo_single_prediction(model):
    """演示单个样本预测"""
    print("\n" + "="*60)
    print("单个样本预测演示")
    print("="*60)
    
    # 创建一个简单的测试图像（数字7）
    img_size = int(np.sqrt(model.input_size))
    
    if img_size == 28:
        # 创建一个简单的数字7图像
        test_image = np.zeros((1, 784))
        # 添加一些像素来模拟数字7
        test_image[0, 100:150] = 0.8  # 水平线
        test_image[0, 150:784:28] = 0.8  # 垂直线
    else:
        # 对于其他尺寸，使用随机但可识别的模式
        test_image = np.random.randn(1, model.input_size) * 0.1 + 0.5
    
    # 预测
    probabilities = model.predict_proba(test_image)[0]
    prediction = np.argmax(probabilities)
    
    print(f"预测结果: 数字 {prediction}")
    print("各类别概率:")
    for i, prob in enumerate(probabilities):
        print(f"  数字 {i}: {prob:.4f}")
    
    # 可视化（如果是28x28图像）
    if img_size == 28:
        plt.figure(figsize=(6, 6))
        plt.imshow(test_image.reshape(img_size, img_size), cmap='gray')
        plt.title(f"预测: 数字 {prediction}")
        plt.axis('off')
        plt.show()

# ==================== 5. 主函数 ====================

def main():
    """主函数"""
    print("MNIST手写数字识别系统")
    print("="*60)
    print("从本地CSV文件加载MNIST数据并训练神经网络")
    print("="*60)
    
    csv_file = 'minst-demo.csv'
    
    if not os.path.exists(csv_file):
        print(f"找不到CSV文件: {csv_file}")
        print("\n请确保文件格式如下:")
        print("1. CSV文件名为 'minst-demo.csv'")
        print("2. 第一列是标签 (0-9)")
        print("3. 后续列是像素值 (0-255)")
        print("4. 每行代表一个手写数字样本")
        print("\n示例格式:")
        print("label,pixel1,pixel2,...,pixel784")
        print("7,0,0,0,...,255,0,...,0")
        return
    
    while True:
        print("\n选择操作:")
        print("1. 加载并查看数据")
        print("2. 训练新的神经网络")
        print("3. 加载已有模型")
        print("4. 评估模型性能")
        print("5. 演示单个预测")
        print("6. 退出")
        
        choice = input("请输入选择 (1-6): ").strip()
        
        if choice == '1':
            # 加载并查看数据
            X, y = load_mnist_from_csv(csv_file, n_samples=1000)
            if X is not None:
                visualize_mnist_samples(X, y, n_samples=20, title="MNIST数据集样本")
        
        elif choice == '2':
            # 训练新模型
            n_samples = input("加载多少样本？(直接回车加载全部): ").strip()
            if n_samples == '':
                n_samples = None
            else:
                n_samples = int(n_samples)
            
            model = train_mnist_model(csv_file, n_samples)
        
        elif choice == '3':
            # 加载已有模型
            model_file = 'mnist_trained_model.npz'
            if os.path.exists(model_file):
                model = MNISTNeuralNetwork.load_model(model_file)
                print("模型加载成功")
            else:
                print(f"找不到模型文件: {model_file}")
                print("请先训练一个模型")
        
        elif choice == '4':
            # 评估模型
            model_file = 'mnist_trained_model.npz'
            if os.path.exists(model_file):
                model = MNISTNeuralNetwork.load_model(model_file)
                evaluate_model_on_test_set(model, csv_file)
            else:
                print(f"找不到模型文件: {model_file}")
        
        elif choice == '5':
            # 演示单个预测
            model_file = 'mnist_trained_model.npz'
            if os.path.exists(model_file):
                model = MNISTNeuralNetwork.load_model(model_file)
                demo_single_prediction(model)
            else:
                print(f"找不到模型文件: {model_file}")
        
        elif choice == '6':
            print("退出程序")
            break
        
        else:
            print("无效选择，请重试")

if __name__ == "__main__":
    main()