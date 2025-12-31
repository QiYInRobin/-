import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from matplotlib import rcParams
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['Microsoft YaHei']
# ==================== 1. 数据加载和预处理（手搓版） ====================

def load_data(file_path):
    """手搓数据加载"""
    print(f"加载数据: {file_path}")
    data = pd.read_csv(file_path).values
    
    # 分离特征和标签
    y = data[:, 0].astype(int)
    X = data[:, 1:].astype(float)
    
    print(f"数据形状: X={X.shape}, y={y.shape}")
    print(f"标签范围: {np.min(y)} 到 {np.max(y)}")
    
    return X, y

def split_data(X, y, train_ratio=0.8, seed=42):
    """手搓数据分割"""
    np.random.seed(seed)
    n_samples = X.shape[0]
    indices = np.random.permutation(n_samples)
    
    train_size = int(n_samples * train_ratio)
    train_idx = indices[:train_size]
    test_idx = indices[train_size:]
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
    return X_train, X_test, y_train, y_test

def normalize_data(X_train, X_test):
    """手搓数据标准化"""
    # 计算训练集的均值和标准差
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    
    # 避免除零
    std = np.where(std == 0, 1, std)
    
    # 标准化
    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std
    
    return X_train_norm, X_test_norm

def one_hot_encode(y, num_classes=10):
    """手搓one-hot编码"""
    n_samples = y.shape[0]
    y_one_hot = np.zeros((n_samples, num_classes))
    
    for i in range(n_samples):
        y_one_hot[i, y[i]] = 1
    
    return y_one_hot

# ==================== 2. 激活函数（完全手搓） ====================

class Activations:
    """手搓激活函数"""
    
    @staticmethod
    def sigmoid(x):
        """手搓sigmoid函数"""
        # 防止溢出
        x = np.clip(x, -50, 50)
        
        # 实现sigmoid公式
        pos_mask = (x >= 0)
        neg_mask = (x < 0)
        
        # 分别计算正负部分，避免数值问题
        z = np.zeros_like(x)
        z[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
        z[neg_mask] = np.exp(x[neg_mask]) / (1.0 + np.exp(x[neg_mask]))
        
        return z
    
    @staticmethod
    def sigmoid_derivative(x):
        """手搓sigmoid导数"""
        s = Activations.sigmoid(x)
        return s * (1 - s)
    
    @staticmethod
    def relu(x):
        """手搓ReLU函数"""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        """手搓ReLU导数"""
        return (x > 0).astype(float)
    
    @staticmethod
    def softmax(x):
        """手搓softmax函数"""
        # 数值稳定性处理
        x_max = np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x - x_max)
        sum_exp = np.sum(exp_x, axis=1, keepdims=True)
        
        return exp_x / sum_exp
    
    @staticmethod
    def tanh(x):
        """手搓tanh函数"""
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x):
        """手搓tanh导数"""
        t = Activations.tanh(x)
        return 1 - t ** 2

# ==================== 3. 损失函数（完全手搓） ====================

class Losses:
    """手搓损失函数"""
    
    @staticmethod
    def cross_entropy(y_true, y_pred, epsilon=1e-12):
        """手搓交叉熵损失"""
        # 防止log(0)
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # 计算交叉熵
        n_samples = y_true.shape[0]
        loss = -np.sum(y_true * np.log(y_pred)) / n_samples
        
        return loss
    
    @staticmethod
    def cross_entropy_derivative(y_true, y_pred, epsilon=1e-12):
        """手搓交叉熵导数"""
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return (y_pred - y_true) / y_true.shape[0]

# ==================== 4. 参数初始化（完全手搓） ====================

def initialize_parameters(layer_dims, initialization="he"):
    """手搓参数初始化"""
    parameters = {}
    L = len(layer_dims)
    
    for l in range(1, L):
        if initialization == "he":
            # He初始化，适合ReLU
            scale = np.sqrt(2.0 / layer_dims[l-1])
        elif initialization == "xavier":
            # Xavier初始化，适合sigmoid/tanh
            scale = np.sqrt(1.0 / layer_dims[l-1])
        else:
            scale = 0.01
        
        parameters[f'W{l}'] = np.random.randn(layer_dims[l-1], layer_dims[l]) * scale
        parameters[f'b{l}'] = np.zeros((1, layer_dims[l]))
        
        print(f"层 {l}: W{l}.shape={parameters[f'W{l}'].shape}, b{l}.shape={parameters[f'b{l}'].shape}")
    
    return parameters

# ==================== 5. 前向传播（完全手搓） ====================

def linear_forward(A_prev, W, b):
    """手搓线性前向传播"""
    Z = np.dot(A_prev, W) + b
    return Z, (A_prev, W, b)

def linear_activation_forward(A_prev, W, b, activation):
    """手搓线性激活前向传播"""
    Z, linear_cache = linear_forward(A_prev, W, b)
    
    if activation == "sigmoid":
        A = Activations.sigmoid(Z)
    elif activation == "relu":
        A = Activations.relu(Z)
    elif activation == "tanh":
        A = Activations.tanh(Z)
    elif activation == "softmax":
        A = Activations.softmax(Z)
    else:
        raise ValueError(f"未知激活函数: {activation}")
    
    cache = (linear_cache, Z)
    return A, cache

def forward_propagation(X, parameters, activations):
    """手搓完整前向传播"""
    caches = []
    A = X
    L = len(parameters) // 2
    
    # 隐藏层前向传播
    for l in range(1, L):
        A_prev = A
        A, cache = linear_activation_forward(
            A_prev, 
            parameters[f'W{l}'], 
            parameters[f'b{l}'], 
            activations[l-1]
        )
        caches.append(cache)
    
    # 输出层前向传播
    A_last, cache = linear_activation_forward(
        A, 
        parameters[f'W{L}'], 
        parameters[f'b{L}'], 
        "softmax"
    )
    caches.append(cache)
    
    return A_last, caches

# ==================== 6. 反向传播（完全手搓） ====================

def linear_backward(dZ, cache):
    """手搓线性反向传播"""
    A_prev, W, b = cache
    m = A_prev.shape[0]
    
    dW = np.dot(A_prev.T, dZ) / m
    db = np.sum(dZ, axis=0, keepdims=True) / m
    dA_prev = np.dot(dZ, W.T)
    
    return dA_prev, dW, db

def linear_activation_backward(dA, cache, activation):
    """手搓线性激活反向传播"""
    linear_cache, Z = cache
    
    # 计算激活函数的导数
    if activation == "relu":
        dZ = dA * Activations.relu_derivative(Z)
    elif activation == "sigmoid":
        dZ = dA * Activations.sigmoid_derivative(Z)
    elif activation == "tanh":
        dZ = dA * Activations.tanh_derivative(Z)
    elif activation == "softmax":
        # softmax的导数已经在损失函数中计算过了
        dZ = dA
    else:
        raise ValueError(f"未知激活函数: {activation}")
    
    dA_prev, dW, db = linear_backward(dZ, linear_cache)
    
    return dA_prev, dW, db

def backward_propagation(AL, Y, caches, activations):
    """手搓完整反向传播"""
    grads = {}
    L = len(caches)
    m = AL.shape[0]
    Y = Y.reshape(AL.shape)
    
    # 初始化反向传播
    dAL = AL - Y  # 对于softmax和交叉熵，梯度是这个简单形式
    
    # 输出层反向传播
    current_cache = caches[L-1]
    grads[f'dA{L-1}'], grads[f'dW{L}'], grads[f'db{L}'] = linear_activation_backward(
        dAL, current_cache, "softmax"
    )
    
    # 隐藏层反向传播
    for l in reversed(range(L-1)):
        current_cache = caches[l]
        dA_prev_temp, dW_temp, db_temp = linear_activation_backward(
            grads[f'dA{l+1}'], current_cache, activations[l]
        )
        grads[f'dA{l}'] = dA_prev_temp
        grads[f'dW{l+1}'] = dW_temp
        grads[f'db{l+1}'] = db_temp
    
    return grads

def update_parameters(parameters, grads, learning_rate):
    """手搓参数更新"""
    L = len(parameters) // 2
    
    for l in range(1, L+1):
        parameters[f'W{l}'] -= learning_rate * grads[f'dW{l}']
        parameters[f'b{l}'] -= learning_rate * grads[f'db{l}']
    
    return parameters

# ==================== 7. 神经网络模型（完全手搓） ====================

class HandcraftedNeuralNetwork:
    """完全手搓的神经网络"""
    
    def __init__(self, layer_dims, activations=None, learning_rate=0.01, 
                 random_seed=42, initialization="he"):
        """
        参数:
        layer_dims: 网络结构，如[784, 128, 64, 10]
        activations: 每层的激活函数，如["relu", "relu", "softmax"]
        """
        np.random.seed(random_seed)
        
        self.layer_dims = layer_dims
        self.learning_rate = learning_rate
        
        # 默认使用ReLU作为隐藏层激活函数
        if activations is None:
            self.activations = ["relu"] * (len(layer_dims) - 2) + ["softmax"]
        else:
            self.activations = activations
        
        # 初始化参数
        self.parameters = initialize_parameters(layer_dims, initialization)
        
        # 记录训练历史
        self.loss_history = []
        self.accuracy_history = []
    
    def predict(self, X):
        """手搓预测"""
        AL, _ = forward_propagation(X, self.parameters, self.activations)
        predictions = np.argmax(AL, axis=1)
        return predictions
    
    def compute_accuracy(self, X, y):
        """手搓准确率计算"""
        predictions = self.predict(X)
        accuracy = np.mean(predictions == y)
        return accuracy
    
    def train(self, X, y, epochs=100, batch_size=32, verbose=True, X_val=None, y_val=None):
        """手搓训练过程"""
        n_samples = X.shape[0]
        n_batches = int(np.ceil(n_samples / batch_size))
        
        # 转换为one-hot编码
        y_one_hot = one_hot_encode(y, self.layer_dims[-1])
        
        print(f"开始训练神经网络...")
        print(f"网络结构: {self.layer_dims}")
        print(f"训练样本: {n_samples}, 批量大小: {batch_size}, 轮次: {epochs}")
        
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_loss = 0
            
            # 打乱数据
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y_one_hot[indices]
            
            for batch in range(n_batches):
                # 获取当前批次
                start = batch * batch_size
                end = min(start + batch_size, n_samples)
                
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                # 前向传播
                AL, caches = forward_propagation(X_batch, self.parameters, self.activations)
                
                # 计算损失
                batch_loss = Losses.cross_entropy(y_batch, AL)
                epoch_loss += batch_loss
                
                # 反向传播
                grads = backward_propagation(AL, y_batch, caches, self.activations)
                
                # 更新参数
                self.parameters = update_parameters(self.parameters, grads, self.learning_rate)
            
            # 记录平均损失
            avg_loss = epoch_loss / n_batches
            self.loss_history.append(avg_loss)
            
            # 计算准确率
            train_accuracy = self.compute_accuracy(X, y)
            self.accuracy_history.append(train_accuracy)
            
            # 验证集评估
            val_accuracy = None
            if X_val is not None and y_val is not None:
                val_accuracy = self.compute_accuracy(X_val, y_val)
            
            # 打印进度
            if verbose and (epoch % 5 == 0 or epoch == epochs-1):
                if val_accuracy is not None:
                    print(f"轮次 {epoch+1:3d}/{epochs} | "
                          f"损失: {avg_loss:.4f} | "
                          f"训练准确率: {train_accuracy:.4f} | "
                          f"验证准确率: {val_accuracy:.4f}")
                else:
                    print(f"轮次 {epoch+1:3d}/{epochs} | "
                          f"损失: {avg_loss:.4f} | "
                          f"训练准确率: {train_accuracy:.4f}")
        
        training_time = time.time() - start_time
        print(f"训练完成！总时间: {training_time:.2f}秒")
    
    def evaluate(self, X_test, y_test):
        """手搓模型评估"""
        predictions = self.predict(X_test)
        accuracy = np.mean(predictions == y_test)
        
        # 计算混淆矩阵（手搓实现）
        num_classes = self.layer_dims[-1]
        confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
        
        for i in range(len(y_test)):
            true_label = y_test[i]
            pred_label = predictions[i]
            confusion_matrix[true_label, pred_label] += 1
        
        return accuracy, confusion_matrix
    
    def get_weights(self):
        """获取权重"""
        return self.parameters

# ==================== 8. 可视化工具（手搓版） ====================

def plot_training_history_manual(loss_history, accuracy_history):
    """手搓训练历史可视化"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # 损失曲线
    ax1.plot(loss_history, label='训练损失', color='blue')
    ax1.set_xlabel('训练轮次')
    ax1.set_ylabel('损失')
    ax1.set_title('训练损失曲线')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 准确率曲线
    ax2.plot(accuracy_history, label='训练准确率', color='green')
    ax2.set_xlabel('训练轮次')
    ax2.set_ylabel('准确率')
    ax2.set_title('训练准确率曲线')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix_manual(confusion_matrix, class_names=None):
    """手搓混淆矩阵可视化"""
    if class_names is None:
        class_names = [str(i) for i in range(10)]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 创建热力图
    im = ax.imshow(confusion_matrix, cmap='Blues')
    
    # 添加颜色条
    plt.colorbar(im, ax=ax)
    
    # 设置坐标轴
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    
    # 旋转x轴标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # 添加数值标签
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = ax.text(j, i, confusion_matrix[i, j],
                          ha="center", va="center", color="black")
    
    ax.set_title("混淆矩阵")
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    
    plt.tight_layout()
    plt.show()

def visualize_predictions(model, X, y, num_samples=10):
    """手搓预测结果可视化"""
    # 随机选择样本
    indices = np.random.choice(len(X), num_samples, replace=False)
    samples = X[indices]
    true_labels = y[indices]
    
    # 预测
    predictions = model.predict(samples)
    
    # 创建图形
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()
    
    for i, idx in enumerate(indices):
        # 显示图像（假设是28x28的MNIST图像）
        img = samples[i].reshape(28, 28)
        axes[i].imshow(img, cmap='gray')
        
        # 设置标题
        true_label = true_labels[i]
        pred_label = predictions[i]
        
        color = 'green' if true_label == pred_label else 'red'
        axes[i].set_title(f"真实: {true_label}, 预测: {pred_label}", 
                         color=color, fontsize=12)
        axes[i].axis('off')
    
    plt.suptitle('MNIST手写数字识别结果', fontsize=14)
    plt.tight_layout()
    plt.show()

# ==================== 9. 不同网络结构对比（手搓） ====================

def compare_network_architectures(X_train, y_train, X_val, y_val, X_test, y_test):
    """手搓不同网络结构对比"""
    print("=" * 60)
    print("不同神经网络结构对比实验")
    print("=" * 60)
    
    # 定义不同的网络结构
    architectures = [
        {
            "name": "简单网络",
            "layers": [784, 64, 10],
            "activations": ["relu", "softmax"],
            "epochs": 20
        },
        {
            "name": "中等网络",
            "layers": [784, 128, 64, 10],
            "activations": ["relu", "relu", "softmax"],
            "epochs": 20
        },
        {
            "name": "深层网络",
            "layers": [784, 256, 128, 64, 10],
            "activations": ["relu", "relu", "relu", "softmax"],
            "epochs": 20
        },
        {
            "name": "宽网络",
            "layers": [784, 512, 10],
            "activations": ["relu", "softmax"],
            "epochs": 20
        }
    ]
    
    results = []
    
    for arch in architectures:
        print(f"\n训练 {arch['name']} ({arch['layers']})...")
        
        # 创建并训练模型
        model = HandcraftedNeuralNetwork(
            layer_dims=arch["layers"],
            activations=arch["activations"],
            learning_rate=0.01
        )
        
        model.train(
            X_train, y_train,
            epochs=arch["epochs"],
            batch_size=64,
            verbose=False,
            X_val=X_val,
            y_val=y_val
        )
        
        # 评估模型
        train_acc = model.compute_accuracy(X_train, y_train)
        val_acc = model.compute_accuracy(X_val, y_val)
        test_acc = model.compute_accuracy(X_test, y_test)
        
        # 计算参数数量
        params = 0
        L = len(model.parameters) // 2
        for l in range(1, L + 1):
            params += model.parameters[f'W{l}'].size
            params += model.parameters[f'b{l}'].size
        
        results.append({
            "name": arch["name"],
            "layers": arch["layers"],
            "train_acc": train_acc,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "params": params
        })
        
        print(f"训练准确率: {train_acc:.4f}, 验证准确率: {val_acc:.4f}, 测试准确率: {test_acc:.4f}")
        print(f"参数数量: {params:,}")
    
    # 显示结果
    print("\n" + "=" * 60)
    print("对比结果汇总:")
    print("=" * 60)
    
    for result in results:
        print(f"{result['name']:15s} | 训练: {result['train_acc']:.4f} | "
              f"验证: {result['val_acc']:.4f} | 测试: {result['test_acc']:.4f} | "
              f"参数: {result['params']:,}")
    
    return results

# ==================== 10. 主程序（手搓神经网络全流程） ====================

def main_handcrafted():
    """手搓神经网络主程序"""
    print("=" * 60)
    print("MNIST手写数字识别 - 完全手搓神经网络实现")
    print("=" * 60)
    
    # 1. 加载数据
    X, y = load_data("minst-demo.csv")
    
    # 2. 分割数据
    X_train, X_temp, y_train, y_temp = split_data(X, y, train_ratio=0.7)
    X_val, X_test, y_val, y_test = split_data(X_temp, y_temp, train_ratio=0.5)
    
    print(f"\n最终数据分割:")
    print(f"训练集: {X_train.shape}, {y_train.shape}")
    print(f"验证集: {X_val.shape}, {y_val.shape}")
    print(f"测试集: {X_test.shape}, {y_test.shape}")
    
    # 3. 标准化数据
    X_train, X_val = normalize_data(X_train, X_val)
    X_train, X_test = normalize_data(X_train, X_test)
    
    # 4. 训练主要神经网络
    print("\n" + "=" * 60)
    print("训练主要神经网络模型")
    print("=" * 60)
    
    # 创建神经网络模型（中等复杂度）
    model = HandcraftedNeuralNetwork(
        layer_dims=[784, 128, 64, 10],  # 输入层784，两个隐藏层，输出层10
        activations=["relu", "relu", "softmax"],
        learning_rate=0.01,
        random_seed=42,
        initialization="he"
    )
    
    # 训练模型
    model.train(
        X_train, y_train,
        epochs=30,
        batch_size=64,
        verbose=True,
        X_val=X_val,
        y_val=y_val
    )
    
    # 5. 评估模型
    print("\n" + "=" * 60)
    print("模型评估")
    print("=" * 60)
    
    train_accuracy = model.compute_accuracy(X_train, y_train)
    val_accuracy = model.compute_accuracy(X_val, y_val)
    test_accuracy, confusion_matrix = model.evaluate(X_test, y_test)
    
    print(f"训练集准确率: {train_accuracy:.4f}")
    print(f"验证集准确率: {val_accuracy:.4f}")
    print(f"测试集准确率: {test_accuracy:.4f}")
    
    # 6. 可视化结果
    print("\n" + "=" * 60)
    print("可视化结果")
    print("=" * 60)
    
    # 训练历史
    plot_training_history_manual(model.loss_history, model.accuracy_history)
    
    # 混淆矩阵
    plot_confusion_matrix_manual(confusion_matrix)
    
    # 预测样本
    visualize_predictions(model, X_test, y_test, num_samples=10)
    
    # 7. 对比实验（使用小数据集加速）
    print("\n" + "=" * 60)
    print("神经网络结构对比实验（使用小数据集）")
    print("=" * 60)
    
    # 使用小数据集加速对比实验
    X_train_small = X_train[:2000]
    y_train_small = y_train[:2000]
    X_val_small = X_val[:500]
    y_val_small = y_val[:500]
    X_test_small = X_test[:500]
    y_test_small = y_test[:500]
    
    results = compare_network_architectures(
        X_train_small, y_train_small,
        X_val_small, y_val_small,
        X_test_small, y_test_small
    )
    
   
    
    # 返回训练好的模型
    return model

# ==================== 11. 运行程序 ====================

if __name__ == "__main__":
    # 运行手搓神经网络
    trained_model = main_handcrafted()
    
    # 额外演示：查看权重
    print("\n" + "=" * 60)
    print("神经网络权重信息")
    print("=" * 60)
    
    parameters = trained_model.get_weights()
    for key in parameters:
        if 'W' in key:
            print(f"{key}: shape={parameters[key].shape}, "
                  f"min={parameters[key].min():.4f}, "
                  f"max={parameters[key].max():.4f}, "
                  f"mean={parameters[key].mean():.4f}")