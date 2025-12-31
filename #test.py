#test
import numpy as np

NETWORK_SHAPE = [3,4,2]

#生成权重矩阵
def creat_weights(n_inputs,n_neurons):
    return  np.random.randn(n_inputs,n_neurons)

#激活函数
def activation_function(sum1):
    if sum1>0:
        return sum1
    else:
        return 0

#生成偏置
def creat_biases(n_neurons):
    return np.random.randn(n_neurons)

#定义层
class Layer:
    def __init__(self, n_inputs, n_neurons):
        self.weights = np.random.randn(n_inputs,n_neurons)
        self.biases = np.random.randn(n_neurons)
        def forward(self, inputs):
            sum1 = np.dot(inputs, self.weights) + self.biases
            self.output = activation_function(sum1)
            return self.output

#定义一个网络层
class Network:
    def __init__(self, network_shape):
        self.layers = []
        for i in range(len(network_shape)-1):
            layer = Layer(network_shape[i], network_shape[i+1])
            self.layers.append(layer)
    
    def forward(self, inputs):
        for layer in self.layers:
            inputs = layer.forward(inputs)
        return inputs

weights = creat_weights(3,4)
print(weights)
biases = creat_biases(4)
print(biases)   