import torch
from torch import nn
from d2l import torch as d2l
batch_size, num_steps = 32, 35 
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
vocab_size, num_hiddens, num_layers = len(vocab), 256, 2
num_inputs = vocab_size
device = d2l.try_gpu()
lstm_layer = nn.LSTM(num_inputs, num_hiddens, num_layers)
model = d2l.RNNModel(lstm_layer, len(vocab))
model = model.to(device)
num_epochs, lr = 500, 2
d2l.train_ch8(model, train_iter, vocab, lr*1.0, num_epochs, device)


import torch
from torch import nn
from d2l import torch as d2l
# 批次大小：一次送入多少样本；时间步：每个序列包含多少个时间点
batch_size, num_steps = 32, 35
# 加载《时间机器》数据集，返回迭代器和词表
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
vocab_size, num_hiddens, num_layers = len(vocab), 256, 2  # 词表大小、隐藏单元数、LSTM层数
num_inputs = vocab_size                                   # 输入特征维度等于词表大小（one-hot）
device = d2l.try_gpu()                                    # 优先使用GPU，没有则CPU
# 构造LSTM层：输入维度、隐藏单元数量、堆叠层数
lstm_layer = nn.LSTM(num_inputs, num_hiddens, num_layers)
# 用d2l封装的RNNModel包装循环层，后面接上输出层（预测下一个词）
model = d2l.RNNModel(lstm_layer, len(vocab))
# 将模型搬运到指定设备（GPU/CPU）
model = model.to(device)
num_epochs, lr = 500, 2                                   # 训练轮数、学习率
# 训练文本预测模型（d2l封装好的第8章训练函数）
d2l.train_ch8(model, train_iter, vocab, lr*1.0, num_epochs, device)
