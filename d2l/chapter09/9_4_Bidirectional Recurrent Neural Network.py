import torch
from torch import nn
from d2l import torch as d2l
# 加载数据
batch_size, num_steps, device = 32, 35, d2l.try_gpu() 
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
# 通过设置“bidirective=True”来定义双向LSTM模型
vocab_size, num_hiddens, num_layers = len(vocab), 256, 2
num_inputs = vocab_size
lstm_layer = nn.LSTM(num_inputs, num_hiddens, num_layers, bidirectional=True)
model = d2l.RNNModel(lstm_layer, len(vocab))
model = model.to(device)
# 训练模型
num_epochs, lr = 500, 1
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)


import torch
from torch import nn
from d2l import torch as d2l
# ---------------------- 超参数与设备配置 ----------------------
batch_size, num_steps, device = 32, 35, d2l.try_gpu()
# batch_size：每个批次样本数量
# num_steps：时间步长，也就是序列的长度，一次读入连续35个词元
# d2l.try_gpu()：优先尝试GPU，没有GPU就自动使用CPU
# 加载《时间机器》数据集，得到迭代器和词表
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
# train_iter：训练数据迭代器，每次输出一批时序样本和标签
# vocab：词表，记录词元到索引的映射
# ---------------------- 模型参数定义 ----------------------
vocab_size, num_hiddens, num_layers = len(vocab), 256, 2
# vocab_size：词表总大小，输入、输出分类的维度
# num_hiddens：LSTM 单个方向隐藏单元数量
# num_layers：LSTM 堆叠层数（2层）
num_inputs = vocab_size  # 输入特征维度，这里用独热编码，维度等于词表大小
# 构建双向LSTM层，bidirectional=True 开启双向
lstm_layer = nn.LSTM(num_inputs, num_hiddens, num_layers, bidirectional=True)
# 双向 LSTM：同时从左向右、从右向左提取序列信息
# 注意：双向RNN做语言生成（预测下一个词）本身有缺陷，因为未来信息泄露
# 包装成 d2l 的 RNNModel，自动处理输出映射到词表
model = d2l.RNNModel(lstm_layer, len(vocab))
# RNNModel：把循环层 + 输出全连接层封装在一起，输出各个词元预测概率
# 将模型迁移到指定设备（GPU/CPU）
model = model.to(device)
# ---------------------- 训练配置与启动训练 ----------------------
num_epochs, lr = 500, 1
# num_epochs：训练轮数
# lr：学习率
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)
# train_ch8：d2l 封装好的时序语言模型训练函数，包含损失、优化、困惑度评估、绘图
