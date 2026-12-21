import torch 
from torch import nn   
from d2l import torch as d2l      
batch_size, num_steps = 32, 35   
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
def get_params(vocab_size, num_hiddens, device):
    num_inputs = num_outputs = vocab_size 
    def normal(shape):
        return torch.randn(size=shape, device=device)*0.01
    def three(): 
        return (normal((num_inputs, num_hiddens)),
                normal((num_hiddens, num_hiddens)),
                torch.zeros(num_hiddens, device=device))
    W_xz, W_hz, b_z = three()  # 更新门参数
    W_xr, W_hr, b_r = three()  # 重置门参数
    W_xh, W_hh, b_h = three()  # 候选隐状态参数
    # 输出层参数
    W_hq = normal((num_hiddens, num_outputs))
    b_q = torch.zeros(num_outputs, device=device)
    # 附加梯度
    params = [W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_hq, b_q]
    for param in params:
        param.requires_grad_(True)
    return params
  def init_gru_state(batch_size, num_hiddens, device):
    return (torch.zeros((batch_size, num_hiddens), device=device), )
def gru(inputs, state, params):
    W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state
    outputs = []
    for X in inputs:
        Z = torch.sigmoid((X @ W_xz) + (H @ W_hz) + b_z)
        R = torch.sigmoid((X @ W_xr) + (H @ W_hr) + b_r)
        H_tilda = torch.tanh((X @ W_xh) + ((R * H) @ W_hh) + b_h)
        H = Z * H + (1 - Z) * H_tilda
        Y = H @ W_hq + b_q
        outputs.append(Y)
    return torch.cat(outputs, dim=0), (H,)
  vocab_size, num_hiddens, device = len(vocab), 256, d2l.try_gpu()
num_epochs, lr = 500, 1
model = d2l.RNNModelScratch(len(vocab), num_hiddens, device, get_params,
                            init_gru_state, gru)
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)
num_inputs = vocab_size
gru_layer = nn.GRU(num_inputs, num_hiddens)
model = d2l.RNNModel(gru_layer, len(vocab))
model = model.to(device)
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)


# 导入 PyTorch 核心库
import torch
# 导入神经网络模块，用来调用内置 GRU
from torch import nn
# d2l 是动手学深度学习工具库，提供数据加载、训练、绘图等辅助函数
from d2l import torch as d2l
# 超参数设置
# batch_size：一个批次里面样本数量；num_steps：时间步长度（序列长度）
batch_size, num_steps = 32, 35
# 加载《时间机器》文本数据集，返回迭代器、词表（字符映射表）
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
def get_params(vocab_size, num_hiddens, device):
    """
    初始化 GRU 全部参数
    vocab_size：词表大小，同时是输入、输出维度
    num_hiddens：隐藏层单元数量
    device：运行设备（CPU / GPU）
    """
    # 输入、输出维度都等于词表大小，字符预测：输入字符，输出下一个字符
    num_inputs = num_outputs = vocab_size
    def normal(shape):
        # 生成指定形状、均值为 0、方差小的随机权重，防止梯度爆炸
        return torch.randn(size=shape, device=device) * 0.01
    def three():
        # 一次性返回：输入权重、隐藏状态权重、偏置，供三个门复用
        return (normal((num_inputs, num_hiddens)),
                normal((num_hiddens, num_hiddens)),
                torch.zeros(num_hiddens, device=device))
    # 更新门 z：控制保留多少旧隐藏状态
    W_xz, W_hz, b_z = three()
    # 重置门 r：控制多大程度遗忘之前的隐藏状态
    W_xr, W_hr, b_r = three()
    # 候选隐藏状态 h~：重置门筛选后的新候选状态
    W_xh, W_hh, b_h = three()
    # 输出层：把隐藏状态映射到词表，预测下一个字符
    W_hq = normal((num_hiddens, num_outputs))
    b_q = torch.zeros(num_outputs, device=device)
    # 把所有参数放进列表
    params = [W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_hq, b_q]
    for param in params:
        # 标记参数需要计算梯度，训练时反向传播更新
        param.requires_grad_(True)
    return params
def init_gru_state(batch_size, num_hiddens, device):
    """
    初始化批次的隐藏状态，GRU 只有一个隐藏状态（不像 LSTM 有 cell 状态）
    返回元组，和 d2l 框架接口保持一致
    """
    return (torch.zeros((batch_size, num_hiddens), device=device), )
def gru(inputs, state, params):
    """
    手动 GRU 前向计算
    inputs：时间步序列，每一个元素是一个时间步的批量输入
    state：上一时刻隐藏状态
    params：全部可学习参数
    """
    W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state   # 取出上一时刻隐藏状态 H
    outputs = [] # 保存每个时间步的预测输出
    # 逐个时间步循环计算
    for X in inputs:
        # 更新门 Z：sigmoid → 输出 0~1，越大越保留旧状态
        Z = torch.sigmoid((X @ W_xz) + (H @ W_hz) + b_z)
        # 重置门 R：sigmoid → 接近 0 代表尽量清空历史隐藏状态
        R = torch.sigmoid((X @ W_xr) + (H @ W_hr) + b_r)
        # 候选隐状态 H_tilda：使用重置门过滤旧 H 之后，tanh 压缩到 [-1,1]
        H_tilda = torch.tanh((X @ W_xh) + ((R * H) @ W_hh) + b_h)
        # GRU 状态更新公式：Z 控制新旧状态融合
        H = Z * H + (1 - Z) * H_tilda
        # 当前时刻预测输出：隐藏状态过全连接输出层
        Y = H @ W_hq + b_q
        outputs.append(Y)
    # 把所有时间步输出在第 0 维拼接；返回新隐藏状态（元组形式适配框架）
    return torch.cat(outputs, dim=0), (H,)
# 配置模型维度与设备
vocab_size, num_hiddens, device = len(vocab), 256, d2l.try_gpu()
# 训练轮数、学习率
num_epochs, lr = 500, 1
# 使用 d2l 的 scratch 原生 RNN 模型包装器，接入自己写的 GRU 函数
model = d2l.RNNModelScratch(len(vocab), num_hiddens, device, get_params,
                            init_gru_state, gru)
# 训练手动实现的 GRU，同时打印困惑度、绘图
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)
# ========== 下面是 PyTorch 官方内置 GRU 版本，简洁高效 ==========
num_inputs = vocab_size
# 构造官方 GRU 层：输入维度，隐藏单元数；默认单层
gru_layer = nn.GRU(num_inputs, num_hiddens)
# d2l 封装的 RNN 预测模型，GRU 层 + 输出映射层
model = d2l.RNNModel(gru_layer, len(vocab))
# 模型搬到 GPU/对应设备
model = model.to(device)
# 训练内置 GRU 版本
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)
