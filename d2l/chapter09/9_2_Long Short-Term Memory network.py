import torch
from torch import nn
from d2l import torch as d2l 
batch_size, num_steps = 32, 35 
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
def get_lstm_params(vocab_size, num_hiddens, device):
    num_inputs = num_outputs = vocab_size 
    def normal(shape):
        return torch.randn(size=shape, device=device)*0.01
    def three():
        return (normal((num_inputs, num_hiddens)),
                normal((num_hiddens, num_hiddens)),
                torch.zeros(num_hiddens, device=device))
    W_xi, W_hi, b_i = three()  # 输入门参数
    W_xf, W_hf, b_f = three()  # 遗忘门参数
    W_xo, W_ho, b_o = three()  # 输出门参数
    W_xc, W_hc, b_c = three()  # 候选记忆元参数
    # 输出层参数
    W_hq = normal((num_hiddens, num_outputs))
    b_q = torch.zeros(num_outputs, device=device)
    # 附加梯度
    params = [W_xi, W_hi, b_i, W_xf, W_hf, b_f, W_xo, W_ho, b_o, W_xc, W_hc,
              b_c, W_hq, b_q]
    for param in params:
        param.requires_grad_(True)
    return params
  def init_lstm_state(batch_size, num_hiddens, device):
    return (torch.zeros((batch_size, num_hiddens), device=device),
            torch.zeros((batch_size, num_hiddens), device=device))
def lstm(inputs, state, params):
    [W_xi, W_hi, b_i, W_xf, W_hf, b_f, W_xo, W_ho, b_o, W_xc, W_hc, b_c,
     W_hq, b_q] = params
    (H, C) = state
    outputs = []
    for X in inputs:
        I = torch.sigmoid((X @ W_xi) + (H @ W_hi) + b_i)
        F = torch.sigmoid((X @ W_xf) + (H @ W_hf) + b_f)
        O = torch.sigmoid((X @ W_xo) + (H @ W_ho) + b_o)
        C_tilda = torch.tanh((X @ W_xc) + (H @ W_hc) + b_c)
        C = F * C + I * C_tilda
        H = O * torch.tanh(C)
        Y = (H @ W_hq) + b_q
        outputs.append(Y)
    return torch.cat(outputs, dim=0), (H, C)
  vocab_size, num_hiddens, device = len(vocab), 256, d2l.try_gpu()
num_epochs, lr = 500, 1
model = d2l.RNNModelScratch(len(vocab), num_hiddens, device, get_lstm_params,
                            init_lstm_state, lstm)
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)
num_inputs = vocab_size
lstm_layer = nn.LSTM(num_inputs, num_hiddens)
model = d2l.RNNModel(lstm_layer, len(vocab))
model = model.to(device)
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)


# 导入 PyTorch 主模块
import torch
# 导入神经网络模块
from torch import nn
# 导入 d2l 工具库（李沐动手学深度学习）
from d2l import torch as d2l
# 批次大小、时间步长：一批 32 条序列，每条序列长度 35
batch_size, num_steps = 32, 35
# 加载《时间机器》文本数据集，返回迭代器和词表
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
def get_lstm_params(vocab_size, num_hiddens, device):
    """
    初始化 LSTM 全部参数
    vocab_size：词表大小（输入、输出维度）
    num_hiddens：隐藏状态维度
    device：设备（CPU/GPU）
    """
    # 输入维度、输出维度都等于词表大小
    num_inputs = num_outputs = vocab_size
    def normal(shape):
        # 标准正态初始化，乘以 0.01 缩小权重，防止梯度爆炸
        return torch.randn(size=shape, device=device) * 0.01
    def three():
        """
        生成一组（输入权重、隐藏权重、偏置）
        输入门、遗忘门、输出门、候选记忆单元都复用这个结构
        """
        return (normal((num_inputs, num_hiddens)),
                normal((num_hiddens, num_hiddens)),
                torch.zeros(num_hiddens, device=device))
    # 输入门：控制哪些新信息存入记忆
    W_xi, W_hi, b_i = three()
    # 遗忘门：控制保留多少旧记忆 C
    W_xf, W_hf, b_f = three()
    # 输出门：控制记忆多少信息输出到隐藏状态 H
    W_xo, W_ho, b_o = three()
    # 候选记忆元：新候选信息
    W_xc, W_hc, b_c = three()
    # 输出层：把隐藏状态映射到词表维度，预测下一个词
    W_hq = normal((num_hiddens, num_outputs))
    b_q = torch.zeros(num_outputs, device=device)
    # 收集全部参数
    params = [W_xi, W_hi, b_i, W_xf, W_hf, b_f, W_xo, W_ho, b_o, W_xc, W_hc,
              b_c, W_hq, b_q]
    for param in params:
        # 开启梯度计算，用于反向传播更新
        param.requires_grad_(True)
    return params
def init_lstm_state(batch_size, num_hiddens, device):
    """
    LSTM 初始状态：包含隐藏状态 H 和记忆单元 C，二者初始全 0
    返回元组 (H, C)
    """
    return (torch.zeros((batch_size, num_hiddens), device=device),
            torch.zeros((batch_size, num_hiddens), device=device))
def lstm(inputs, state, params):
    """
    手写 LSTM 前向计算函数
    inputs：按时间步拆分的输入列表，每个元素是一个时间步的批次特征
    state：上一时刻状态 (H, C)
    params：所有可学习参数
    """
    # 解包参数
    [W_xi, W_hi, b_i, W_xf, W_hf, b_f, W_xo, W_ho, b_o, W_xc, W_hc, b_c,
     W_hq, b_q] = params
    H, C = state  # 上一时刻隐藏状态、记忆单元
    outputs = []  # 保存每个时间步的预测结果
    for X in inputs:
        # 输入门 I，sigmoid 输出 0~1 权重
        I = torch.sigmoid((X @ W_xi) + (H @ W_hi) + b_i)
        # 遗忘门 F，决定遗忘多少旧记忆
        F = torch.sigmoid((X @ W_xf) + (H @ W_hf) + b_f)
        # 输出门 O，控制记忆单元多少内容输出给隐藏状态
        O = torch.sigmoid((X @ W_xo) + (H @ W_ho) + b_o)
        # 候选记忆 C_tilda，tanh 把值压缩到 (-1,1)
        C_tilda = torch.tanh((X @ W_xc) + (H @ W_hc) + b_c)
        # 更新记忆单元：遗忘旧部分 + 加入新候选信息
        C = F * C + I * C_tilda
        # 更新隐藏状态：输出门 × 经过 tanh 激活的记忆单元
        H = O * torch.tanh(C)
        # 输出层，预测下一时刻单词
        Y = (H @ W_hq) + b_q
        outputs.append(Y)
    # 把各时间步输出在第 0 维拼接，返回输出 + 最新状态
    return torch.cat(outputs, dim=0), (H, C)
# 配置超参：词表大小、隐藏单元数、运行设备
vocab_size, num_hiddens, device = len(vocab), 256, d2l.try_gpu()
# 训练轮数、学习率
num_epochs, lr = 500, 1
# 构建【手写版 LSTM 模型】，使用 d2l 的 RNNModelScratch 包装
model = d2l.RNNModelScratch(len(vocab), num_hiddens, device, get_lstm_params,
                            init_lstm_state, lstm)
# 训练手写 LSTM
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)
# ------------------- 下面是 PyTorch 官方内置 LSTM 版本 -------------------
num_inputs = vocab_size
# 构造官方 LSTM 层，输入维度、隐藏单元数量，默认单层
lstm_layer = nn.LSTM(num_inputs, num_hiddens)
# 用 d2l 包装：循环层 + 输出映射到词表
model = d2l.RNNModel(lstm_layer, len(vocab))
# 迁移到指定设备
model = model.to(device)
# 训练官方 LSTM
d2l.train_ch8(model, train_iter, vocab, lr, num_epochs, device)
