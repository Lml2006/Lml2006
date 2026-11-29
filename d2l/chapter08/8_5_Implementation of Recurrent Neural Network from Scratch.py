%matplotlib inline
import math
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
batch_size, num_steps = 32, 35 
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
F.one_hot(torch.tensor([0, 2]), len(vocab))
X = torch.arange(10).reshape((2, 5))
F.one_hot(X.T, 28).shape
def get_params(vocab_size, num_hiddens, device):
    num_inputs = num_outputs = vocab_size
    def normal(shape):
        return torch.randn(size=shape, device=device) * 0.01
    # 隐藏层参数
    W_xh = normal((num_inputs, num_hiddens))
    W_hh = normal((num_hiddens, num_hiddens))
    b_h = torch.zeros(num_hiddens, device=device)
    # 输出层参数
    W_hq = normal((num_hiddens, num_outputs))
    b_q = torch.zeros(num_outputs, device=device)
    # 附加梯度
    params = [W_xh, W_hh, b_h, W_hq, b_q]
    for param in params:
        param.requires_grad_(True)
    return params
def init_rnn_state(batch_size, num_hiddens, device):
    return (torch.zeros((batch_size, num_hiddens), device=device), )
def rnn(inputs, state, params):
    # inputs的形状：(时间步数量，批量大小，词表大小)
    W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state
    outputs = []
    # X的形状：(批量大小，词表大小)
    for X in inputs:
        H = torch.tanh(torch.mm(X, W_xh) + torch.mm(H, W_hh) + b_h)
        Y = torch.mm(H, W_hq) + b_q
        outputs.append(Y)
    return torch.cat(outputs, dim=0), (H,)
class RNNModelScratch: #@save
    """从零开始实现的循环神经网络模型"""
    def __init__(self, vocab_size, num_hiddens, device,
                 get_params, init_state, forward_fn):
        self.vocab_size, self.num_hiddens = vocab_size, num_hiddens
        self.params = get_params(vocab_size, num_hiddens, device)
        self.init_state, self.forward_fn = init_state, forward_fn
    def __call__(self, X, state):
        X = F.one_hot(X.T, self.vocab_size).type(torch.float32)
        return self.forward_fn(X, state, self.params)
    def begin_state(self, batch_size, device):
        return self.init_state(batch_size, self.num_hiddens, device)
num_hiddens = 512
net = RNNModelScratch(len(vocab), num_hiddens, d2l.try_gpu(), get_params,
                      init_rnn_state, rnn)
state = net.begin_state(X.shape[0], d2l.try_gpu())
Y, new_state = net(X.to(d2l.try_gpu()), state)
Y.shape, len(new_state), new_state[0].shape
def predict_ch8(prefix, num_preds, net, vocab, device):  #@save
    """在prefix后面生成新字符"""
    state = net.begin_state(batch_size=1, device=device)
    outputs = [vocab[prefix[0]]]
    get_input = lambda: torch.tensor([outputs[-1]], device=device).reshape((1, 1))
    for y in prefix[1:]:  # 预热期
        _, state = net(get_input(), state)
        outputs.append(vocab[y])
    for _ in range(num_preds):  # 预测num_preds步
        y, state = net(get_input(), state)
        outputs.append(int(y.argmax(dim=1).reshape(1)))
    return ''.join([vocab.idx_to_token[i] for i in outputs])
predict_ch8('time traveller ', 10, net, vocab, d2l.try_gpu())
def grad_clipping(net, theta):  #@save
    """裁剪梯度"""
    if isinstance(net, nn.Module):
        params = [p for p in net.parameters() if p.requires_grad]
    else:
        params = net.params
    norm = torch.sqrt(sum(torch.sum((p.grad ** 2)) for p in params))
    if norm > theta:
        for param in params:
            param.grad[:] *= theta / norm
#@save
def train_epoch_ch8(net, train_iter, loss, updater, device, use_random_iter):
    """训练网络一个迭代周期（定义见第8章）"""
    state, timer = None, d2l.Timer()
    metric = d2l.Accumulator(2)  # 训练损失之和,词元数量
    for X, Y in train_iter:
        if state is None or use_random_iter:
            # 在第一次迭代或使用随机抽样时初始化state
            state = net.begin_state(batch_size=X.shape[0], device=device)
        else:
            if isinstance(net, nn.Module) and not isinstance(state, tuple):
                # state对于nn.GRU是个张量
                state.detach_()
            else:
                # state对于nn.LSTM或对于我们从零开始实现的模型是个张量
                for s in state:
                    s.detach_()
        y = Y.T.reshape(-1)
        X, y = X.to(device), y.to(device)
        y_hat, state = net(X, state)
        l = loss(y_hat, y.long()).mean()
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()
            l.backward()
            grad_clipping(net, 1)
            updater.step()
        else:
            l.backward()
            grad_clipping(net, 1)
            # 因为已经调用了mean函数
            updater(batch_size=1)
        metric.add(l * y.numel(), y.numel())
    return math.exp(metric[0] / metric[1]), metric[1] / timer.stop()
#@save
def train_ch8(net, train_iter, vocab, lr, num_epochs, device,
              use_random_iter=False):
    """训练模型（定义见第8章）"""
    loss = nn.CrossEntropyLoss()
    animator = d2l.Animator(xlabel='epoch', ylabel='perplexity',
                            legend=['train'], xlim=[10, num_epochs])
    # 初始化
    if isinstance(net, nn.Module):
        updater = torch.optim.SGD(net.parameters(), lr)
    else:
        updater = lambda batch_size: d2l.sgd(net.params, lr, batch_size)
    predict = lambda prefix: predict_ch8(prefix, 50, net, vocab, device)
    # 训练和预测
    for epoch in range(num_epochs):
        ppl, speed = train_epoch_ch8(
            net, train_iter, loss, updater, device, use_random_iter)
        if (epoch + 1) % 10 == 0:
            print(predict('time traveller'))
            animator.add(epoch + 1, [ppl])
    print(f'困惑度 {ppl:.1f}, {speed:.1f} 词元/秒 {str(device)}')
    print(predict('time traveller'))
    print(predict('traveller'))
num_epochs, lr = 500, 1
train_ch8(net, train_iter, vocab, lr, num_epochs, d2l.try_gpu())
net = RNNModelScratch(len(vocab), num_hiddens, d2l.try_gpu(), get_params,
                      init_rnn_state, rnn)
train_ch8(net, train_iter, vocab, lr, num_epochs, d2l.try_gpu(),
          use_random_iter=True)


# %matplotlib inline        # Jupyter魔法命令，内嵌绘图，Colab/Jupyter才生效，Py文件可注释掉
import math
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
# 超参数：批量大小，时间步长（每个序列样本长度）
batch_size, num_steps = 32, 35
# 加载时间机器数据集，返回迭代器和词表vocab
train_iter, vocab = d2l.load_data_time_machine(batch_size, num_steps)
# one-hot测试：把索引[0,2]转独热编码，长度等于词表大小
F.one_hot(torch.tensor([0, 2]), len(vocab))
# 构造测试输入X：shape=(2,5)  [批量,时间步]
X = torch.arange(10).reshape((2, 5))
# X.T 转置变成 (时间步,批量)，再做onehot；输出shape: [num_steps, batch_size, vocab_size]
F.one_hot(X.T, 28).shape
def get_params(vocab_size, num_hiddens, device):
    """初始化RNN所有可学习参数
    vocab_size：词表大小（输入维度=输出维度）
    num_hiddens：隐藏单元数量
    device：cpu/gpu
    """
    num_inputs = num_outputs = vocab_size
    def normal(shape):
        # 小随机数初始化权重，防止梯度爆炸；均值0方差0.01
        return torch.randn(size=shape, device=device) * 0.01
    # ---------- 隐藏层参数 ----------
    W_xh = normal((num_inputs, num_hiddens))  # 输入->隐藏: (V, H)
    W_hh = normal((num_hiddens, num_hiddens)) # 隐藏->隐藏: (H, H)
    b_h = torch.zeros(num_hiddens, device=device) # 隐藏层偏置 (H,)
    # ---------- 输出层参数 ----------
    W_hq = normal((num_hiddens, num_outputs)) # 隐藏->输出: (H, V)
    b_q = torch.zeros(num_outputs, device=device) # 输出偏置 (V,)
    params = [W_xh, W_hh, b_h, W_hq, b_q]
    for param in params:
        param.requires_grad_(True) # 开启梯度计算
    return params
def init_rnn_state(batch_size, num_hiddens, device):
    """初始化RNN隐藏状态
    返回元组，和LSTM接口保持统一（LSTM是h,c两个状态）
    shape: (batch_size, num_hiddens)
    """
    return (torch.zeros((batch_size, num_hiddens), device=device), )
def rnn(inputs, state, params):
    """RNN前向计算函数（核心公式）
    inputs: (时间步数量, 批量大小, 词表大小)
    state: 隐藏状态元组 (H,)
    params: 全部权重参数
    return: 拼接后的所有时刻输出，最新隐藏状态
    """
    W_xh, W_hh, b_h, W_hq, b_q = params
    H, = state   # 取出隐藏状态 H: [B, H]
    outputs = [] # 保存每一个时间步的输出Y
    # 逐个时间步循环计算
    for X in inputs: # X.shape = [B, V] 单时间步的一批样本
        # H_t = tanh(X_t @ W_xh + H_{t-1} @ W_hh + b_h)
        H = torch.tanh(torch.mm(X, W_xh) + torch.mm(H, W_hh) + b_h)
        # Y_t = H_t @ W_hq + b_q
        Y = torch.mm(H, W_hq) + b_q
        outputs.append(Y)
    # 把所有时间步输出在第0维拼接：(T*B, V)
    return torch.cat(outputs, dim=0), (H,)
class RNNModelScratch: #@save
    """从零开始实现的循环神经网络模型"""
    def __init__(self, vocab_size, num_hiddens, device,
                 get_params, init_state, forward_fn):
        self.vocab_size, self.num_hiddens = vocab_size, num_hiddens
        self.params = get_params(vocab_size, num_hiddens, device)
        self.init_state, self.forward_fn = init_state, forward_fn
    def __call__(self, X, state):
        """前向推理入口
        X: [batch_size, num_steps]  原始词索引
        state: 隐藏状态
        """
        # X.T: [num_steps, batch_size]
        # onehot之后: [T, B, V]，转float送入网络
        X = F.one_hot(X.T, self.vocab_size).type(torch.float32)
        return self.forward_fn(X, state, self.params)
    def begin_state(self, batch_size, device):
        """获取初始隐藏状态"""
        return self.init_state(batch_size, self.num_hiddens)
num_hiddens = 512
# 实例化RNN模型
net = RNNModelScratch(len(vocab), num_hiddens, d2l.try_gpu(), get_params,
                      init_rnn_state, rnn)
# 初始化状态，batch等于X的批量维度
state = net.begin_state(X.shape[0], d2l.try_gpu())
# 前向跑一遍测试维度
Y, new_state = net(X.to(d2l.try_gpu()), state)
# 打印输出形状、状态数量、新隐藏状态形状
Y.shape, len(new_state), new_state[0].shape
def predict_ch8(prefix, num_preds, net, vocab, device):  #@save
    """在prefix前缀后面生成新字符（文本生成）
    prefix：起始字符串
    num_preds：要预测生成多少个词元
    """
    state = net.begin_state(batch_size=1, device=device)
    outputs = [vocab[prefix[0]]] # 第一个字符转索引放入输出列表
    # 构造输入：拿上一步预测结果作为下一步输入，构造 [1,1] 的张量
    get_input = lambda: torch.tensor([outputs[-1]], device=device).reshape((1, 1))
    # -------- 预热阶段：先把prefix已知字符喂进网络，更新隐藏状态，不预测 --------
    for y in prefix[1:]:
        _, state = net(get_input(), state)
        outputs.append(vocab[y])
    # -------- 预测阶段：自回归生成num_preds个字符 --------
    for _ in range(num_preds):
        y, state = net(get_input(), state)
        # 取概率最大索引作为预测token
        outputs.append(int(y.argmax(dim=1).reshape(1)))
    # 索引转回字符串返回
    return ''.join([vocab.idx_to_token[i] for i in outputs])
# 测试生成：以 'time traveller ' 开头，往后生成10个字符
predict_ch8('time traveller ', 10, net, vocab, d2l.try_gpu())
def grad_clipping(net, theta):  #@save
    """梯度裁剪，解决RNN梯度爆炸问题
    theta：梯度L2范数上限
    """
    # 区分：是nn.Module内置模型，还是我们手写scratch模型
    if isinstance(net, nn.Module):
        params = [p for p in net.parameters() if p.requires_grad]
    else:
        params = net.params
    # 计算所有参数梯度的全局L2范数
    norm = torch.sqrt(sum(torch.sum((p.grad ** 2)) for p in params))
    # 如果范数超过阈值，按比例缩放梯度
    if norm > theta:
        for param in params:
            param.grad[:] *= theta / norm
#@save
def train_epoch_ch8(net, train_iter, loss, updater, device, use_random_iter):
    """训练一个epoch
    use_random_iter=True: 随机采样，样本之间时序无关，每次都重置state
    use_random_iter=False: 顺序分区采样，连续序列，state跨batch复用，需要detach截断梯度
    """
    state, timer = None, d2l.Timer()
    metric = d2l.Accumulator(2)  # 累加器：总损失之和，总词元数量
    for X, Y in train_iter:
        # 第一次循环 / 随机采样模式：初始化隐藏状态
        if state is None or use_random_iter:
            state = net.begin_state(batch_size=X.shape[0], device=device)
        else:
            # 顺序采样模式：隐藏状态detach，不让梯度一直往回传（时间截断BPTT）
            if isinstance(net, nn.Module) and not isinstance(state, tuple):
                state.detach_()
            else:
                for s in state:
                    s.detach_()
        # Y原始shape [B, T]，转置reshape成一维标签，和y_hat对齐
        y = Y.T.reshape(-1)
        X, y = X.to(device), y.to(device)
        y_hat, state = net(X, state)
        l = loss(y_hat, y.long()).mean()
        # 区分pytorch内置优化器 / d2l手写sgd
        if isinstance(updater, torch.optim.Optimizer):
            updater.zero_grad()
            l.backward()
            grad_clipping(net, 1)
            updater.step()
        else:
            l.backward()
            grad_clipping(net, 1)
            updater(batch_size=1)
        # 累计损失和样本数
        metric.add(l * y.numel(), y.numel())
    # 返回困惑度ppl，词元每秒速度
    return math.exp(metric[0] / metric[1]), metric[1] / timer.stop()
#@save
def train_ch8(net, train_iter, vocab, lr, num_epochs, device,
              use_random_iter=False):
    """训练主函数
    """
    loss = nn.CrossEntropyLoss()
    animator = d2l.Animator(xlabel='epoch', ylabel='perplexity',
                            legend=['train'], xlim=[10, num_epochs])
    # 选择优化器
    if isinstance(net, nn.Module):
        updater = torch.optim.SGD(net.parameters(), lr)
    else:
        updater = lambda batch_size: d2l.sgd(net.params, lr, batch_size)
    # 包装预测函数：每次生成50个字符
    predict = lambda prefix: predict_ch8(prefix, 50, net, vocab, device)
    for epoch in range(num_epochs):
        ppl, speed = train_epoch_ch8(
            net, train_iter, loss, updater, device, use_random_iter)
        # 每10轮打印生成文本
        if (epoch + 1) % 10 == 0:
            print(predict('time traveller'))
            animator.add(epoch + 1, [ppl])
    print(f'困惑度 {ppl:.1f}, {speed:.1f} 词元/秒 {str(device)}')
    print(predict('time traveller'))
    print(predict('traveller'))
num_epochs, lr = 500, 1
# 顺序分区采样训练（默认use_random_iter=False）
train_ch8(net, train_iter, vocab, lr, num_epochs, d2l.try_gpu())
# 重新初始化模型，使用随机采样对比效果
net = RNNModelScratch(len(vocab), num_hiddens, d2l.try_gpu(), get_params,
                      init_rnn_state, rnn)
train_ch8(net, train_iter, vocab, lr, num_epochs, d2l.try_gpu(),
          use_random_iter=True)
