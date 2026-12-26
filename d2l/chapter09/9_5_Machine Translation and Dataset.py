import os
import torch
from d2l import torch as d2l
#@save 
d2l.DATA_HUB['fra-eng'] = (d2l.DATA_URL + 'fra-eng.zip',
                           '94646ad1522d915e7b0f9296181140edcf86a4f5')
#@save
def read_data_nmt():
    """载入“英语－法语”数据集"""
    data_dir = d2l.download_extract('fra-eng')
    with open(os.path.join(data_dir, 'fra.txt'), 'r',
             encoding='utf-8') as f:
        return f.read()
raw_text = read_data_nmt()
print(raw_text[:75])
#@save
def preprocess_nmt(text):
    """预处理“英语－法语”数据集"""
    def no_space(char, prev_char):
        return char in set(',.!?') and prev_char != ' '
    # 使用空格替换不间断空格
    # 使用小写字母替换大写字母
    text = text.replace('\u202f', ' ').replace('\xa0', ' ').lower()
    # 在单词和标点符号之间插入空格
    out = [' ' + char if i > 0 and no_space(char, text[i - 1]) else char
           for i, char in enumerate(text)]
    return ''.join(out)
text = preprocess_nmt(raw_text)
print(text[:80])
#@save
def tokenize_nmt(text, num_examples=None):
    """词元化“英语－法语”数据数据集"""
    source, target = [], []
    for i, line in enumerate(text.split('\n')):
        if num_examples and i > num_examples:
            break
        parts = line.split('\t')
        if len(parts) == 2:
            source.append(parts[0].split(' '))
            target.append(parts[1].split(' '))
    return source, target
source, target = tokenize_nmt(text)
source[:6], target[:6]
#@save
def show_list_len_pair_hist(legend, xlabel, ylabel, xlist, ylist):
    """绘制列表长度对的直方图"""
    d2l.set_figsize()
    _, _, patches = d2l.plt.hist(
        [[len(l) for l in xlist], [len(l) for l in ylist]])
    d2l.plt.xlabel(xlabel)
    d2l.plt.ylabel(ylabel)
    for patch in patches[1].patches:
        patch.set_hatch('/')
    d2l.plt.legend(legend)
show_list_len_pair_hist(['source', 'target'], '# tokens per sequence',
                        'count', source, target);
src_vocab = d2l.Vocab(source, min_freq=2,
                      reserved_tokens=['<pad>', '<bos>', '<eos>'])
len(src_vocab)
#@save
def truncate_pad(line, num_steps, padding_token):
    """截断或填充文本序列"""
    if len(line) > num_steps:
        return line[:num_steps]  # 截断
    return line + [padding_token] * (num_steps - len(line))  # 填充
truncate_pad(src_vocab[source[0]], 10, src_vocab['<pad>'])
#@save
def build_array_nmt(lines, vocab, num_steps):
    """将机器翻译的文本序列转换成小批量"""
    lines = [vocab[l] for l in lines]
    lines = [l + [vocab['<eos>']] for l in lines]
    array = torch.tensor([truncate_pad(
        l, num_steps, vocab['<pad>']) for l in lines])
    valid_len = (array != vocab['<pad>']).type(torch.int32).sum(1)
    return array, valid_len
  #@save
def load_data_nmt(batch_size, num_steps, num_examples=600):
    """返回翻译数据集的迭代器和词表"""
    text = preprocess_nmt(read_data_nmt())
    source, target = tokenize_nmt(text, num_examples)
    src_vocab = d2l.Vocab(source, min_freq=2,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
    tgt_vocab = d2l.Vocab(target, min_freq=2,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
    src_array, src_valid_len = build_array_nmt(source, src_vocab, num_steps)
    tgt_array, tgt_valid_len = build_array_nmt(target, tgt_vocab, num_steps)
    data_arrays = (src_array, src_valid_len, tgt_array, tgt_valid_len)
    data_iter = d2l.load_array(data_arrays, batch_size)
    return data_iter, src_vocab, tgt_vocabtrain_iter, src_vocab, tgt_vocab = load_data_nmt(batch_size=2, num_steps=8)
for X, X_valid_len, Y, Y_valid_len in train_iter:
    print('X:', X.type(torch.int32))
    print('X的有效长度:', X_valid_len)
    print('Y:', Y.type(torch.int32))
    print('Y的有效长度:', Y_valid_len)
    break


import os
import torch
from d2l import torch as d2l
# @save 标记：d2l 会识别这个标记，方便后续保存复用这段代码
# 在 d2l 的数据集注册表中注册 英法翻译数据集
# 元组：(数据集下载地址, 文件哈希校验值，用来校验文件是否完整)
d2l.DATA_HUB['fra-eng'] = (d2l.DATA_URL + 'fra-eng.zip',
                           '94646ad1522d915e7b0f9296181140edcf86a4f5')
# @save
def read_data_nmt():
    """载入“英语－法语”数据集"""
    # 下载并自动解压注册好的 fra-eng 数据集，返回解压后的文件夹路径
    data_dir = d2l.download_extract('fra-eng')
    # 打开数据集里的 fra.txt，一行行是【英语句子\t法语句子】
    with open(os.path.join(data_dir, 'fra.txt'), 'r',
             encoding='utf-8') as f:
        return f.read()
# 读取原始文本
raw_text = read_data_nmt()
# 打印前75个字符，看原始数据长什么样
print(raw_text[:75])
# @save
def preprocess_nmt(text):
    """预处理“英语－法语”数据集"""
    def no_space(char, prev_char):
        # 判断：当前字符是标点 , . ! ? 并且前一个字符不是空格
        # 满足条件就需要在标点前面加空格，分开单词和标点
        return char in set(',.!?') and prev_char != ' '
    # \u202f、\xa0 是不间断空格，替换成普通空格；全部转为小写
    text = text.replace('\u202f', ' ').replace('\xa0', ' ').lower()
    # 逐字符遍历，满足条件就在标点前增加空格
    out = [' ' + char if i > 0 and no_space(char, text[i - 1]) else char
           for i, char in enumerate(text)]
    # 拼接成处理完成的字符串返回
    return ''.join(out)
# 执行文本预处理
text = preprocess_nmt(raw_text)
# 打印预处理之后前80字符观察效果
print(text[:80])
# @save
def tokenize_nmt(text, num_examples=None):
    """词元化“英语－法语”数据集
    把句子切分成单词列表，返回源语言（英语）列表、目标语言（法语）列表
    num_examples：限制读取多少条句子，方便快速实验
    """
    source, target = [], []
    # 按换行切分成一行一行
    for i, line in enumerate(text.split('\n')):
        # 如果设置了样本上限，超过就停止读取
        if num_examples and i > num_examples:
            break
        # 每行用制表符 \t 切为【英文句子，法语句子】
        parts = line.split('\t')
        if len(parts) == 2:
            # 按空格切分得到词元列表，分别存入 source、target
            source.append(parts[0].split(' '))
            target.append(parts[1].split(' '))
    return source, target
# 词元化，得到源序列列表、目标序列列表
source, target = tokenize_nmt(text)
# 查看前6组源、目标句子
source[:6], target[:6]
# @save
def show_list_len_pair_hist(legend, xlabel, ylabel, xlist, ylist):
    """绘制列表长度对的直方图
    统计源句子、目标句子的词元数量分布，方便选择 num_steps
    """
    d2l.set_figsize()
    # 统计每个序列长度，画双组直方图
    _, _, patches = d2l.plt.hist(
        [[len(l) for l in xlist], [len(l) for l in ylist]])
    d2l.plt.xlabel(xlabel)
    d2l.plt.ylabel(ylabel)
    # 给第二组（target）直方图加上斜线填充标记区分
    for patch in patches[1].patches:
        patch.set_hatch('/')
    d2l.plt.legend(legend)
# 画图：源、目标句子词元数量分布
show_list_len_pair_hist(['source', 'target'], '# tokens per sequence',
                        'count', source, target);
# 构建源语言词表
# min_freq=2：出现少于2次的词不放进词表
# reserved_tokens：预留特殊 token：填充符<pad>、句子开始<bos>、句子结束<eos>
src_vocab = d2l.Vocab(source, min_freq=2,
                      reserved_tokens=['<pad>', '<bos>', '<eos>'])
# 输出源词表大小
len(src_vocab)
# @save
def truncate_pad(line, num_steps, padding_token):
    """截断或填充文本序列
    line：词元索引列表
    num_steps：统一固定序列长度
    padding_token：填充用的 token 索引
    长度太长：截断到 num_steps；太短：后面补 <pad>
    """
    if len(line) > num_steps:
        return line[:num_steps]  # 截断
    return line + [padding_token] * (num_steps - len(line))  # 填充
# 测试：把 source[0] 转为索引，固定长度 10，不足用 <pad> 填充
truncate_pad(src_vocab[source[0]], 10, src_vocab['<pad>'])
# @save
def build_array_nmt(lines, vocab, num_steps):
    """将机器翻译的文本序列转换成小批量张量
    lines：词元字符串列表
    vocab：对应的词表
    num_steps：固定序列长度
    返回：
        array：shape [样本数, num_steps]，每个元素是词元索引
        valid_len：每个样本有效长度（不算后面填充的 <pad>），后续计算损失屏蔽填充位
    """
    # 词元字符串转为词表索引
    lines = [vocab[l] for l in lines]
    # 每条句子末尾追加 <eos> 表示句子结束
    lines = [l + [vocab['<eos>']] for l in lines]
    # 统一截断/填充，转为 tensor
    array = torch.tensor([truncate_pad(
        l, num_steps, vocab['<pad>']) for l in lines])
    # 统计每条样本非 pad 的数量 = 有效长度
    valid_len = (array != vocab['<pad>']).type(torch.int32).sum(1)
    return array, valid_len
# @save
def load_data_nmt(batch_size, num_steps, num_examples=600):
    """返回翻译数据集的迭代器和词表
    batch_size：批次大小
    num_steps：序列固定长度
    num_examples：读取多少条翻译样本
    return：数据迭代器、源词表、目标词表
    """
    # 读取 + 预处理
    text = preprocess_nmt(read_data_nmt())
    # 词元化
    source, target = tokenize_nmt(text, num_examples)
    # 分别构建源语言、目标语言词表
    src_vocab = d2l.Vocab(source, min_freq=2,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
    tgt_vocab = d2l.Vocab(target, min_freq=2,
                          reserved_tokens=['<pad>', '<bos>', '<eos>'])
    # 转为张量 + 有效长度
    src_array, src_valid_len = build_array_nmt(source, src_vocab, num_steps)
    tgt_array, tgt_valid_len = build_array_nmt(target, tgt_vocab, num_steps)
    data_arrays = (src_array, src_valid_len, tgt_array, tgt_valid_len)
    # 构造 pytorch 小批量迭代器，随机分 batch
    data_iter = d2l.load_array(data_arrays, batch_size)
    return data_iter, src_vocab, tgt_vocab
# 加载数据：batch_size=2，固定序列长度 8，默认取前 600 条样本
train_iter, src_vocab, tgt_vocab = load_data_nmt(batch_size=2, num_steps=8)
# 取一个 batch 查看效果
for X, X_valid_len, Y, Y_valid_len in train_iter:
    print('X:', X.type(torch.int32))
    print('X的有效长度:', X_valid_len)
    print('Y:', Y.type(torch.int32))
    print('Y的有效长度:', Y_valid_len)
    break
