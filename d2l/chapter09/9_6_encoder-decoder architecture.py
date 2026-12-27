from torch import nn
#@save 
class Encoder(nn.Module):
    """编码器-解码器架构的基本编码器接口"""
    def __init__(self, **kwargs):
        super(Encoder, self).__init__(**kwargs)
    def forward(self, X, *args):
        raise NotImplementedError
#@save
class Decoder(nn.Module):
    """编码器-解码器架构的基本解码器接口"""
    def __init__(self, **kwargs):
        super(Decoder, self).__init__(**kwargs)
    def init_state(self, enc_outputs, *args):
        raise NotImplementedError
    def forward(self, X, state):
        raise NotImplementedError
#@save
class EncoderDecoder(nn.Module):
    """编码器-解码器架构的基类"""
    def __init__(self, encoder, decoder, **kwargs):
        super(EncoderDecoder, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
    def forward(self, enc_X, dec_X, *args):
        enc_outputs = self.encoder(enc_X, *args)
        dec_state = self.decoder.init_state(enc_outputs, *args)
        return self.decoder(dec_X, dec_state)


from torch import nn
#@save
class Encoder(nn.Module):
    """编码器-解码器架构的基本编码器接口
    所有自定义编码器都应该继承这个基类，重写 forward 方法
    """
    def __init__(self, **kwargs):
        # 调用父类 nn.Module 的构造函数
        super(Encoder, self).__init__(**kwargs)
    def forward(self, X, *args):
        """前向传播
        :param X: 编码器的输入序列
        :param args: 其他可选参数
        :return: 编码输出（后续给解码器使用）
        """
        # 基类不实现具体逻辑，子类必须覆盖该方法，否则调用时报错
        raise NotImplementedError
#@save
class Decoder(nn.Module):
    """编码器-解码器架构的基本解码器接口
    所有自定义解码器继承此类，需要实现 init_state 和 forward
    """
    def __init__(self, **kwargs):
        super(Decoder, self).__init__(**kwargs)
    def init_state(self, enc_outputs, *args):
        """根据编码器的输出初始化解码器状态
        :param enc_outputs: Encoder 得到的编码结果
        :param args: 其他辅助参数
        :return: 解码器初始状态（如 RNN 的 hidden state）
        """
        raise NotImplementedError
    def forward(self, X, state):
        """解码器前向计算
        :param X: 解码器当前步输入（目标序列）
        :param state: 解码器状态（会随时间步更新）
        :return: 解码输出 + 更新后的状态
        """
        raise NotImplementedError
#@save
class EncoderDecoder(nn.Module):
    """编码器-解码器架构的基类，把 encoder 和 decoder 组装成一个完整模型"""
    def __init__(self, encoder, decoder, **kwargs):
        super(EncoderDecoder, self).__init__(**kwargs)
        self.encoder = encoder   # 保存传入的编码器实例
        self.decoder = decoder   # 保存传入的解码器实例
    def forward(self, enc_X, dec_X, *args):
        """完整的编码+解码流程
        :param enc_X: 源序列，送入编码器
        :param dec_X: 目标序列，送入解码器
        :param args: 额外参数传给编码器
        :return: 解码器输出
        """
        # 第一步：源序列编码，得到编码结果
        enc_outputs = self.encoder(enc_X, *args)
        # 第二步：用编码器输出初始化解码器状态
        dec_state = self.decoder.init_state(enc_outputs, *args)
        # 第三步：解码器根据输入和状态做解码
        return self.decoder(dec_X, dec_state)
