import torch
from d2l import torch as d2l
#@save
def show_heatmaps(matrices, xlabel, ylabel, titles=None, figsize=(2.5, 2.5),
                  cmap='Reds'):
    """显示矩阵热图"""
    d2l.use_svg_display()
    num_rows, num_cols = matrices.shape[0], matrices.shape[1]
    fig, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize,
                                 sharex=True, sharey=True, squeeze=False)
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            pcm = ax.imshow(matrix.detach().numpy(), cmap=cmap)
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles:
                ax.set_title(titles[j])
    fig.colorbar(pcm, ax=axes, shrink=0.6);
attention_weights = torch.eye(10).reshape((1, 1, 10, 10))
show_heatmaps(attention_weights, xlabel='Keys', ylabel='Queries')


import torch
from d2l import torch as d2l
#@save
def show_heatmaps(matrices, xlabel, ylabel, titles=None, figsize=(2.5, 2.5),
                  cmap='Reds'):
    """
    显示一组注意力权重矩阵的热图
    matrices: 形状为 (行数, 列数, 矩阵高, 矩阵宽) 的张量，批量排布多个权重矩阵
    xlabel:   x轴标签（一般是 Keys）
    ylabel:   y轴标签（一般是 Queries）
    titles:   每一列子图的标题列表
    figsize:  整张画布大小
    cmap:     配色方案
    """
    d2l.use_svg_display()  # 使用 svg 矢量图渲染，图片更清晰
    # 拿到要绘制的热图网格行列数量
    num_rows, num_cols = matrices.shape[0], matrices.shape[1]
    # 创建子图网格，squeeze=False 保证始终是二维数组，方便循环
    fig, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize,
                                 sharex=True, sharey=True, squeeze=False)
    # 遍历每一行子图、对应的权重矩阵行
    for i, (row_axes, row_matrices) in enumerate(zip(axes, matrices)):
        # 遍历该行里每一个子图和对应的权重矩阵
        for j, (ax, matrix) in enumerate(zip(row_axes, row_matrices)):
            # detach 脱离计算图，转 numpy 给 imshow 绘图
            pcm = ax.imshow(matrix.detach().numpy(), cmap=cmap)
            # 只有最后一行子图设置 x 轴标签，避免重复
            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            # 只有第一列子图设置 y 轴标签，避免重复
            if j == 0:
                ax.set_ylabel(ylabel)
            # 如果传入标题列表，给当前子图设置标题
            if titles:
                ax.set_title(titles[j])
    # 添加颜色条，关联所有子图，shrink 缩小一点防止挤在一起
    fig.colorbar(pcm, ax=axes, shrink=0.6);
# 构造单位矩阵：query 和 key 相等时注意力权重为 1，其余为 0
# reshape 变成 (1, 1, 10, 10)：1行1列个 10×10 的注意力矩阵
attention_weights = torch.eye(10).reshape((1, 1, 10, 10))
# 绘制热图，x 轴是键 Keys，y 轴是查询 Queries
show_heatmaps(attention_weights, xlabel='Keys', ylabel='Queries')
