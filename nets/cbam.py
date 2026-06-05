import torch
import torch.nn as nn
import pdb
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
class CBAMLayer(nn.Module):

    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super(CBAMLayer, self).__init__()
        # channel attention 压缩H,W为1
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # shared MLP
        self.mlp = nn.Sequential(
            # Conv2d比Linear方便操作
            # nn.Linear(channel, channel // reduction, bias=False)
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            # inplace=True直接替换，节省内存
            nn.ReLU(inplace=True),
            # nn.Linear(channel // reduction, channel,bias=False)
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        # spatial attention
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        # pdb.set_trace()
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x = spatial_out * x
        return x


# # 创建CBAM模型
# channel = 64
# cbam_layer = CBAMLayer(channel)
#
# # 创建一张大小为 (1, channel, H, W) 的随机输入图像
# x = torch.randn(1, channel, 32, 32)
#
# # 使用CBAM模块处理输入
# output = cbam_layer(x)
#
# # 打印输入和输出的特征热力图
# def plot_heatmap(feature_map, title):
#     plt.figure(figsize=(6, 6))
#     sns.heatmap(np.sum(feature_map.squeeze().cpu().detach().numpy(), axis=0), cmap="viridis", cbar=False)
#     plt.title(title)
#     plt.show()
#
# plot_heatmap(x, "Input Feature Map")
# plot_heatmap(output, "Output Feature Map")