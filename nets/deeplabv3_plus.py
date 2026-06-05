# from typing_extensions import Self
import pdb
from unittest import result
import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.EMO import EMO_6M
from nets.xception import xception
from nets.mobilenetv2 import mobilenetv2
from nets.cbam import CBAMLayer
from nets.S3_DSConv import DSConv

import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class SCConv(nn.Module):
    def __init__(self, channels, pooling_r, norm_layer):
        super(SCConv, self).__init__()
        self.k2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=pooling_r, stride=pooling_r),
            nn.Conv2d(channels, 256, kernel_size=1, stride=1, padding=0, bias=False),  # 调整输出通道数为256
            norm_layer(256),
        )
        self.k3 = nn.Sequential(
            nn.Conv2d(channels, 256, kernel_size=3, stride=1, padding=1, bias=False),  # 调整输出通道数为256
            norm_layer(256),
        )
        self.k4 = nn.Sequential(
            nn.Conv2d(channels, 256, kernel_size=3, stride=1, padding=1, bias=False),  # 调整输出通道数为256
            norm_layer(256),
        )

    def forward(self, x):
        identity = x.float()

        out = torch.sigmoid(torch.add(identity, F.interpolate(self.k2(x), identity.size()[2:])))
        out = torch.mul(self.k3(x), out)
        out = self.k4(out)

        return out


class MobileNetV2(nn.Module):
    def get_channels(self):
        return 320
    def __init__(self, downsample_factor=8, pretrained=True):
        super(MobileNetV2, self).__init__()
        from functools import partial

        model = mobilenetv2(pretrained)
        self.features = model.features[:-1]

        self.total_idx = len(self.features)
        self.down_idx = [2, 4, 7, 14]

        if downsample_factor == 8:
            for i in range(self.down_idx[-2], self.down_idx[-1]):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=4)
                )
        elif downsample_factor == 16:
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )

    def _nostride_dilate(self, m, dilate):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            if m.stride == (2, 2):
                m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate // 2, dilate // 2)
                    m.padding = (dilate // 2, dilate // 2)
            else:
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate, dilate)
                    m.padding = (dilate, dilate)

    def forward(self, x):
        # pdb.set_trace()
        low_level_features = self.features[:4](x)
        x = self.features[4:](low_level_features)
        return low_level_features, x

    # -----------------------------------------#


#   ASPP特征提取模块
#   利用不同膨胀率的膨胀卷积进行特征提取
# -----------------------------------------#
class ASPP(nn.Module):
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):
        super(ASPP, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=6 * rate, dilation=6 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=12 * rate, dilation=12 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=18 * rate, dilation=18 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch5_conv = nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True)
        self.branch5_bn = nn.BatchNorm2d(dim_out, momentum=bn_mom)
        self.branch5_relu = nn.ReLU(inplace=True)

        self.conv_cat = nn.Sequential(
            nn.Conv2d(dim_out * 5, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # pdb.set_trace()
        [b, c, row, col] = x.size()
        # -----------------------------------------#
        #   一共五个分支
        # -----------------------------------------#
        conv1x1 = self.branch1(x)
        conv3x3_1 = self.branch2(x)
        conv3x3_2 = self.branch3(x)
        conv3x3_3 = self.branch4(x)
        # -----------------------------------------#
        #   第五个分支，全局平均池化+卷积
        # -----------------------------------------#
        global_feature = torch.mean(x, 2, True)
        global_feature = torch.mean(global_feature, 3, True)
        global_feature = self.branch5_conv(global_feature)
        global_feature = self.branch5_bn(global_feature)
        global_feature = self.branch5_relu(global_feature)
        global_feature = F.interpolate(global_feature, (row, col), None, 'bilinear', True)


        # -----------------------------------------#
        #   将五个分支的内容堆叠起来
        #   然后1x1卷积整合特征。
        # -----------------------------------------#
        feature_cat = torch.cat([conv1x1, conv3x3_1, conv3x3_2, conv3x3_3, global_feature], dim=1)
        # self.branch5_bn.eval()
        # with torch.no_grad():
        #     result = self.conv_cat(feature_cat)
        result = self.conv_cat(feature_cat)

        return result

# # 创建ASPP模型
# dim_in = 64
# dim_out = 128
# rate = 2
# aspp_layer = ASPP(dim_in, dim_out, rate)
#
# # 创建一张大小为 (1, dim_in, H, W) 的随机输入图像
# x = torch.randn(1, dim_in, 32, 32)
#
# # 使用ASPP模块处理输入
# output = aspp_layer(x)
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


class DeepLab(nn.Module):

    def __init__(self, num_classes, backbone="mobilenet", pretrained=True, downsample_factor=8):
        super(DeepLab, self).__init__()
        if backbone == "xception":
            # ----------------------------------#
            #   获得两个特征层
            #   浅层特征    [128,128,256]
            #   主干部分    [30,30,2048]
            # ----------------------------------#
            self.backbone = xception(downsample_factor=downsample_factor, pretrained=pretrained)
            in_channels = 2048
            low_level_channels = 256
        elif backbone == "mobilenet":
            # ----------------------------------#
            #   获得两个特征层
            #   浅层特征    [128,128,24]
            #   主干部分    [30,30,320]
            # ----------------------------------#
            self.backbone = MobileNetV2(downsample_factor=downsample_factor, pretrained=pretrained)

            in_channels = 320
            low_level_channels = 24
        elif backbone == "emo":
            # ----------------------------------#
            #   获得两个特征层
            #   浅层特征    [128,128,24]
            #   主干部分    [30,30,320]
            # ----------------------------------#
            self.backbone = EMO_6M('nets/EMO_6M/net.pth')

            # in_channels = 320
            self.backbone.get_channels()
            low_level_channels = 24

        # elif backbone == "eff":
        #     # ----------------------------------#
        #     #   获得两个特征层
        #     #   浅层特征    [128,128,24]
        #     #   主干部分    [30,30,320]
        #     # ----------------------------------#
        #     self.backbone = efficientvit_backbone_l2()
        #
        #     in_channels = 320
        #     low_level_channels = 24
        else:
            raise ValueError('Unsupported backbone - `{}`, Use mobilenet, xception.'.format(backbone))

        # -----------------------------------------#
        #   ASPP特征提取模块
        #   利用不同膨胀率的膨胀卷积进行特征提取
        # -----------------------------------------#
        # self.dsc_conv = DSConv(in_ch, out_ch, kernel_size, extend_scope, morph, if_offset, device)
        # 创建 DSConv 模块
        self.dsconv = DSConv(in_ch=256, out_channels=256, kernel_size=3, extend_scope=1, morph=0, if_offset=True,
                             device='cuda')
        self.scconv = SCConv(channels=256, pooling_r=4, norm_layer=nn.BatchNorm2d)
        self.aspp = ASPP(dim_in=in_channels, dim_out=256, rate=8 // downsample_factor)
        self.cbam = CBAMLayer(in_channels)

        # ----------------------------------#
        #   浅层特征边
        # ----------------------------------#
        self.shortcut_conv = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        self.cat_conv = nn.Sequential(
            nn.Conv2d(48 + 256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Conv2d(256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Dropout(0.1),
        )
        # self.cat_conv1 = nn.Sequential(
        #     nn.Conv2d(320+256, 256, 3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(0.5),

        #     nn.Conv2d(256, 256, 3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),

        #     nn.Dropout(0.1),
        # )
        self.cls_conv = nn.Conv2d(256, num_classes, 1, stride=1)
        # self.sp = nn.PixelShuffle(4)
        # self.pixelshuconv = nn.Sequential(
        #     nn.Conv2d(256, num_classes*16, 1, stride=1),
        #     nn.BatchNorm2d(num_classes*16),
        #     nn.PixelShuffle(4),
        #     nn.ReLU(inplace=True),
        # )

    def forward(self, x):
        # pdb.set_trace()
        H, W = x.size(2), x.size(3)

        # -----------------------------------------#
        #   获得两个特征层
        #   low_level_features: 浅层特征-进行卷积处理
        #   x : 主干部分-利用ASPP结构进行加强特征提取
        # -----------------------------------------#
        low_level_features, x = self.backbone(x)



        x = self.cbam(x)


        x = self.aspp(x)

        x = self.dsconv(x)
        # x = self.scconv(x)


        # x = self.cat_conv1(torch.cat((x1,x2),dim=1))
        low_level_features = self.shortcut_conv(low_level_features)
        # low_level_features = self.cbam_low(low_level_features)

        # -----------------------------------------#
        #   将加强特征边上采样
        #   与浅层特征堆叠后利用卷积进行特征提取
        # -----------------------------------------#
        x = F.interpolate(x, size=(low_level_features.size(2), low_level_features.size(3)), mode='bilinear',
                          align_corners=True)
        x = self.cat_conv(torch.cat((x, low_level_features), dim=1))

        x = self.cls_conv(x)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)

        # x = self.pixelshuconv(x)

        return x

