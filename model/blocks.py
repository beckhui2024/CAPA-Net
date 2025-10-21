"""
Residual Blocks and Multi-scale Modules
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import BatchNorm2d, bn_mom


class EfficientFusionBlock(nn.Module):
    """
    Efficient Fusion Block
    
    Args:
        inplanes: Input channels
        planes: Output channels
        stride: Convolution stride
        downsample: Downsample layer
        no_relu: Skip final ReLU if True
    """
    expansion = 1
    
    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False):
        super().__init__()
        
        self.depthwise = nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=stride, 
                                  padding=1, groups=inplanes, bias=False)
        self.pointwise = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        
        self.dilated_conv = nn.Conv2d(planes, planes, kernel_size=3, padding=2, 
                                     dilation=2, bias=False)
        self.bn2 = BatchNorm2d(planes, momentum=bn_mom)
        
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(planes, planes // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes // 8, planes, 1),
            nn.Sigmoid()
        )
        
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)
        self.no_relu = no_relu
    
    def forward(self, x):
        residual = x
        
        out = self.pointwise(self.depthwise(x))
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.bn2(self.dilated_conv(out))
        
        att_weights = self.attention(out)
        out = out * att_weights
        
        if self.downsample is not None:
            residual = self.downsample(x)
        
        out += residual
        return out if self.no_relu else self.relu(out)


class Bottleneck(nn.Module):
    """
    Bottleneck Block
    
    Args:
        inplanes: Input channels
        planes: Intermediate channels
        stride: Convolution stride
        downsample: Downsample layer
        no_relu: Skip final ReLU if True
    """
    expansion = 1
    
    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=True):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = BatchNorm2d(planes, momentum=bn_mom)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = BatchNorm2d(planes * self.expansion, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.no_relu = no_relu

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return out if self.no_relu else self.relu(out)


class PRISM_Block(nn.Module):
    """
    Pyramid Receptive field Integration and Scale Modeling Block
    
    Args:
        in_channels: Input channels
        out_channels: Output channels
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.branch0 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * 4, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        self.relu = nn.ReLU(inplace=True)

        branch_channels = max(16, in_channels // 2)

        self.scale0 = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False)
        )
        self.scale1 = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False)
        )
        self.scale2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=4, stride=4, padding=0),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False)
        )
        self.scale3 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False)
        )

        self.compression = nn.Sequential(
            nn.BatchNorm2d(branch_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_channels * 4, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x):
        B, C, H, W = x.size()
        
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        out1 = torch.cat((x0, x1, x2, x3), dim=1)
        out1 = self.fusion(out1)

        x0_ = self.scale0(x)
        x1_ = F.interpolate(self.scale1(x), size=(H, W), mode='bilinear', align_corners=False)
        x2_ = F.interpolate(self.scale2(x), size=(H, W), mode='bilinear', align_corners=False)
        x3_ = F.interpolate(self.scale3(x), size=(H, W), mode='bilinear', align_corners=False)

        out2 = torch.cat([x0_, x1_, x2_, x3_], dim=1)
        out2 = self.compression(out2)

        out = out1 + out2
        return self.relu(out)
