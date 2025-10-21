"""
Feature Fusion Modules
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PagFM(nn.Module):
    """
    Pixel-wise Adaptive Guided Fusion Module
    
    Args:
        x_in_channels: First input channels
        y_in_channels: Second input channels
        mid_channels: Intermediate channels
        after_relu: Apply ReLU before fusion
        with_channel: Use channel-wise fusion
        BatchNorm: Batch normalization type
    """
    def __init__(self, x_in_channels, y_in_channels, mid_channels, 
                 after_relu=False, with_channel=False, BatchNorm=nn.BatchNorm2d):
        super(PagFM, self).__init__()
        self.after_relu = after_relu
        self.with_channel = with_channel

        self.f_x = nn.Sequential(
            nn.Conv2d(x_in_channels, mid_channels, kernel_size=1, bias=False),
            BatchNorm(mid_channels)
        )
        self.f_y = nn.Sequential(
            nn.Conv2d(y_in_channels, mid_channels, kernel_size=1, bias=False),
            BatchNorm(mid_channels)
        )
        self.f_yc = nn.Sequential(
            nn.Conv2d(y_in_channels, x_in_channels, kernel_size=1, bias=False),
            BatchNorm(x_in_channels)
        )
        
        self.extra_conv = nn.Sequential(
            nn.Conv2d(x_in_channels, 128, kernel_size=3, padding=1, bias=False),
            BatchNorm(128),
            nn.ReLU(inplace=True)
        )

        if after_relu:
            self.relu = nn.ReLU(inplace=True)

    def forward(self, x, y):
        input_size = x.size()

        if self.after_relu:
            y = self.relu(y)
            x = self.relu(x)

        y_q = self.f_y(y)
        y_q = F.interpolate(y_q, size=input_size[2:], mode='bilinear', align_corners=False)

        x_k = self.f_x(x)

        sim_map = torch.sigmoid(torch.sum(x_k * y_q, dim=1).unsqueeze(1))

        y = self.f_yc(y)
        y = F.interpolate(y, size=input_size[2:], mode='bilinear', align_corners=False)

        x = (1 - sim_map) * x + sim_map * y
        
        x = self.extra_conv(x)

        return x
