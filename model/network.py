"""
CAPA-Net: Cross-Attention and Pyramid Aggregation Network
Main network architecture for medical image segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import BatchNorm2d, bn_mom
from .blocks import EfficientFusionBlock, Bottleneck, PRISM_Block
from .attention import CrossAttentionBlock
from .fusion import PagFM


class CAPA_Net(nn.Module):
    """
    CAPA-Net: Medical Image Segmentation Network
    
    Args:
        layers: Number of blocks per layer
        num_classes: Number of output classes
        planes: Base channel dimension
    """
    def __init__(self, layers=[2, 3, 4, 2], num_classes=1, planes=64):
        super().__init__()
        self.block = EfficientFusionBlock
        self.num_classes = num_classes

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, planes//2, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(planes//2),
            nn.ReLU(inplace=True),
        )

        self.relu = nn.ReLU(inplace=False)

        self.layer1 = self._make_layer(self.block, planes//2, planes, layers[0], stride=2)
        self.layer2 = self._make_layer(self.block, planes, planes * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(self.block, planes * 2, planes * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(self.block, planes * 4, planes * 8, layers[3], stride=2)
        self.layer5 = self._make_layer(Bottleneck, planes * 8, planes * 8, 1)

        self.layer1_ = self._make_layer(self.block, planes, 64, 2)
        self.layer2_ = self._make_layer(self.block, 72, 72, 2)
        self.layer3_ = self._make_layer(self.block, 80, 80, 2)
        self.layer4_ = self._make_layer(Bottleneck, 88, 96, 1)

        self.down1 = nn.Sequential(
            nn.Conv2d(64, planes * 2, 3, stride=2, padding=1, bias=False),
            BatchNorm2d(planes * 2),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(72, planes * 4, 3, stride=2, padding=1, bias=False),
            BatchNorm2d(planes * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(80, planes * 8, 3, stride=2, padding=1, bias=False),
            BatchNorm2d(planes * 8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=4, stride=4)
        )

        self.compression2 = nn.Sequential(
            nn.Conv2d(planes * 2, 8, 1, bias=False),
            BatchNorm2d(8),
            nn.ReLU(inplace=True)
        )
        self.compression3 = nn.Sequential(
            nn.Conv2d(planes * 4, 8, 1, bias=False),
            BatchNorm2d(8),
            nn.ReLU(inplace=True)
        )
        self.compression4 = nn.Sequential(
            nn.Conv2d(planes * 8, 8, 1, bias=False),
            BatchNorm2d(8),
            nn.ReLU(inplace=True)
        )

        self.spp = PRISM_Block(planes * 8, planes * 8)

        self.cross_attention = CrossAttentionBlock()
        self.pag_fusion = PagFM(x_in_channels=80, y_in_channels=32, mid_channels=64)

        self.pred_head = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1)
        )

        self._init_weights()

    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, 1, stride=stride, bias=False),
                BatchNorm2d(planes * block.expansion),
            )

        layers = [block(inplanes, planes, stride, downsample)]
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            no_relu = (i == blocks - 1)
            layers.append(block(inplanes, planes, no_relu=no_relu))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        input_h, input_w = x.shape[2:]
        h4, w4 = 64, 64

        x_first = self.conv1(x)
        
        x1 = self.layer1(x_first)
        x1_ = self.layer1_(x1)

        x2 = self.layer2(self.relu(x1))
        x2 += self.down1(self.relu(x1_))
        x1_ = torch.cat([x1_, F.interpolate(self.compression2(x2), size=(h4, w4), mode='bilinear')], dim=1)

        x2_ = self.layer2_(x1_)
        
        x3 = self.layer3(self.relu(x2))
        x3 += self.down2(self.relu(x2_))
        x2_ = torch.cat([x2_, F.interpolate(self.compression3(x3), size=(h4, w4), mode='bilinear')], dim=1)

        x3_ = self.layer3_(x2_)

        x_detail = self.pag_fusion(x3_, x_first)

        x4 = self.layer4(self.relu(x3))
        x4 += self.down3(self.relu(x3_))
        x3_ = torch.cat([x3_, F.interpolate(self.compression4(x4), size=(h4, w4), mode='bilinear')], dim=1)

        x4_ = self.layer4_(self.relu(x3_))
        
        x5 = self.layer5(self.relu(x4))
        x6 = self.spp(x5)

        x7 = self.cross_attention(x4_, x6)
        
        combined = x7 + x_detail
        
        out = self.pred_head(combined)
        out = F.interpolate(out, size=(input_h, input_w), mode='bilinear', align_corners=False)
        
        return out


if __name__ == '__main__':
    model = CAPA_Net([6, 6, 6, 6], num_classes=1, planes=64)
    dummy = torch.randn(1, 3, 256, 256)
    model.eval()
    with torch.no_grad():
        output = model(dummy)
    print("Model output shape:", output.shape)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params / 1e6:.2f}M")
