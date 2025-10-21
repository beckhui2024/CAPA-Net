import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange  # 注意：CrossAttentionBlock 用到

# 尝试导入工具函数（如需自定义 utils）
try:
    from bk_v6_1_bata3_utils import *
except ImportError:
    from models.bk_v6_1_bata3_utils import *

BatchNorm2d = nn.SyncBatchNorm
bn_mom = 0.1

def conv3x3(in_planes, out_planes, stride=1):
    """3x3 卷积 + padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

# ===================== 残差结构 =====================
class EfficientFusionBlock(nn.Module):
    """
    高效融合块 (Efficient Fusion Block, EFB)
    轻量级版本的创新残差块
    """
    expansion = 1
    
    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False):
        super().__init__()
        
        # 深度可分离卷积 + 多尺度
        self.depthwise = nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=stride, 
                                  padding=1, groups=inplanes, bias=False)
        self.pointwise = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        
        # 扩张卷积分支
        self.dilated_conv = nn.Conv2d(planes, planes, kernel_size=3, padding=2, 
                                     dilation=2, bias=False)
        self.bn2 = BatchNorm2d(planes, momentum=bn_mom)
        
        # 轻量级注意力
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
        
        # 深度可分离卷积
        out = self.pointwise(self.depthwise(x))
        out = self.bn1(out)
        out = self.relu(out)
        
        # 扩张卷积
        out = self.bn2(self.dilated_conv(out))
        
        # 注意力机制
        att_weights = self.attention(out)
        out = out * att_weights
        
        if self.downsample is not None:
            residual = self.downsample(x)
        
        out += residual
        return out if self.no_relu else self.relu(out)

class Bottleneck(nn.Module):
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

# ===================== PRISM_Block 模块 =====================

class PRISM_Block(nn.Module):
    """
    PRISM_Block: 金字塔感受野集成与尺度建模模块
    (Pyramid Receptive field Integration and Scale Modeling Block)
    
    该模块通过双路径设计实现多尺度特征提取和融合：
    1. 膨胀卷积路径：使用不同膨胀率的卷积捕获多尺度上下文信息
    2. 金字塔池化路径：通过多尺度池化操作获得全局和局部特征
    
    Args:
        in_channels (int): 输入特征图的通道数
        out_channels (int): 输出特征图的通道数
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
            nn.Conv2d(out_channels * 4, out_channels, kernel_size=1, bias=False),  # 修正：输入通道数应该是4倍
            nn.BatchNorm2d(out_channels),
        )

        self.relu = nn.ReLU(inplace=True)

        branch_channels = max(16, in_channels // 2)

        # 各种尺度的池化分支
        self.scale0 = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False)
        )
        self.scale1 = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2, padding=0),  # 输出 4×4
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False)
        )
        self.scale2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=4, stride=4, padding=0),  # 输出 2×2
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False)
        )
        self.scale3 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 输出 1×1
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False)
        )

        # 输出压缩
        self.compression = nn.Sequential(
            nn.BatchNorm2d(branch_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_channels * 4, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x):
        # 获取输入特征图的尺寸
        B, C, H, W = x.size()
        
        # 第一个分支：不同膨胀率的卷积
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        out1 = torch.cat((x0, x1, x2, x3), dim=1)
        out1 = self.fusion(out1)  # 修正：变量名错误

        # 第二个分支：多尺度池化
        x0_ = self.scale0(x)
        x1_ = F.interpolate(self.scale1(x), size=(H, W), mode='bilinear', align_corners=False)
        x2_ = F.interpolate(self.scale2(x), size=(H, W), mode='bilinear', align_corners=False)
        x3_ = F.interpolate(self.scale3(x), size=(H, W), mode='bilinear', align_corners=False)

        out2 = torch.cat([x0_, x1_, x2_, x3_], dim=1)
        out2 = self.compression(out2)  # 修正：变量名错误

        out = out1 + out2  # 残差连接
        return self.relu(out)

# ===================== Cross Attention Block =====================
class CrossAttentionBlock(nn.Module):
    def __init__(self, fine_dim=96, coarse_dim=512, embed_dim=128, num_heads=4,
                 fine_hw=(64, 64), coarse_hw=(8, 8), dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.seq_len_fine = fine_hw[0] * fine_hw[1] + 1
        self.seq_len_coarse = coarse_hw[0] * coarse_hw[1] + 1

        self.q_proj = nn.Linear(fine_dim, embed_dim)
        self.k_proj = nn.Linear(coarse_dim, embed_dim)
        self.v_proj = nn.Linear(coarse_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.fine_pos_embed = nn.Parameter(torch.randn(1, self.seq_len_fine, fine_dim))
        self.coarse_pos_embed = nn.Parameter(torch.randn(1, self.seq_len_coarse, coarse_dim))

    def forward(self, x4_, x6):
        B, _, Hf, Wf = x4_.shape
        fine_seq = rearrange(x4_, 'b c h w -> b (h w) c')
        coarse_seq = rearrange(x6, 'b c h w -> b (h w) c')
        cls_fine = torch.zeros(B, 1, fine_seq.shape[-1], device=x4_.device)
        cls_coarse = torch.zeros(B, 1, coarse_seq.shape[-1], device=x6.device)
        fine_input = torch.cat([cls_fine, fine_seq], dim=1) + self.fine_pos_embed
        coarse_input = torch.cat([cls_coarse, coarse_seq], dim=1) + self.coarse_pos_embed

        q = self.q_proj(fine_input)
        k = self.k_proj(coarse_input)
        v = self.v_proj(coarse_input)

        q = q.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, -1, self.num_heads * self.head_dim)
        out = self.out_proj(out)
        out = out[:, 1:, :].transpose(1, 2).reshape(B, -1, Hf, Wf)
        return out

# 首先导入PagFM类
class PagFM(nn.Module):
    def __init__(self, x_in_channels, y_in_channels, mid_channels, after_relu=False, with_channel=False, BatchNorm=nn.BatchNorm2d):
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
        self.f_yc = nn.Sequential(  # 降维用于后续融合
            nn.Conv2d(y_in_channels, x_in_channels, kernel_size=1, bias=False),
            BatchNorm(x_in_channels)
        )
        
        # 添加额外的卷积、BN和激活层，将通道数调整为30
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

        y = self.f_yc(y)  # 调整 y 的通道数为 x 一致
        y = F.interpolate(y, size=input_size[2:], mode='bilinear', align_corners=False)

        x = (1 - sim_map) * x + sim_map * y
        
        # 使用额外的层将通道数调整为30
        x = self.extra_conv(x)

        return x


# ===================== 主干网络结构 =====================
class bk_v6_1_beta3_5(nn.Module):
    def __init__(self, layers=[2, 3, 4, 2], num_classes=1, planes=64):
        super().__init__()
        self.block = EfficientFusionBlock
        self.num_classes = num_classes

        # Stem 层：两次 stride=2 的卷积 => 下采样 2 倍
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, planes//2, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(planes//2),  # 修改为planes//2以匹配卷积输出
            nn.ReLU(inplace=True),
        )

        self.relu = nn.ReLU(inplace=False)

        # ========== 编码器 ==========
        # 低分辨率主干
        self.layer1 = self._make_layer(self.block, planes//2, planes, layers[0], stride=2)
        self.layer2 = self._make_layer(self.block, planes, planes * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(self.block, planes * 2, planes * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(self.block, planes * 4, planes * 8, layers[3], stride=2)
        self.layer5 = self._make_layer(Bottleneck, planes * 8, planes * 8, 1)

        # 高分辨率分支
        self.layer1_ = self._make_layer(self.block, planes, 64, 2)
        self.layer2_ = self._make_layer(self.block, 72, 72, 2)
        self.layer3_ = self._make_layer(self.block, 80, 80, 2)
        self.layer4_ = self._make_layer(Bottleneck, 88, 96, 1)

        # 下采样 + 通道压缩模块（用于融合）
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

        # DAPPM：深层增强模块
        self.spp = PRISM_Block(planes * 8, planes * 8)

        # 交叉注意力融合模块（初始化默认参数）
        self.cross_attention = CrossAttentionBlock()

        # 添加PagFM模块用于融合第一次卷积的x和x2_
        self.pag_fusion = PagFM(x_in_channels = 80, y_in_channels = 32, mid_channels = 64)

        # 输出层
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

        # 第一次卷积
        x_first = self.conv1(x)        # B, 32, H/2, W/2
        
        # 现有的前向传播过程...
        x1 = self.layer1(x_first)      # 低分辨率
        x1_ = self.layer1_(x1)   # 高分辨率

        x2 = self.layer2(self.relu(x1))
        x2 += self.down1(self.relu(x1_))
        x1_ = torch.cat([x1_, F.interpolate(self.compression2(x2), size=(h4, w4), mode='bilinear')], dim=1)

        x2_ = self.layer2_(x1_)
        
        
        
        # 继续现有的前向传播过程
        x3 = self.layer3(self.relu(x2))
        x3 += self.down2(self.relu(x2_))
        x2_ = torch.cat([x2_, F.interpolate(self.compression3(x3), size=(h4, w4), mode='bilinear')], dim=1)


        x3_ = self.layer3_(x2_)

        # 使用PagFM融合x_first和x2_
        x_detail = self.pag_fusion(x3_, x_first)  # [B, 80, H/4, W/4]


        x4 = self.layer4(self.relu(x3))
        x4 += self.down3(self.relu(x3_))
        x3_ = torch.cat([x3_, F.interpolate(self.compression4(x4), size=(h4, w4), mode='bilinear')], dim=1)

        x4_ = self.layer4_(self.relu(x3_))
        x5 = self.layer5(self.relu(x4))
        x6 = self.spp(x5)

        x7 = self.cross_attention(x4_, x6)
        

        combined = x7+x_detail  # x7: [B,128,64,64], x_detail: [B,128,64,64]
        
        # 上采样到原始分辨率并通过预测头
        out = self.pred_head(combined)
        out = F.interpolate(out, size=(input_h, input_w), mode='bilinear', align_corners=False)
        
        return out


# ===================== 测试入口 =====================
if __name__ == '__main__':
    # model = bk_v6_1_beta2([2, 3, 4, 2], num_classes=1, planes=64)
    model = bk_v6_1_beta3_5([6,6, 6, 6], num_classes=1, planes=64)
    dummy = torch.randn(1, 3, 256, 256)
    model.eval()
    with torch.no_grad():
        output = model(dummy)
    print("模型输出尺寸:", output.shape)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params / 1e6:.2f}M")