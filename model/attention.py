"""
Attention Mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CrossAttentionBlock(nn.Module):
    """
    Cross Attention Block
    
    Args:
        fine_dim: Fine-grained feature channels
        coarse_dim: Coarse feature channels
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        fine_hw: Fine feature spatial size
        coarse_hw: Coarse feature spatial size
        dropout: Dropout rate
    """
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
