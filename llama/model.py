# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import fairscale.nn.model_parallel.initialize as fs_init
import torch
import torch.nn.functional as F
from fairscale.nn.model_parallel.layers import (
    ColumnParallelLinear,
    ParallelEmbedding,
    RowParallelLinear,
)
from torch import nn


@dataclass
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32
    # 多头注意力机制中的头数量
    n_heads: int = 32
    # KV 注意力头的数量，默认值 None 表示使用与 n_heads 相同的值
    # 当设置为小于 n_heads 的值时，可以减少计算量同时保持模型性能
    n_kv_heads: Optional[int] = None
    vocab_size: int = -1  # defined later by tokenizer
    # 确保 SwiGLU 隐藏层大小是 256 的倍数
    multiple_of: int = 256  # make SwiGLU hidden layer size multiple of large power of 2
    # - 前馈网络(FFN)隐藏层维度的乘数因子
    # - 默认 None 表示使用标准的 4 倍 dim 值
    ffn_dim_multiplier: Optional[float] = None
    # 归一化层(RMSNorm)中的极小值，防止除零错误
    norm_eps: float = 1e-5

    max_batch_size: int = 32
    max_seq_len: int = 2048


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps # ε
        # 这个参数允许模型为不同特征维度学习不同的缩放比例
        self.weight = nn.Parameter(torch.ones(dim)) #可学习参数γ

    def _norm(self, x):
        # RMSNorm的核心计算逻辑
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    # x.shape: [bsz, seqlen, dim]
    def forward(self, x):
        # output.shape: [bsz, seqlen, dim]
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

# 该函数预计算所有位置和维度的旋转角度，并将其表示为复数形式
# 输入参数:
# - dim: 每个注意力头的嵌入维度，通常为 model_dim // num_heads
# - end: 需要预计算的最大序列长度，通常设置为 max_seq_len * 2 以支持更长序列
# - theta: 旋转位置编码的缩放参数，控制不同维度的衰减速率，默认值为 10000.0
# 返回值:
# - freqs_cis: 预计算的复数旋转角度张量，形状为 (end, dim//2)
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0): 
    # arange生成[0,2,4...]
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    # t = [0,....end-1]
    t = torch.arange(end, device=freqs.device)  # type: ignore
    # t为列向量 freqs为行向量做外积
    # 计算词向量元素两两分组以后，每组元素对应的旋转角度
    # freqs.shape [end,dim//2]
    freqs = torch.outer(t, freqs).float()  # type: ignore
    # 生成复数向量
    # torch.polar(abs,angle) -> abs*cos(angle) + abs*sin(angle)*j
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    # freqs_cis.shape   [end,dim//2]
    return freqs_cis

# x: [bsz, seqlen, self.n_local_heads, self.head_dim//2]
# freqs_cis: [seqlen, self.head_dim//2]
def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    # ndim为x的维度数 ,此时应该为4
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    # 使用列表推导式构造目标形状
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    # (1,seqlen,1,self.head_dim//2)
    return freqs_cis.view(*shape)

def apply_rotary_emb(
    xq: torch.Tensor,  # [bsz, seqlen, self.n_local_heads, self.head_dim]
    xk: torch.Tensor,  # [bsz, seqlen, self.n_local_kv_heads, self.head_dim]
    freqs_cis: torch.Tensor,  # [seqlen, self.head_dim//2]
) -> Tuple[torch.Tensor, torch.Tensor]:
    # *xq.shape[:-1]：保留 xq 除最后一个维度外的所有维度（例如，原形状 (B, H, T, D) 中，shape[:-1] 是 (B, H, T)，* 用于解包为多个维度参数）
    # xq.shape = [bsz, seqlen, self.n_local_heads, self.head_dim]
    # -> [bsz, seqlen, self.n_local_heads, self.head_dim//2 , 2]
    # view_as_complex要求输入张量的最后一个维度必须为 2（分别对应实部和虚部）
    # -> [bsz, seqlen, self.n_local_heads, self.head_dim//2]
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    
    # freqs_cis.shape = (1,seqlen,1,self.head_dim//2)
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    
    # [bsz, seqlen, self.n_local_heads, self.head_dim//2] * [1,seqlen,1,self.head_dim//2]
    # torch.view_as_real用于将复数再转换回实数向量, 再经过flatten展平第4个维度 
    # [bsz, seqlen, self.n_local_heads, self.head_dim//2,2 ] ->[bsz, seqlen, self.n_local_heads, self.head_dim]
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)

# x: (bs, start_pos + seqlen, n_local_kv_heads, head_dim)
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # 等效操作
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    # 根据n_rep，拓展KV
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    # [bs, slen, n_kv_heads, head_dim] → [bs, slen, n_kv_heads, 1, head_dim]
    # -> [bs, slen, n_kv_heads, n_rep, head_dim]
    # -> [bs, slen, n_kv_heads * n_rep, head_dim]
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )

# 重中之重
class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        # 初看代码可以先不考虑并行化，model_parallel_size 假设为1
        super().__init__()
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        model_parallel_size = fs_init.get_model_parallel_world_size()
        # 当前设备上的查询头数量
        self.n_local_heads = args.n_heads // model_parallel_size  #Q的头数
        # 当前设备上的键值头数量
        self.n_local_kv_heads = self.n_kv_heads // model_parallel_size #KV的头数
        # 每个KV头需要复制的次数，用于实现GQA(通过repeat_kv)
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = ColumnParallelLinear(
            args.dim,
            args.n_heads * self.head_dim, # Q的头数* head_dim
            bias=False,
            gather_output=False,
            init_method=lambda x: x,
        )
        self.wk = ColumnParallelLinear(
            args.dim,
            self.n_kv_heads * self.head_dim, # K的头数* head_dim
            bias=False,
            gather_output=False,
            init_method=lambda x: x,
        )
        self.wv = ColumnParallelLinear(
            args.dim,
            self.n_kv_heads * self.head_dim, # V的头数* head_dim
            bias=False,
            gather_output=False,
            init_method=lambda x: x,
        )
        # 权重按行拆分到多个设备（每个设备持有部分行）
        self.wo = RowParallelLinear(
            args.n_heads * self.head_dim,
            args.dim,
            bias=False,
            # 输入若已并行拆分（input_is_parallel=True），则每个设备用本地输入 × 本地权重计算部分输出。
            input_is_parallel=True,
            init_method=lambda x: x,
        )
        # 初始化键缓存cache_k,用于存储之前计算的K值
        self.cache_k = torch.zeros(
            (
                args.max_batch_size,
                args.max_seq_len,
                self.n_local_kv_heads, #KV的头数
                self.head_dim,
            )
        ).cuda()
        self.cache_v = torch.zeros(
            (
                args.max_batch_size,
                args.max_seq_len,
                self.n_local_kv_heads, #KV的头数
                self.head_dim,
            )
        ).cuda()

    def forward(
        self,
        x: torch.Tensor,  # [bsz, seqlen, dim]
        start_pos: int,
        freqs_cis: torch.Tensor,  # [seqlen, head_dim//2]
        mask: Optional[torch.Tensor],  # [seqlen, start_pos+seqlen]
    ):
        bsz, seqlen, _ = x.shape
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        
        # 将Q、K、V重塑为多头形式
        xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis) #嵌入RoPE位置编码
        # 设备转换,处理可能的设备迁移情况
        self.cache_k = self.cache_k.to(xq)
        self.cache_v = self.cache_v.to(xq)
        
        # 按此时序列的句子长度把kv添加到cache中
        # 初始在prompt阶段seqlen>=1, 后续生成过程中seqlen==1
        self.cache_k[:bsz, start_pos : start_pos + seqlen] = xk
        self.cache_v[:bsz, start_pos : start_pos + seqlen] = xv
        
        # 从缓存中获取完整的K、V序列，包括历史KV值和当前计算的KV值
        keys = self.cache_k[:bsz, : start_pos + seqlen]
        values = self.cache_v[:bsz, : start_pos + seqlen]

        # repeat k/v heads if n_kv_heads < n_heads
        keys = repeat_kv(keys, self.n_rep)  # (bs, start_pos + seqlen, n_local_heads, head_dim)
        values = repeat_kv(values, self.n_rep)  # (bs, start_pos + seqlen, n_local_heads, head_dim)

        xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        keys = keys.transpose(1, 2)  # (bs, n_local_heads, start_pos + seqlen, head_dim)
        values = values.transpose(1, 2)
        #计算q*k  (bs, n_local_heads, seqlen, start_pos + seqlen)
        scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        # 当seqlen == 1时，mask为None，不进行mask操作，重点！
        if mask is not None:
            #加入mask，使得前面的token在于后面的token计算attention时得分为0，mask掉
            scores = scores + mask  # (bs, n_local_heads, seqlen, start_pos + seqlen)
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        output = torch.matmul(scores, values)  # (bs, n_local_heads, seqlen, head_dim) 
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        # output.shape: (bs, seqlen, n_local_heads * head_dim)
        return self.wo(output)


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        # 用于确保隐藏层维度是其整数倍，优化GPU计算效率
        multiple_of: int,
        # 可选的隐藏层维度乘数，允许自定义调整隐藏层大小
        ffn_dim_multiplier: Optional[float],
    ):
        super().__init__()
        # 将隐藏层维度缩小到原始值的2/3
        hidden_dim = int(2 * hidden_dim / 3)
        # custom dim factor multiplier
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        # 确保hidden_dim是multiple_of的整数倍
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        # Linear 1
        self.w1 = ColumnParallelLinear(
            dim, hidden_dim, bias=False, gather_output=False, init_method=lambda x: x
        )
        # Linear 2
        self.w2 = RowParallelLinear(
            hidden_dim, dim, bias=False, input_is_parallel=True, init_method=lambda x: x
        )
        # Linear 3
        self.w3 = ColumnParallelLinear(
            dim, hidden_dim, bias=False, gather_output=False, init_method=lambda x: x
        )
    # x.shape: [bsz, seqlen, dim]
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads
        self.attention = Attention(args)
        self.feed_forward = FeedForward(
            dim=args.dim,
            hidden_dim=4 * args.dim,
            # 确保 hidden_dim 是该值的整数倍（用于硬件加速，如 GPU 计算更高效）
            multiple_of=args.multiple_of,
            # 可选的维度乘数，用于灵活调整中间层维度（覆盖默认的 4 倍关系）
            ffn_dim_multiplier=args.ffn_dim_multiplier,
        )
        self.layer_id = layer_id
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(
        self,
        x: torch.Tensor,  # [bsz, seqlen, dim]
        start_pos: int,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor],
    ):
        h = x + self.attention.forward(
            self.attention_norm(x), start_pos, freqs_cis, mask
        )
        # out.shape: [bsz, seqlen, dim]
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out


class Transformer(nn.Module):
    def __init__(self, params: ModelArgs):
        super().__init__()
        self.params = params
        self.vocab_size = params.vocab_size
        self.n_layers = params.n_layers

        self.tok_embeddings = ParallelEmbedding(
            params.vocab_size, params.dim, init_method=lambda x: x
        )

        self.layers = torch.nn.ModuleList()
        for layer_id in range(params.n_layers):
            self.layers.append(TransformerBlock(layer_id, params))

        self.norm = RMSNorm(params.dim, eps=params.norm_eps)
        self.output = ColumnParallelLinear(
            params.dim, params.vocab_size, bias=False, init_method=lambda x: x
        )
        # 位置编码预计算
        # freqs_cis.shape [end,dim//2]
        self.freqs_cis = precompute_freqs_cis(
            self.params.dim // self.params.n_heads, self.params.max_seq_len * 2
        )

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, start_pos: int):
        _bsz, seqlen = tokens.shape
        # h.shape: (bsz, seqlen, dim)
        h = self.tok_embeddings(tokens)
        self.freqs_cis = self.freqs_cis.to(h.device)
        # 根据 start_pos 选择当前序列所需的位置编码片段
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]

        # 注意力掩码生成
        mask = None
        # 当序列长度 seqlen <= 1 时（如第一个 token），不需要掩码
        if seqlen > 1:
            # 首先生成一个[seqlen,seqlen] 值全为-inf的矩阵块
            mask = torch.full(
                (seqlen, seqlen), float("-inf"), device=tokens.device
            )
            # torch.triu(input, diagonal)：保留对角线及以上的元素，对角线以下的元素设为 0
            mask = torch.triu(mask, diagonal=1)
            # 将全零矩阵（历史缓存可见区域）与上一步的上三角掩码（新序列内部可见区域）在水平方向拼接
            # mask.shape: [seqlen, start_pos+seqlen]
            mask = torch.hstack([
                torch.zeros((seqlen, start_pos), device=tokens.device),
                mask
            ]).type_as(h)

        # h.shape: (bsz, seqlen, dim)
        for layer in self.layers:
            h = layer(h, start_pos, freqs_cis, mask)
        h = self.norm(h)
        # output.shape: (bsz, seqlen, vocab_size)
        output = self.output(h).float()
        return output

