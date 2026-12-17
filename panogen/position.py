"""Global 2D sinusoidal positional encoding and token positional encoding (Paper S1.1 & S1.2)."""

from __future__ import annotations

import math

import torch


def positional_encoding_crop(
    *,
    canvas_height: int,
    canvas_width: int,
    top: int,
    left: int,
    height: int = 512,
    width: int = 512,
    channels: int = 12,
    f_min: float = 1.0,
    f_max: float = 50.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """返回全局位置编码中与当前图像 crop 对齐的一块 ``C×H×W`` 张量。

    频率严格使用 S1.1 印刷公式的分母 F，不保留其他频率采样分支。
    """
    if canvas_height <= 0 or canvas_width <= 0:
        raise ValueError("Canvas dimensions must be positive")
    if height <= 0 or width <= 0:
        raise ValueError("Crop dimensions must be positive")
    if channels <= 0 or channels % 4:
        raise ValueError("Position channels must be a positive multiple of four")
    if not 0 < f_min <= f_max:
        raise ValueError("Expected 0 < f_min <= f_max")
    # 每个空间维度各有 F 组 sin/cos，因此总通道数 C=4F；论文 C=12、F=3。
    frequency_count = channels // 4
    denominator = float(frequency_count)
    frequency_index = torch.arange(
        frequency_count, device=device, dtype=torch.float32
    )
    # S1.1: f_i=exp(log(f_min)+i(log(f_max)-log(f_min))/F)。
    frequencies = torch.exp(
        math.log(f_min)
        + frequency_index * (math.log(f_max) - math.log(f_min)) / denominator
    )

    x = torch.arange(left, left + width, device=device, dtype=torch.float32)
    y = torch.arange(top, top + height, device=device, dtype=torch.float32)
    # 使用全景画布坐标归一化，而不是 crop 内局部坐标；这是让不同 tile
    # 获得不同位置条件的关键。p_x=(2x-W)/W，p_y=(2y-H)/H。
    p_x = (2.0 * x - float(canvas_width)) / float(canvas_width)
    p_y = (2.0 * y - float(canvas_height)) / float(canvas_height)

    x_phase = torch.pi * frequencies[:, None] * p_x[None, :]
    y_phase = torch.pi * frequencies[:, None] * p_y[None, :]
    x_features = torch.stack((torch.sin(x_phase), torch.cos(x_phase)), dim=1)
    y_features = torch.stack((torch.sin(y_phase), torch.cos(y_phase)), dim=1)

    # S1.1 的通道顺序：先全部横向 sin/cos，再全部纵向 sin/cos。
    x_features = x_features.reshape(2 * frequency_count, 1, width).expand(
        -1, height, -1
    )
    y_features = y_features.reshape(2 * frequency_count, height, 1).expand(
        -1, -1, width
    )
    return torch.cat((x_features, y_features), dim=0).to(dtype=dtype)


def transformer_token_encoding(
    token_count: int = 77,
    embedding_dim: int = 1024,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """构造 S1.2 中 E_ctx 使用的固定 77-token 正弦位置编码。"""
    if token_count <= 0 or embedding_dim <= 0 or embedding_dim % 2:
        raise ValueError("token_count must be positive and embedding_dim must be even")
    positions = torch.arange(token_count, device=device, dtype=torch.float32)[:, None]
    indexes = torch.arange(0, embedding_dim, 2, device=device, dtype=torch.float32)
    # PE(p,2i)=sin(p/10000^(2i/d))，奇数通道对应 cos。
    divisor = torch.pow(10000.0, indexes / float(embedding_dim))
    encoding = torch.zeros(
        (token_count, embedding_dim), device=device, dtype=torch.float32
    )
    encoding[:, 0::2] = torch.sin(positions / divisor)
    encoding[:, 1::2] = torch.cos(positions / divisor)
    return encoding.to(dtype=dtype)
