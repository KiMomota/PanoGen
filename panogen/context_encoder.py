"""Position Context Encoder E_ctx mapping 512x512 position crops to 77x1024 tokens (Paper S1.2)."""

from __future__ import annotations

import torch
from torch import nn

from .position import transformer_token_encoding


class PositionContextEncoder(nn.Module):
    """把 512×512 全局位置 crop 映射成 77×1024 条件 token。"""

    def __init__(
        self,
        input_channels: int = 12,
        hidden_channels: int = 128,
        token_count: int = 77,
        embedding_dim: int = 1024,
    ) -> None:
        super().__init__()
        if token_count != 77:
            raise ValueError("The paper architecture requires 77 tokens (7x11)")
        self.input_channels = input_channels
        self.token_count = token_count
        self.embedding_dim = embedding_dim
        # S1.2 的可训练主干：两层 4×4/stride=2 卷积，每层后接 GELU。
        self.conv1 = nn.Conv2d(
            input_channels, hidden_channels, kernel_size=4, stride=2, padding=1
        )
        self.conv2 = nn.Conv2d(
            hidden_channels, hidden_channels, kernel_size=4, stride=2, padding=1
        )
        self.activation = nn.GELU()
        # 7×11=77，与 SD2.1 文本条件的 token 数保持一致。
        self.pool = nn.AdaptiveAvgPool2d((7, 11))
        self.projection = nn.Linear(hidden_channels, embedding_dim)
        self.normalization = nn.LayerNorm(embedding_dim)
        self.register_buffer(
            "token_position_encoding",
            transformer_token_encoding(token_count, embedding_dim),
            persistent=True,
        )

    def forward(self, position_map: torch.Tensor) -> torch.Tensor:
        if position_map.ndim != 4:
            raise ValueError(
                f"Expected BCHW position map, received {tuple(position_map.shape)}"
            )
        if position_map.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} channels, got {position_map.shape[1]}"
            )
        features = self.activation(self.conv1(position_map))
        features = self.activation(self.conv2(features))
        # B×128×128×128 -> B×128×7×11 -> B×77×128。
        features = self.pool(features)
        features = features.flatten(2).transpose(1, 2)
        features = self.projection(features)
        token_encoding = self.token_position_encoding.to(
            device=features.device, dtype=features.dtype
        )
        # S1.2 最后两步：加固定 token PE，再做 LayerNorm。
        return self.normalization(features + token_encoding.unsqueeze(0))
