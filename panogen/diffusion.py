"""Stable Diffusion 2 Inpainting backbone loading and selective fine-tuning setup (Paper Sections 3.3 & 3.5)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig


# Diffusers BasicTransformerBlock 中 attn1 是 self-attention、attn2 是
# cross-attention。论文只在 attn1 的 Q/K/V/O 投影上挂 LoRA。
SELF_ATTENTION_TARGET_PATTERN = (
    r".*\.attn1\.(to_q|to_k|to_v|to_out\.0)$"
)


def load_backbone(
    model_name_or_path: str,
    *,
    dtype: torch.dtype = torch.float32,
    local_files_only: bool = False,
    revision: str | None = None,
) -> tuple[AutoencoderKL, UNet2DConditionModel, DDPMScheduler]:
    """只加载论文所需的 VAE、9 通道 Inpainting UNet 和 DDPM scheduler。"""
    common = {
        "torch_dtype": dtype,
        "local_files_only": local_files_only,
        "revision": revision,
    }
    vae = AutoencoderKL.from_pretrained(
        model_name_or_path, subfolder="vae", **common
    )
    unet = UNet2DConditionModel.from_pretrained(
        model_name_or_path, subfolder="unet", **common
    )
    scheduler = DDPMScheduler.from_pretrained(
        model_name_or_path,
        subfolder="scheduler",
        local_files_only=local_files_only,
        revision=revision,
    )
    if unet.config.in_channels != 9:
        raise ValueError(
            f"Expected a 9-channel inpainting UNet, got {unet.config.in_channels}"
        )
    # S1.5 明确要求 VAE encoder/decoder 始终冻结。
    vae.requires_grad_(False).eval()
    return vae, unet, scheduler


def configure_paper_finetuning(
    unet: UNet2DConditionModel,
    *,
    lora_rank: int = 4,
    lora_alpha: int | None = None,
) -> dict[str, list[torch.nn.Parameter]]:
    """按 S1.5：attn1 用 LoRA，attn2 全参数训练，其余 UNet 冻结。

    论文未公布 LoRA rank/alpha；本实现默认 rank=alpha=4，并将取值写入
    checkpoint 配置，因此这是可追踪的复现假设，不是论文已知参数。
    """
    if lora_rank <= 0:
        raise ValueError("lora_rank must be positive")
    unet.requires_grad_(False)
    alpha = int(lora_alpha if lora_alpha is not None else lora_rank)
    unet.add_adapter(
        LoraConfig(
            r=lora_rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            init_lora_weights="gaussian",
            target_modules=SELF_ATTENTION_TARGET_PATTERN,
        )
    )
    # “fully fine-tune cross-attention”：attn2 内的 Q/K/V/O 参数全部解冻。
    for name, parameter in unet.named_parameters():
        if ".attn2." in name:
            parameter.requires_grad_(True)

    lora_parameters = [
        parameter
        for name, parameter in unet.named_parameters()
        if parameter.requires_grad and "lora_" in name and ".attn1." in name
    ]
    cross_attention_parameters = [
        parameter
        for name, parameter in unet.named_parameters()
        if parameter.requires_grad and ".attn2." in name
    ]
    unexpected = [
        name
        for name, parameter in unet.named_parameters()
        if parameter.requires_grad
        and not (("lora_" in name and ".attn1." in name) or ".attn2." in name)
    ]
    if not lora_parameters:
        raise RuntimeError("No self-attention LoRA parameters were created")
    if not cross_attention_parameters:
        raise RuntimeError("No cross-attention parameters were unfrozen")
    if unexpected:
        raise RuntimeError(f"Unexpected trainable UNet parameters: {unexpected[:20]}")
    return {
        "self_attention_lora": lora_parameters,
        "cross_attention": cross_attention_parameters,
    }


def parameter_count(parameters: Iterable[torch.nn.Parameter]) -> int:
    return sum(parameter.numel() for parameter in parameters)


def trainable_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """只保存被论文微调策略解冻的参数，避免重复保存冻结的 SD 主干。"""
    trainable_names = {
        name for name, parameter in module.named_parameters() if parameter.requires_grad
    }
    state = module.state_dict()
    return {
        name: tensor.detach().cpu()
        for name, tensor in state.items()
        if name in trainable_names
    }


def save_checkpoint(
    path: Path,
    *,
    unet: torch.nn.Module,
    context_encoder: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    global_step: int,
    configuration: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 配置与 global_step 一并保存，确保未公开的工程参数也可审计。
    payload = {
        "format": "panogen-position-aware-v1",
        "global_step": int(global_step),
        "configuration": configuration,
        "unet_trainable": trainable_state_dict(unet),
        "context_encoder": {
            name: tensor.detach().cpu()
            for name, tensor in context_encoder.state_dict().items()
        },
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    *,
    unet: torch.nn.Module,
    context_encoder: torch.nn.Module,
) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "panogen-position-aware-v1":
        raise ValueError(f"Unsupported checkpoint format in {path}")
    current_keys = set(unet.state_dict())
    unknown = set(checkpoint["unet_trainable"]) - current_keys
    if unknown:
        raise RuntimeError(f"Checkpoint contains unknown UNet keys: {sorted(unknown)[:20]}")
    unet.load_state_dict(checkpoint["unet_trainable"], strict=False)
    context_encoder.load_state_dict(checkpoint["context_encoder"], strict=True)
    return checkpoint
