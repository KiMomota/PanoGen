"""Scene-specific, position-aware SD2.1 Inpainting fine-tuning (Paper Sections 3.3 & 3.5)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as functional
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from panogen.context_encoder import PositionContextEncoder
from panogen.dataset import SparsePanoramaDataset
from panogen.diffusion import (
    configure_paper_finetuning,
    load_backbone,
    load_checkpoint,
    parameter_count,
    save_checkpoint,
)


LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune SD2 Inpainting with global 2D positional conditioning on a single scene."
    )
    parser.add_argument("--metadata", type=Path, required=True, help="Path to layout metadata.json.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save checkpoints and logs.")
    parser.add_argument(
        "--model",
        default="sd2-community/stable-diffusion-2-inpainting",
        help="Hugging Face model ID or local path for 9-channel SD2 Inpainting.",
    )
    parser.add_argument("--model-revision", help="Optional Hugging Face model revision / commit hash.")
    parser.add_argument("--local-files-only", action="store_true", help="Disable network downloads for Hugging Face models.")
    parser.add_argument("--max-train-steps", type=int, default=4000, help="Total optimizer update steps.")
    parser.add_argument("--per-device-batch-size", type=int, default=1, help="Batch size per GPU process.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=32, help="Gradient accumulation steps.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--mixed-precision", choices=("no", "fp16", "bf16"), default="fp16", help="Mixed precision mode.")
    parser.add_argument("--seed", type=int, default=1234, help="Base random seed.")
    parser.add_argument("--crop-size", type=int, default=512, help="Training crop size (must be 512 for E_ctx).")
    parser.add_argument("--position-channels", type=int, default=12, help="Global 2D positional encoding channels (multiple of 4).")
    parser.add_argument("--f-min", type=float, default=1.0, help="Minimum frequency for 2D positional encoding.")
    parser.add_argument("--f-max", type=float, default=50.0, help="Maximum frequency for 2D positional encoding.")
    parser.add_argument("--lora-rank", type=int, default=4, help="LoRA rank for UNet self-attention (attn1).")
    parser.add_argument("--lora-alpha", type=int, help="LoRA alpha (defaults to --lora-rank).")
    parser.add_argument("--lr-lora", type=float, default=1e-4, help="AdamW learning rate for self-attention LoRA.")
    parser.add_argument("--lr-cross-attention", type=float, default=3e-4, help="AdamW learning rate for full cross-attention.")
    parser.add_argument("--lr-context", type=float, default=8e-4, help="AdamW learning rate for PositionContextEncoder.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm.")
    parser.add_argument("--checkpoint-every", type=int, default=500, help="Save resumable checkpoint every N steps (0 to disable).")
    parser.add_argument("--resume-from-checkpoint", type=Path, help="Resume training from a saved checkpoint.")
    parser.add_argument("--log-every", type=int, default=10, help="Log average loss every N steps.")
    parser.add_argument("--disable-perturb", action="store_true", help="Disable global similarity-transform perturbation.")
    parser.add_argument("--max-rotation-degrees", type=float, default=3.0, help="Max random rotation in degrees.")
    parser.add_argument("--max-translation-pixels", type=int, default=24, help="Max random translation in pixels.")
    parser.add_argument("--min-scale", type=float, default=0.97, help="Min random scale factor.")
    parser.add_argument("--max-scale", type=float, default=1.03, help="Max random scale factor.")
    parser.add_argument("--minimum-valid-fraction", type=float, default=0.01, help="Minimum valid pixel fraction per sampled crop.")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable UNet gradient checkpointing to reduce VRAM.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.crop_size != 512:
        raise ValueError("The paper E_ctx architecture is defined for 512x512 crops")
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
    )
    logging.basicConfig(
        level=logging.INFO if accelerator.is_main_process else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    set_seed(args.seed, device_specific=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 一次训练只对应一个场景；N 张输入图形成 N 个独立 sparse panorama。
    dataset = SparsePanoramaDataset(
        args.metadata,
        crop_size=args.crop_size,
        samples_per_epoch=max(
            4096,
            args.max_train_steps
            * args.gradient_accumulation_steps
            * args.per_device_batch_size,
        ),
        position_channels=args.position_channels,
        f_min=args.f_min,
        f_max=args.f_max,
        perturb=not args.disable_perturb,
        max_rotation_degrees=args.max_rotation_degrees,
        max_translation_pixels=args.max_translation_pixels,
        min_scale=args.min_scale,
        max_scale=args.max_scale,
        minimum_valid_fraction=args.minimum_valid_fraction,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.per_device_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    vae, unet, noise_scheduler = load_backbone(
        args.model,
        dtype=torch.float32,
        local_files_only=args.local_files_only,
        revision=args.model_revision,
    )
    # 三组参数严格对应论文：self-attn LoRA、完整 cross-attn、从头训练 E_ctx。
    parameter_groups = configure_paper_finetuning(
        unet, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha
    )
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    context_encoder = PositionContextEncoder(input_channels=args.position_channels)
    # 论文公开的三组 AdamW 学习率分别为 1e-4、3e-4、8e-4；weight decay
    # 与梯度裁剪阈值未公开，是本实现记录在配置中的工程参数。
    optimizer = torch.optim.AdamW(
        [
            {
                "params": parameter_groups["self_attention_lora"],
                "lr": args.lr_lora,
            },
            {
                "params": parameter_groups["cross_attention"],
                "lr": args.lr_cross_attention,
            },
            {
                "params": context_encoder.parameters(),
                "lr": args.lr_context,
            },
        ],
        weight_decay=args.weight_decay,
    )
    initial_step = 0
    if args.resume_from_checkpoint is not None:
        resumed = load_checkpoint(
            args.resume_from_checkpoint,
            unet=unet,
            context_encoder=context_encoder,
        )
        if "optimizer" in resumed:
            optimizer.load_state_dict(resumed["optimizer"])
        initial_step = int(resumed["global_step"])
        if initial_step >= args.max_train_steps:
            raise ValueError(
                f"Resume step {initial_step} is not below target "
                f"{args.max_train_steps}"
            )

    # 论文为 4,000 optimizer iterations、全局 batch size=32。梯度累积时
    # 只有 sync_gradients=True 才递增 global_step，故 step 语义保持一致。
    effective_batch_size = (
        args.per_device_batch_size
        * accelerator.num_processes
        * args.gradient_accumulation_steps
    )
    configuration = {
        "model": args.model,
        "model_revision": args.model_revision,
        "metadata": str(args.metadata.resolve()),
        # 固化 Pano360 输出画布，防止推理时把 checkpoint 用到另一套
        # Hpano/Wpano 上；位置编码依赖这两个维度，尺寸不一致不可复用。
        "canvas": {
            "height": dataset.canvas_height,
            "width": dataset.canvas_width,
        },
        "position_channels": args.position_channels,
        "f_min": args.f_min,
        "f_max": args.f_max,
        "crop_size": args.crop_size,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha or args.lora_rank,
        "lr_lora": args.lr_lora,
        "lr_cross_attention": args.lr_cross_attention,
        "lr_context": args.lr_context,
        "weight_decay": args.weight_decay,
        "max_train_steps": args.max_train_steps,
        "per_device_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "world_size": accelerator.num_processes,
        "effective_batch_size": effective_batch_size,
        "mixed_precision": args.mixed_precision,
        "perturb": not args.disable_perturb,
        "perturbation_order": "global-sparse-panorama-before-random-crop-v2",
        # 下列范围论文未公开，必须写入 checkpoint 才能区分复现实验。
        "max_rotation_degrees": args.max_rotation_degrees,
        "max_translation_pixels": args.max_translation_pixels,
        "min_scale": args.min_scale,
        "max_scale": args.max_scale,
        "minimum_valid_fraction": args.minimum_valid_fraction,
        "random_mask_recipe": "realfill-rectangles-invert-boundary-v1",
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
        "resumed_from": (
            str(args.resume_from_checkpoint.resolve())
            if args.resume_from_checkpoint is not None
            else None
        ),
    }
    if accelerator.is_main_process:
        (args.output_dir / "train_config.json").write_text(
            json.dumps(configuration, indent=2), encoding="utf-8"
        )
        LOGGER.info(
            "Trainable self-attention LoRA parameters: %s",
            f"{parameter_count(parameter_groups['self_attention_lora']):,}",
        )
        LOGGER.info(
            "Trainable cross-attention parameters: %s",
            f"{parameter_count(parameter_groups['cross_attention']):,}",
        )
        LOGGER.info(
            "Trainable context parameters: %s",
            f"{parameter_count(context_encoder.parameters()):,}",
        )
        LOGGER.info(
            "World size=%d; effective batch size=%d",
            accelerator.num_processes,
            effective_batch_size,
        )

    unet, context_encoder, optimizer, dataloader = accelerator.prepare(
        unet, context_encoder, optimizer, dataloader
    )
    vae_dtype = torch.float16 if args.mixed_precision == "fp16" else torch.float32
    if args.mixed_precision == "bf16":
        vae_dtype = torch.bfloat16
    vae.to(accelerator.device, dtype=vae_dtype)
    vae.eval()
    latent_scale = float(vae.config.scaling_factor)
    progress = tqdm(
        total=args.max_train_steps,
        initial=initial_step,
        disable=not accelerator.is_local_main_process,
        desc="training",
    )
    global_step = initial_step
    running_loss = 0.0
    micro_batches = 0

    while global_step < args.max_train_steps:
        for batch in dataloader:
            with accelerator.accumulate(unet, context_encoder):
                pixel_values = batch["pixel_values"].to(
                    accelerator.device, dtype=vae_dtype, non_blocking=True
                )
                pixel_inpaint_mask = batch["inpaint_mask"].to(
                    accelerator.device, dtype=vae_dtype, non_blocking=True
                )
                # z_crop = E_SD(RAND_CROP(x_pano^i))。VAE 冻结，训练时从
                # posterior 采样 latent，并乘 SD 配置中的 scaling_factor。
                with torch.no_grad():
                    with accelerator.autocast():
                        latents = (
                            vae.encode(pixel_values).latent_dist.sample() * latent_scale
                        )
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=latents.device,
                    dtype=torch.long,
                )
                # 公式 (1)：z_t=sqrt(alpha_t)z_0+sqrt(1-alpha_t)epsilon。
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                latent_size = latents.shape[-2:]
                inpaint_mask = functional.interpolate(
                    pixel_inpaint_mask,
                    size=latent_size,
                    mode="nearest",
                ).to(dtype=latents.dtype)
                valid_mask = functional.interpolate(
                    batch["valid_mask"].to(accelerator.device),
                    size=latent_size,
                    mode="nearest",
                ).to(dtype=latents.dtype)
                # 公式 (3)/(S1)：条件是 (1-m)⊙z_crop，必须在 VAE 编码后
                # 遮挡；m=1 是需要 inpaint/outpaint 的 latent 区域。
                masked_latents = (1.0 - inpaint_mask) * latents
                with accelerator.autocast():
                    # 同一 (left,top) 的全局 PE crop 经 E_ctx 变为 B×77×1024，
                    # 替换原 SD 文本 embedding 并送入所有 cross-attention。
                    context = context_encoder(
                        batch["position"].to(accelerator.device, non_blocking=True)
                    )
                    # SD2.1 Inpainting 的 9 通道输入：4+1+4。
                    model_input = torch.cat(
                        (noisy_latents, inpaint_mask, masked_latents), dim=1
                    )
                    noise_prediction = unet(
                        model_input,
                        timesteps,
                        encoder_hidden_states=context,
                    ).sample
                    # 公式 (4)：预测 epsilon，并只在 sparse panorama 的非空
                    # 有效区 m_valid 内累计 MSE；乘 4 是对 latent 通道取均值。
                    squared_error = (noise_prediction.float() - noise.float()).square()
                    denominator = (
                        valid_mask.float().sum()
                        * noise_prediction.shape[1]
                    ).clamp_min(1.0)
                    loss = (squared_error * valid_mask.float()).sum() / denominator
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        list(
                            parameter
                            for parameter in unet.parameters()
                            if parameter.requires_grad
                        )
                        + list(context_encoder.parameters()),
                        args.max_grad_norm,
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            gathered_loss = accelerator.gather(loss.detach()).mean().item()
            running_loss += gathered_loss
            micro_batches += 1
            if accelerator.sync_gradients:
                global_step += 1
                progress.update(1)
                if global_step % args.log_every == 0:
                    average_loss = running_loss / max(micro_batches, 1)
                    progress.set_postfix(loss=f"{average_loss:.4f}")
                    if accelerator.is_main_process:
                        with (args.output_dir / "train_log.jsonl").open(
                            "a", encoding="utf-8"
                        ) as log_file:
                            log_file.write(
                                json.dumps(
                                    {"step": global_step, "loss": average_loss}
                                )
                                + "\n"
                            )
                    running_loss = 0.0
                    micro_batches = 0
                if (
                    args.checkpoint_every > 0
                    and global_step % args.checkpoint_every == 0
                ):
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        save_checkpoint(
                            args.output_dir / f"checkpoint-{global_step:06d}.pt",
                            unet=accelerator.unwrap_model(unet),
                            context_encoder=accelerator.unwrap_model(context_encoder),
                            optimizer=optimizer,
                            global_step=global_step,
                            configuration=configuration,
                        )
                if global_step >= args.max_train_steps:
                    break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        # 编号检查点包含 AdamW 状态，供后续续训；最终检查点只服务推理，
        # 不重复写入体积更大的优化器动量，避免共享盘加载数分钟。
        save_checkpoint(
            args.output_dir / "checkpoint-final.pt",
            unet=accelerator.unwrap_model(unet),
            context_encoder=accelerator.unwrap_model(context_encoder),
            optimizer=None,
            global_step=global_step,
            configuration=configuration,
        )
        LOGGER.info("Saved final checkpoint to %s", args.output_dir)
    progress.close()
    accelerator.end_training()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
