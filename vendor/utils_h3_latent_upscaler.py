import os
import math
from enum import Enum
from typing import TypedDict, Any

from comfy.model_patcher import ModelPatcher
import folder_paths
from comfy_api.latest import io

from .Comfyui_Minimax_h3_latent_Upscaler.nodes.minimax_h3_latent_upscaler_2d import MinimaxH3LatentUpscalerNode2D
from .Comfyui_Minimax_h3_latent_Upscaler.nodes.minimax_h3_latent_upscaler_3d import (
    MinimaxH3LatentUpscaler3D,
    scan_models,
    )

BZ_H3LatentUpscaleCfg = io.Custom("BZ_MINIMAX_H3_LATENT_UPSCALE_CFG")

def _get_latent_upscale_models_list():
    return scan_models()

class UpscaleMode(str, Enum):
    SCALE_BY = "scale by multiplier"
    TARGET_DIMENSIONS = "target dimensions"
    MEGAPIXELS = "megapixels"

class UpscaleConfig(TypedDict):
    mode: UpscaleMode
    scale: float
    width: int
    height: int
    megapixels: float

class LatentUpscaleMode(str, Enum):
    LATENT_UP_2D = "2D"
    LATENT_UP_3D = "3D"

class LatentUpscaleCfg(TypedDict):
    model: ModelPatcher
    sampler: str
    scheduler: str
    cfg: float
    steps: int
    steps_tail: int
    denoise: float

    model_latent_upscale_mode: LatentUpscaleMode
    upscale_model_name: str
    upscale_config: UpscaleConfig
    align: int
    force_unload: bool
    device: str
    precision: str
    sharpness: int
    temporal_chunking: dict | None
    enable_temporal_chunking: bool

def _create_latent_upscale_2d_cfg(model: ModelPatcher, sampler, scheduler, cfg, steps, steps_tail, denoise, 
                                  upscale_model_name: str, upscale_config: UpscaleConfig,
                                  align: int, force_unload: bool, device: str, precision: str,
                                  sharpness: int, temporal_chunking: dict | None) -> LatentUpscaleCfg:
    return LatentUpscaleCfg(
        model = model,
        sampler = sampler,
        scheduler = scheduler,
        cfg = cfg,
        steps = steps,
        steps_tail = steps_tail,
        denoise = denoise,
        
        model_latent_upscale_mode = LatentUpscaleMode.LATENT_UP_2D,
        upscale_model_name = upscale_model_name, 
        upscale_config = upscale_config,
        align=align,
        force_unload=force_unload,
        device=device,
        precision=precision,
        sharpness=sharpness,
        temporal_chunking=temporal_chunking,
        enable_temporal_chunking=False,
    )

def _create_latent_upscale_3d_cfg(model: ModelPatcher, sampler, scheduler, cfg, steps, steps_tail, denoise,
                                  upscale_model_name: str, upscale_config: UpscaleConfig,
                                  align: int, force_unload: bool, device: str, precision: str,
                                  enable_temporal_chunking: bool) -> LatentUpscaleCfg:
    return LatentUpscaleCfg(
        model = model,
        sampler = sampler,
        scheduler = scheduler,
        cfg = cfg,
        steps = steps,
        steps_tail = steps_tail,
        denoise = denoise,
        
        model_latent_upscale_mode = LatentUpscaleMode.LATENT_UP_3D,
        upscale_model_name = upscale_model_name, 
        upscale_config = upscale_config,
        align=align,
        force_unload=force_unload,
        device=device,
        precision=precision,
        sharpness=1,
        temporal_chunking=None,
        enable_temporal_chunking=enable_temporal_chunking,
    )

def _upscale_latent(latent: dict[str, Any], latent_upscale_cfg: LatentUpscaleCfg):
    if latent is None:
        raise ValueError(f"_upscale_latent: latent is None")
    if latent_upscale_cfg is None:
        raise ValueError(f"_upscale_latent: latent_upscale_cfg is None")

    latent_upscale = None    
    if latent_upscale_cfg["model_latent_upscale_mode"] == LatentUpscaleMode.LATENT_UP_2D:
        outs = MinimaxH3LatentUpscalerNode2D.execute(latent,
                                                     latent_upscale_cfg["upscale_model_name"],
                                                     latent_upscale_cfg["upscale_config"],
                                                     latent_upscale_cfg["align"],
                                                     latent_upscale_cfg["force_unload"],
                                                     latent_upscale_cfg["device"],
                                                     latent_upscale_cfg["precision"],
                                                     latent_upscale_cfg["sharpness"],
                                                     latent_upscale_cfg["temporal_chunking"])
        latent_upscale = outs.args[0]
    elif latent_upscale_cfg["model_latent_upscale_mode"] == LatentUpscaleMode.LATENT_UP_3D:
        outs = MinimaxH3LatentUpscaler3D.execute(latent,
                                                     latent_upscale_cfg["upscale_model_name"],
                                                     latent_upscale_cfg["upscale_config"],
                                                     latent_upscale_cfg["align"],
                                                     latent_upscale_cfg["enable_temporal_chunking"],
                                                     latent_upscale_cfg["force_unload"],
                                                     latent_upscale_cfg["device"],
                                                     latent_upscale_cfg["precision"])
        latent_upscale = outs.args[0]
    else:
        raise ValueError(f"_upscale_latent: Unsuport latent upscale mode = {latent_upscale_cfg['model_latent_upscale_mode'] or 'None'}")

    return latent_upscale


def _get_video_upscale_size(latent_upscale_cfg: LatentUpscaleCfg, video_width, video_height):
    if latent_upscale_cfg is None:
        raise ValueError(f"_get_video_upscale_size: latent_upscale_cfg is None")
    
    video_width_upscale = video_width
    video_height_upscale = video_height
    align = latent_upscale_cfg["align"]
    upscale_config = latent_upscale_cfg["upscale_config"]
    mode = upscale_config.get("mode")
    if mode == UpscaleMode.SCALE_BY:
        scale = upscale_config.get("scale")
        video_width_upscale = round(video_width * scale / align) * align
        video_height_upscale = round(video_height * scale / align) * align
    elif mode == UpscaleMode.TARGET_DIMENSIONS:
        video_width_upscale = round(upscale_config.get("width") / align) * align
        video_height_upscale = round(upscale_config.get("height") / align) * align
    elif mode == UpscaleMode.MEGAPIXELS:
        megapixels = upscale_config.get("megapixels") * 1024 * 1024
        video_width_upscale = round(math.sqrt(megapixels * video_width / video_height) / align) * align
        video_height_upscale = round(math.sqrt(megapixels * video_height / video_width) / align) * align
    else:
        raise ValueError(f"_get_video_upscale_size: unsuport mode = {mode or 'None'}")
    
    return video_width_upscale, video_height_upscale

def _create_UpscaleConfig_Dimensions(video_width, video_height):
    upscale_config = {
        "mode": UpscaleMode.TARGET_DIMENSIONS,
        "scale": 2.0,
        "width": video_width,
        "height": video_height,
        "megapixels": video_width * video_height / 1024 / 1024
    }
    return upscale_config
