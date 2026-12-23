import os
import torch
from typing import Any

from nodes import common_ksampler
import comfy.audio
from comfy_extras.nodes_minimax_h3 import (
    MiniMaxH3ImageToVideo,
    MiniMaxH3ReferenceToVideo,
    )
from comfy.utils import ProgressBar
import folder_paths

from ..utils.mm_utils import _free_memory
from ..utils.latent_utils import _AVLatentConcat, _AVLatentPinnedContext, _SaveAVLatent, _AVLatentSeparate, _AVLatentCombine
from .utils_media_group import (
    H3_GEN_MODE_FAMILY_R2V,
    H3_GEN_MODE_FAMILY_I2V,
    REF_IMAGE_KEY_PREFIX,
    REF_AUDIO_KEY_PREFIX,
    REF_VIDEO_KEY_PREFIX,
    REF_VIDEO_AUDIO_KEY_PREFIX,
    MediaPlannerPartialCfg,
    )
from ..vendor.utils_h3_latent_upscaler import (
    UpscaleMode,
    UpscaleConfig,
    LatentUpscaleCfg,
    _upscale_latent,
    _get_video_upscale_size,
    _create_UpscaleConfig_Dimensions,
    )



def _unpack_positive_latent(out):
    args = None
    if hasattr(out, "args"):
        args = out.args
    elif isinstance(out, (tuple, list)):
        args = out
    if args and len(args) >= 2:
        return args[0], args[1]
    raise RuntimeError(f"MiniMax H3 conditioning returned unexpected output: {type(out)!r}")

def _zero_conditioning(conditioning):
    c = []
    for t in conditioning:
        d = t[1].copy()
        pooled_output = d.get("pooled_output", None)
        if pooled_output is not None:
            d["pooled_output"] = torch.zeros_like(pooled_output)
        conditioning_lyrics = d.get("conditioning_lyrics", None)
        if conditioning_lyrics is not None:
            d["conditioning_lyrics"] = torch.zeros_like(conditioning_lyrics)
        conditioning_scale = d.get("conditioning_scale", None)
        if conditioning_scale is not None:
            d["conditioning_scale"] = torch.zeros_like(conditioning_scale)
        direct_context = d.get("direct_context", None)
        if direct_context is not None:
            d["direct_context"] = torch.zeros_like(direct_context)
        n = [torch.zeros_like(t[0]), d]
        c.append(n)
    return c

def _vae_encode_audio(vae, audio):
    if audio is None:
        raise ValueError("VAEEncodeAudio: input audio is None (source video may have no audio track).")
    sample_rate = audio["sample_rate"]
    vae_sample_rate = getattr(vae, "audio_sample_rate", 44100)
    if vae_sample_rate != sample_rate:
        waveform = comfy.audio.resample(audio["waveform"], sample_rate, vae_sample_rate)
    else:
        waveform = audio["waveform"]

    t = vae.encode(waveform.movedim(1, -1))
    return {"samples": t}

def _upscale_av_latent(av_latent: dict[str, Any], latent_upscale_cfg: LatentUpscaleCfg):
    if av_latent is None:
        raise ValueError(f"_upscale_av_latent: av_latent is None")
    if latent_upscale_cfg is None:
        raise ValueError(f"_upscale_av_latent: latent_upscale_cfg is None")

    v_latent, a_latent = _AVLatentSeparate(av_latent)
    v_latent_upscale = _upscale_latent(v_latent, latent_upscale_cfg)
    av_latent_upscale = _AVLatentCombine(v_latent_upscale, a_latent)
    return av_latent_upscale, v_latent_upscale, a_latent

def _encode_segment_conditioning(
    *,
    segment_data: dict[str, Any],
    clip,
    vae,
    audio_vae,
    is_override_settings=False,
    override_width=0,
    override_height=0,
    override_prompt="",
):
    if segment_data is None:
        raise ValueError("_encode_segment_conditioning: segment is none.")
    
    if is_override_settings == True:
        prompt = override_prompt
        width = override_width
        height = override_height
    else:
        prompt = segment_data["prompt"]
        width = segment_data["video_width"]
        height = segment_data["video_height"]
    
    locked_audio_latent = None
    global_audio_clip = segment_data.get("global_audio_clip", None)
    global_audio_locked = segment_data.get("global_audio_locked", False)
    fit_locked_audio_length = segment_data.get("fit_locked_audio_length", False)
    if global_audio_locked == True and global_audio_clip is not None:
        locked_audio_latent = _vae_encode_audio(audio_vae, global_audio_clip)
        
    use_reference = False
    family_mode = segment_data.get("gen_mode_family", "")
    if family_mode == H3_GEN_MODE_FAMILY_R2V:
        use_reference = True
        
    if use_reference:
        if audio_vae is None:
            raise ValueError("MiniMax H3 reference conditioning requires audio_vae.")

        ref_images = {}
        ref_images_list = [] if segment_data["ref_images"] is None else segment_data["ref_images"]
        for i in range(len(ref_images_list)):
            ref_images[f"{REF_IMAGE_KEY_PREFIX}{i}"] = ref_images_list[i]

        ref_videos = {}
        ref_videos_list = [] if segment_data["ref_videos"] is None else segment_data["ref_videos"]
        for i in range(len(ref_videos_list)):
            ref_videos[f"{REF_VIDEO_KEY_PREFIX}{i}"] = ref_videos_list[i]
            
        ref_video_audios = {}
        ref_video_audios_list = [] if segment_data["ref_video_audios"] is None else segment_data["ref_video_audios"]
        for i in range(len(ref_video_audios_list)):
            ref_video_audios[f"{REF_VIDEO_AUDIO_KEY_PREFIX}{i}"] = ref_video_audios_list[i]

        ref_audios = {}
        ref_audios_list = [] if segment_data["ref_audios"] is None else segment_data["ref_audios"]
        for i in range(len(ref_audios_list)):
            ref_audios[f"{REF_AUDIO_KEY_PREFIX}{i}"] = ref_audios_list[i]

        out = MiniMaxH3ReferenceToVideo.execute(
            clip = clip,
            prompt = prompt,
            width = width,
            height = height,
            length = segment_data["frame_count"],
            ref_image_size = segment_data["ref_image_size_mode"],
            vae = vae,
            audio_vae = audio_vae,
            ref_images = ref_images,
            ref_videos = ref_videos,
            ref_video_audios = ref_video_audios,
            ref_audios = ref_audios,
        )
    else:
        out = MiniMaxH3ImageToVideo.execute(
            clip = clip,
            vae = vae,
            prompt = prompt,
            width = width,
            height = height,
            length = segment_data["frame_count"],
            first_frame = segment_data["first_image"],
            last_frame = segment_data["last_image"],
        )

    positive, latent = _unpack_positive_latent(out)
    return positive, latent, locked_audio_latent, fit_locked_audio_length

def _sampler_segment(
    *,
    segment_data: dict[str, Any],
    model, clip, vae, audio_vae,
    sampler_name="euler", scheduler="simple", cfg=1.0, steps=20,
    av_latent_segment_prev: dict[str, Any] | None = None,
    av_latent_segment_next: dict[str, Any] | None = None,
):
    if segment_data is None:
        raise ValueError("_sampler_segment: segment is none.")
    
    seed = segment_data["seed"]
    # video_width = segment_data["video_width"]
    # video_height = segment_data["video_height"]
    img_overlay = segment_data["img_overlay"]
    img_geiru_drop = segment_data["img_geiru_drop"]
    overlay_video_mask_noise = segment_data["overlay_video_mask_noise"]
    overlay_audio_mask_noise = segment_data["overlay_audio_mask_noise"]

    _free_memory()
    positive, latent_segment, locked_audio_latent, fit_locked_audio_length = _encode_segment_conditioning(segment_data=segment_data,
            clip=clip, vae=vae, audio_vae=audio_vae, is_override_settings=False, override_width=0, override_height=0, override_prompt="")
    negative = _zero_conditioning(positive)
    av_latent_segment, _, _, _, _ = _AVLatentPinnedContext(latent_segment, av_latent_segment_prev, av_latent_segment_next, locked_audio_latent, fit_locked_audio_length,
                        img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise)
    _free_memory()
    outs = common_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, av_latent_segment)
    _free_memory()
    av_latent_segment_out = outs[0]
    return av_latent_segment_out

def _sampler_segment_upscale(
    *,
    latent_upscale_cfg: LatentUpscaleCfg,
    segment_data: dict[str, Any],
    model, clip, vae, audio_vae,
    av_latent_segment_low: dict[str, Any],
    av_latent_segment_prev: dict[str, Any] | None = None,
    av_latent_segment_next: dict[str, Any] | None = None,
):
    if latent_upscale_cfg is None:
        raise ValueError("_sampler_segment_upscale: latent_upscale_cfg is none.")
    if segment_data is None:
        raise ValueError("_sampler_segment_upscale: segment_data is none.")
    if av_latent_segment_low is None:
        raise ValueError("_sampler_segment_upscale: av_latent_segment_low is none.")
    
    denoise = latent_upscale_cfg.get("denoise" or 1.0)
    seed = segment_data["seed"]
    prompt = segment_data["prompt"]
    img_overlay = segment_data["img_overlay"]
    img_geiru_drop = segment_data["img_geiru_drop"]
    overlay_video_mask_noise = segment_data["overlay_video_mask_noise"]
    overlay_audio_mask_noise = segment_data["overlay_audio_mask_noise"]
    video_width = segment_data["video_width"]
    video_height = segment_data["video_height"]

    video_width_up, video_height_up = _get_video_upscale_size(latent_upscale_cfg, video_width, video_height)
    upscale_config = _create_UpscaleConfig_Dimensions(video_width_up, video_height_up)
    latent_upscale_cfg = latent_upscale_cfg.copy()
    latent_upscale_cfg["upscale_config"] = upscale_config

    model_high = latent_upscale_cfg.get("model" or model)
    sampler_name = latent_upscale_cfg.get("sampler")
    scheduler = latent_upscale_cfg.get("scheduler")
    cfg = latent_upscale_cfg.get("cfg")
    steps = latent_upscale_cfg.get("steps")
    steps_tail = latent_upscale_cfg.get("steps_tail")
    start_step = min(max(steps - steps_tail, 0), steps)
    end_step = steps

    _free_memory()
    av_latent_segment_curr, v_latent_segment_curr, a_latent_segment_curr = _upscale_av_latent(av_latent_segment_low, latent_upscale_cfg)
    _free_memory()
    positive, _, locked_audio_latent, fit_locked_audio_length = _encode_segment_conditioning(segment_data=segment_data,
            clip=clip, vae=vae, audio_vae=audio_vae, is_override_settings=True,
            override_width=video_width_up, override_height=video_height_up, override_prompt=prompt)
    negative = _zero_conditioning(positive)
    locked_audio_latent = a_latent_segment_curr if locked_audio_latent is None else locked_audio_latent
    av_latent_segment, _, _, _, _ = _AVLatentPinnedContext(av_latent_segment_curr, av_latent_segment_prev, av_latent_segment_next, locked_audio_latent, fit_locked_audio_length,
                        img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise)
    _free_memory()
    outs = common_ksampler(model_high, seed, steps, cfg, sampler_name, scheduler, positive, negative, av_latent_segment, denoise, False, start_step, end_step, False)
    _free_memory()
    av_latent_segment_out = outs[0]
    return av_latent_segment_out

def _sampler_planner(planner: dict[str, Any], filename_prefix: str, model, clip, vae, audio_vae,
                    sampler_name="euler", scheduler="simple", cfg=1.0, steps=20,
                    latent_upscale_cfg: LatentUpscaleCfg | None = None,
                    planner_partial_cfg: MediaPlannerPartialCfg | None = None, metadata: dict | None = None):
    if planner is None:
        raise ValueError("_planne_sampler: planner is none.")

    # denoise = 1.0
    # seed = planner["seed"]
    # video_width = planner["video_width"]
    # video_height = planner["video_height"]
    # overlay_video_mask_noise = planner["overlay_video_mask_noise"]
    # overlay_audio_mask_noise = planner["overlay_audio_mask_noise"]
    img_overlay = planner["img_overlay"]
    img_geiru_drop = planner["img_geiru_drop"]
    overlay_ratio = planner["overlay_ratio"]
    segment_groups = planner["segment_groups"]
    segment_total_count = len(segment_groups)
    if segment_total_count <= 0:
        raise ValueError("_planne_sampler: planner is empty.")
    
    segment_start = 0
    segment_end = segment_total_count
    av_latent_segment_prev = None
    av_latent_segment_prev_high = None
    av_latent_segment_next = None
    av_latent_segment_next_high = None
    if planner_partial_cfg is not None:
        segment_start = planner_partial_cfg["segment_start"]
        segment_end = planner_partial_cfg["segment_end"]
        segment_start = min(max(segment_start, 0), segment_total_count - 1)
        segment_end = segment_end if segment_end >= 0 else segment_total_count + segment_end + 1
        segment_end = min(max(segment_end, 0), segment_total_count)
        if segment_end <= segment_start:
            raise ValueError(f"_planne_sampler: segment_end = {segment_end}, but segment_start = {segment_start}.")
        av_latent_segment_prev = planner_partial_cfg.get("av_latent_segment_prev", None)
        av_latent_segment_prev_high = planner_partial_cfg.get("av_latent_segment_prev_high", None)
        av_latent_segment_next = planner_partial_cfg.get("av_latent_segment_next", None)
        av_latent_segment_next_high = planner_partial_cfg.get("av_latent_segment_next_high", None)
        if av_latent_segment_prev is None:
            av_latent_segment_prev_high = None
        if av_latent_segment_next is None:
            av_latent_segment_next_high = None
        
    print(f"_planne_sampler begin: segment_start = {segment_start} , segment_end = {segment_end}, segment_count = {segment_end - segment_start}.")

    filename_prefix = "video/H3LongVideo/avlatent" if filename_prefix is None or filename_prefix.strip() == "" else filename_prefix.strip()
    output_dir = os.path.abspath(folder_paths.get_output_directory())
    full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, output_dir)
    out_latent_prefix = f"{filename_prefix}_{counter:05}"
    segment_latent_prefix = f"{out_latent_prefix}/latent"
    segment_latent_high_prefix = f"{out_latent_prefix}/latent_high"

    av_latent_out = None
    av_latent_out_high = None
    for i in range(segment_start, segment_end):
        segment = segment_groups[i]
        isLast = False if i < segment_end - 1 else True

        next_latent = av_latent_segment_next if isLast else None
        av_latent_segment_curr = _sampler_segment(segment_data=segment,
                         model=model, clip=clip, vae=vae, audio_vae=audio_vae,
                         sampler_name=sampler_name, scheduler=scheduler, cfg=cfg, steps=steps,
                         av_latent_segment_prev=av_latent_segment_prev,
                         av_latent_segment_next=next_latent)
        av_latent_segment_prev = av_latent_segment_curr
        av_latent_out, _, _, _ = _AVLatentConcat(av_latent_out, av_latent_segment_curr, img_overlay, img_geiru_drop, overlay_ratio)
        _SaveAVLatent(av_latent_segment_curr, segment_latent_prefix, metadata)

        if latent_upscale_cfg:
            next_latent_high = av_latent_segment_next_high if isLast else None
            av_latent_segment_curr_high = _sampler_segment_upscale(latent_upscale_cfg=latent_upscale_cfg, segment_data=segment,
                            model=model, clip=clip, vae=vae, audio_vae=audio_vae,
                            av_latent_segment_low=av_latent_segment_curr,
                            av_latent_segment_prev=av_latent_segment_prev_high,
                            av_latent_segment_next=next_latent_high)
            av_latent_segment_prev_high = av_latent_segment_curr_high
            av_latent_out_high, _, _, _ = _AVLatentConcat(av_latent_out_high, av_latent_segment_curr_high, img_overlay, img_geiru_drop, overlay_ratio)
            _SaveAVLatent(av_latent_segment_curr_high, segment_latent_high_prefix, metadata)

    if latent_upscale_cfg:
        _SaveAVLatent(av_latent_out, out_latent_prefix, metadata)
        _, results, output_file_name, full_file_path = _SaveAVLatent(av_latent_out_high, out_latent_prefix, metadata)
        return av_latent_out_high, results, output_file_name, full_file_path
    else:
        _, results, output_file_name, full_file_path = _SaveAVLatent(av_latent_out, out_latent_prefix, metadata)
        return av_latent_out, results, output_file_name, full_file_path
    