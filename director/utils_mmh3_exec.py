import math
from typing import Any

import comfy.audio
from comfy_extras.nodes_minimax_h3 import (
    MiniMaxH3ImageToVideo,
    MiniMaxH3ReferenceToVideo,
    )

from .utils_media_group import (
    H3_GEN_MODE_FAMILY_R2V,
    H3_GEN_MODE_FAMILY_I2V,
    REF_IMAGE_KEY_PREFIX,
    REF_AUDIO_KEY_PREFIX,
    REF_VIDEO_KEY_PREFIX,
    REF_VIDEO_AUDIO_KEY_PREFIX,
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
