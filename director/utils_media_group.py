import math
from typing import TypedDict, Any
import torch

from comfy_api.latest import io

from ..utils.audio_utils import _GetAudioLength, _CreateEmptyAudio, _TrimAudioDuration, _FitAudioLength
from ..utils.image_utils import _GetImageSizeAndCount, _CreateEmptyImage, _GetImageFromBatch, _FitImageCount


MEDIA_PLANNER_VERSION = 1

H3_GEN_MODE_FAMILY_R2V = "R2V"
H3_GEN_MODE_R2V = "R2V"
H3_GEN_MODE_FAMILY_I2V = "I2V"
H3_GEN_MODE_I2V = "I2V"
H3_GEN_MODE_FL2V = "FL2V"
H3_GEN_MODE_T2V = "T2V"

# Official MiniMaxH3ReferenceToVideo Autogrow max=9.
MAX_REFERENCE_IMAGES = 9
REF_IMAGE_KEY_PREFIX = "ref_image_"

# Official MiniMaxH3ReferenceToVideo Autogrow max=3.
MAX_REFERENCE_AUDIOS = 3
REF_AUDIO_KEY_PREFIX = "ref_audio_"

# Official MiniMaxH3ReferenceToVideo Autogrow max=3.
MAX_REFERENCE_VIDEOS = 3
REF_VIDEO_KEY_PREFIX = "ref_video_"
REF_VIDEO_AUDIO_KEY_PREFIX = "ref_video_audio_"

REF_IMAGE_SIZE_MODE_MATCH = "match"
REF_IMAGE_SIZE_MODE_MAX = "max"
DEFAULT_H3_DURATION_SEC = 5.0


BZ_H3MediaGroup = io.Custom("BZ_MINIMAX_H3_MEDIA_GROUP")
BZ_H3MediaSegmentData = io.Custom("BZ_MINIMAX_H3_MEDIA_SEGMENT")
BZ_H3MediaPlannerData = io.Custom("BZ_MINIMAX_H3_MEDIA_PLANNER")
BZ_H3MediaPlannerPartialCfg = io.Custom("BZ_MINIMAX_H3_MEDIA_PLANNER_PARTIAL_CFG")

class MediaPlannerPartialCfg(TypedDict):
    av_latent_segment_prev: dict | None
    av_latent_segment_prev_high: dict | None
    av_latent_segment_next: dict | None
    av_latent_segment_next_high: dict | None
    segment_start: int
    segment_end: int


_SEGMENT_ELEMENT_KEYS = [
    "version",
    "gen_mode_family",
    "gen_mode",
    "prompt",
    "duration_sec",
    "ref_image_size_mode",
    "first_image",
    "last_image",
    "ref_images",
    "ref_videos",
    "ref_video_audios",
    "ref_audios",

    "global_video_clip",
    "global_video_audio_clip",
    "global_audio_clip",
    "global_audio_locked",
    "fit_locked_audio_length",

    "segment_index",
    "frame_index",
    "frame_count",
    "actual_duration_sec",
    "seed",
    "video_width",
    "video_height",
    "img_overlay",
    "img_geiru_drop",
    "overlay_video_mask_noise",
    "overlay_audio_mask_noise",
    "overlay_ratio",
]


def _infer_i2v_mode(first_image, last_image) -> str:
    has_first = first_image is not None
    has_last = last_image is not None
    if has_first and has_last:
        return H3_GEN_MODE_FL2V
    if has_last:
        # Last-frame only (official FL2VA supports end keyframe without start).
        return H3_GEN_MODE_FL2V
    if has_first:
        return H3_GEN_MODE_I2V
    return H3_GEN_MODE_T2V

def _fit_autogrow_count(raw, min_count = 0, max_count = -1) -> dict[str, object]:
    if not raw:
        return {}
    if not isinstance(raw, dict):
        return {}
    
    out: dict[str, object] = {}
    for key, val in raw.items():
        if val is None:
            continue
        if isinstance(key, int):
            idx = key
        else:
            try:
                idx = int(str(key).rsplit("_", 1)[-1])
            except ValueError:
                continue
        if idx >= min_count and (max_count < 0 or idx < max_count):
            out[str(key)] = val
    return out

def _dict_to_list_sort(raw: dict) -> list:
    if not raw:
        return []
    if not isinstance(raw, dict):
        return []
    sort_list = []
    keys = list(raw.keys())
    keys.sort()
    for key in keys:
        sort_list.append(raw[key])
    return sort_list

def _as_image_batch(image: Any) -> torch.Tensor | None:
    if image is None:
        return None
    # ComfyUI may wrap a single IMAGE as a one-element list/tuple.
    if isinstance(image, (list, tuple)):
        if not image:
            return None
        image = image[0]
        if image is None:
            return None
    if not isinstance(image, torch.Tensor) or image.numel() <= 0:
        return None
    t = image
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4:
        raise ValueError(f"Expected IMAGE tensor [B,H,W,C], got shape {tuple(t.shape)}")
    return t.contiguous().float()


def _as_video_frames(video: Any) -> torch.Tensor | None:
    """Accept IMAGE frame-batches (N,H,W,C) as reference video."""
    return _as_image_batch(video)


def _as_audio(audio: Any) -> dict | None:
    if audio is None or audio["waveform"] is None or audio["sample_rate"] is None:
        return None
    return {"waveform" : audio["waveform"], "sample_rate" : audio["sample_rate"]}

def _pack_i2v_group(
    *,
    prompt: str = "",
    duration_sec: float = DEFAULT_H3_DURATION_SEC,
    first_image=None,
    last_image=None,
    **kwargs,
) -> dict[str, Any]:
    prompt = (prompt or "").strip()
    duration_sec = float(duration_sec) if duration_sec is not None else DEFAULT_H3_DURATION_SEC
    gen_mode = _infer_i2v_mode(first_image, last_image)

    first = _as_image_batch(first_image)
    first_image = first[:1] if first is not None else None
    last = _as_image_batch(last_image)
    last_image = last[:1] if last is not None else None
    group = {
        "version": MEDIA_PLANNER_VERSION,
        "gen_mode_family": H3_GEN_MODE_FAMILY_I2V,
        "gen_mode": gen_mode,
        "prompt": prompt,
        "duration_sec": duration_sec,
        "first_image": first_image,
        "last_image": last_image,
        "ref_images": [],
        "ref_videos": [],
        "ref_video_audios": [],
        "ref_audios": [],
    }
    if kwargs is not None:
        group.update(kwargs)

    return group

def _pack_r2v_group(
    *,
    prompt: str = "",
    duration_sec: float = DEFAULT_H3_DURATION_SEC,
    ref_image_size_mode: str = REF_IMAGE_SIZE_MODE_MATCH,
    ref_images: list | None = None,
    ref_videos: list | None = None,
    ref_video_audios: list | None = None,
    ref_audios: list | None = None,
    **kwargs,
) -> dict[str, Any]:
    prompt = (prompt or "").strip()
    duration_sec = float(duration_sec) if duration_sec is not None else DEFAULT_H3_DURATION_SEC

    images: list[torch.Tensor] = []
    for img in (ref_images or []):
        t = _as_image_batch(img)
        if t is None:
            continue
        # images.append(t[:1].clone())
        images.append(t[:1])

    videos: list[torch.Tensor] = []
    for vid in (ref_videos or []):
        t = _as_video_frames(vid)
        if t is None:
            continue
        # videos.append(t.clone())
        videos.append(t)

    v_audios: list[dict] = []
    for aud in (ref_video_audios or []):
        t = _as_audio(aud)
        if t is None:
            continue
        v_audios.append(t)

    audios: list[dict] = []
    for aud in (ref_audios or[]):
        t = _as_audio(aud)
        if t is None:
            continue
        audios.append(t)

    if not prompt and not images and not videos and not audios:
        raise ValueError("H3 Media Group (Reference to Video): provide a prompt and/or at least one reference image, video, or audio.")

    group = {
        "version": MEDIA_PLANNER_VERSION,
        "gen_mode_family": H3_GEN_MODE_FAMILY_R2V,
        "gen_mode": H3_GEN_MODE_R2V,
        "prompt": prompt,
        "duration_sec": duration_sec,
        "ref_image_size_mode": ref_image_size_mode,
        "first_image": None,
        "last_image": None,
        "ref_images": images,
        "ref_videos": videos,
        "ref_video_audios": v_audios,
        "ref_audios": audios,
    }
    if kwargs is not None:
        group.update(kwargs)

    return group

def _make_i2v_group(
    *,
    prompt: str = "",
    duration_sec: float = DEFAULT_H3_DURATION_SEC,
    first_image=None,
    last_image=None,
    **kwargs,
) -> list[dict[str, Any]]:
    group = _pack_i2v_group(
            prompt=prompt,
            duration_sec=duration_sec,
            first_image=first_image,
            last_image=last_image,
            **kwargs,
    )
    return [group]

def _make_r2v_group(
    *,
    prompt="",
    duration_sec=DEFAULT_H3_DURATION_SEC,
    ref_image_size_mode=REF_IMAGE_SIZE_MODE_MATCH,
    ref_images=None,
    ref_videos=None,
    ref_video_audios=None,
    ref_audios=None,
    **kwargs,
) -> list[dict[str, Any]]:
    images = _dict_to_list_sort(_fit_autogrow_count(ref_images, 0, MAX_REFERENCE_IMAGES))
    videos = _dict_to_list_sort(_fit_autogrow_count(ref_videos, 0, MAX_REFERENCE_VIDEOS))
    v_audios = _dict_to_list_sort(_fit_autogrow_count(ref_video_audios, 0, MAX_REFERENCE_VIDEOS))
    audios = _dict_to_list_sort(_fit_autogrow_count(ref_audios, 0, MAX_REFERENCE_AUDIOS))
    group = _pack_r2v_group(
        prompt=prompt,
        duration_sec=duration_sec,
        ref_image_size_mode=ref_image_size_mode,
        ref_images=images,
        ref_videos=videos,
        ref_video_audios=v_audios,
        ref_audios=audios,
        **kwargs,
    )
    return [group]

def _combine_groups(groups_map) -> list[dict[str, Any]]:
    group_index_map = _fit_autogrow_count(groups_map)
    keys = list(group_index_map.keys())
    keys.sort()
    groups: list[dict[str, Any]] = []
    families = {
        H3_GEN_MODE_FAMILY_R2V: 0,
        H3_GEN_MODE_FAMILY_I2V: 0,
    }
    for k in keys:
        g = group_index_map.get(k)
        if g is None or not isinstance(g, list) or len(g) == 0:
            continue
        families[g[0].get("gen_mode_family")] += 1
        groups.extend(g)
        
    if not groups or len(groups) == 0:
        groups = []
    if families[H3_GEN_MODE_FAMILY_R2V] * families[H3_GEN_MODE_FAMILY_I2V] != 0:
        raise ValueError("Midia Groups Combine: do not mix Image to Video groups with Reference to Video groups in one list.")
    return groups

def _media_group_2_segment(
    *,
    group: dict[str, Any],
    segment_index: int,
    frame_index: int,
    frame_count: int,
    actual_duration_sec: float,
    seed: int,
    video_width: int,
    video_height: int,
    img_overlay = 22,
    img_geiru_drop = 0,
    overlay_video_mask_noise = 0.0,
    overlay_audio_mask_noise = 0.0,
    overlay_ratio = 1.0,
    global_video_clip = None,
    global_video_audio_clip = None,
    global_audio_clip = None,
    global_audio_locked = False,
    fit_locked_audio_length = False
) -> dict[str, Any]:
    if group is None:
        raise ValueError("_media_group_2_segment: media group is none.")

    if global_audio_locked and global_audio_clip is not None and isinstance(global_audio_clip, dict):
        global_audio_locked = True
    else:
        global_audio_locked = False
    if global_audio_locked != True:
        fit_locked_audio_length = False

    family_mode = group.get("gen_mode_family", "")
    if family_mode == H3_GEN_MODE_FAMILY_I2V:
        segment = _pack_i2v_group(
            prompt=group["prompt"],
            duration_sec=group["duration_sec"],
            first_image=group["first_image"],
            last_image=group["last_image"],

            global_video_clip = global_video_clip,
            global_video_audio_clip = global_video_audio_clip,
            global_audio_clip = global_audio_clip,
            global_audio_locked=global_audio_locked,
            fit_locked_audio_length=fit_locked_audio_length,

            segment_index = segment_index,
            frame_index = frame_index,
            frame_count=frame_count,
            actual_duration_sec = actual_duration_sec,
            seed = seed,
            video_width=video_width,
            video_height=video_height,
            img_overlay=img_overlay,
            img_geiru_drop=img_geiru_drop,
            overlay_video_mask_noise=overlay_video_mask_noise,
            overlay_audio_mask_noise=overlay_audio_mask_noise,
            overlay_ratio = overlay_ratio,
        )
    elif family_mode == H3_GEN_MODE_FAMILY_R2V:
        ref_images = []
        ref_images.extend(group["ref_images"])
        ref_images = ref_images[:min(len(ref_images), MAX_REFERENCE_IMAGES)]
        # print(f"ref_images: {type(ref_images)}, {len(ref_images)}")

        ref_videos = []
        ref_video_audios = []
        if global_video_clip is None:
            ref_videos.extend(group["ref_videos"])
            ref_video_audios.extend(group["ref_video_audios"])
        else:
            ref_videos.append(global_video_clip)
            ref_videos.extend(group["ref_videos"])
            ref_video_audios.append(global_video_audio_clip)
            ref_video_audios.extend(group["ref_video_audios"])
        ref_videos = ref_videos[:min(len(ref_videos), MAX_REFERENCE_VIDEOS)]
        ref_video_audios = ref_video_audios[:min(len(ref_video_audios), MAX_REFERENCE_VIDEOS)]
        # print(f"ref_videos: {type(ref_videos)}, {len(ref_videos)}")
        # print(f"ref_video_audios: {type(ref_video_audios)}, {len(ref_video_audios)}")
        
        ref_audios = []
        if global_audio_clip is None:
            ref_audios.extend(group["ref_audios"])
        else:
            ref_audios.append(global_audio_clip)
            ref_audios.extend(group["ref_audios"])
        ref_audios = ref_audios[:min(len(ref_audios), MAX_REFERENCE_AUDIOS)]
        # print(f"ref_audios: {type(ref_audios)}, {len(ref_audios)}")

        segment = _pack_r2v_group(
            prompt=group["prompt"],
            duration_sec=group["duration_sec"],
            ref_image_size_mode=group["ref_image_size_mode"],
            ref_images=ref_images,
            ref_videos=ref_videos,
            ref_video_audios=ref_video_audios,
            ref_audios=ref_audios,

            global_video_clip = global_video_clip,
            global_video_audio_clip = global_video_audio_clip,
            global_audio_clip = global_audio_clip,
            global_audio_locked=global_audio_locked,
            fit_locked_audio_length=fit_locked_audio_length,
            
            segment_index = segment_index,
            frame_index = frame_index,
            frame_count=frame_count,
            actual_duration_sec = actual_duration_sec,
            seed = seed,
            video_width=video_width,
            video_height=video_height,
            img_overlay=img_overlay,
            img_geiru_drop=img_geiru_drop,
            overlay_video_mask_noise=overlay_video_mask_noise,
            overlay_audio_mask_noise=overlay_audio_mask_noise,
            overlay_ratio = overlay_ratio,
        )
    else:
        raise ValueError(f"_media_group_2_segment: unknown media group family: {family_mode}.")
        
    return segment

def _create_media_planner(groups: list[dict[str, Any]], global_video = None, global_video_audio = None, global_audio = None, global_audio_locked = False, fit_locked_audio_length = False, 
            fps: float = 24.0, audio_hz: float = 40.0, seed = 0, video_width: int = 480, video_height: int = 864,
            img_overlay: int = 22, img_geiru_drop: int = 0, overlay_video_mask_noise: float = 0.0, overlay_audio_mask_noise: float = 0.0, overlay_ratio = 1.0):
    if groups is None or len(groups) == 0:
        raise ValueError("_create_media_planner: at least one media group.")

    video_width = math.floor(video_width / 32.0 + 0.5) * 32
    video_height = math.floor(video_height / 32.0 + 0.5) * 32
    img_overlay = max(math.floor((img_overlay - 5) / 17 + 0.5), 0) * 17 + 5
    img_geiru_drop = max(math.floor(img_geiru_drop / 17 + 0.5), 0) * 17
    overlay_video_mask_noise = min(max(overlay_video_mask_noise, 0.0), 1.0)
    overlay_audio_mask_noise = min(max(overlay_audio_mask_noise, 0.0), 1.0)
    overlay_ratio = min(max(overlay_ratio, 0.0), 1.0)

    family_mode = groups[0].get("gen_mode_family", "")
    if family_mode == H3_GEN_MODE_FAMILY_R2V:
        global_video = _as_video_frames(global_video)
        global_video_audio = _as_audio(global_video_audio)
        if global_video is not None and global_video.shape[0] >= 5:
            global_video_duration = global_video.shape[0] / fps
            if global_video_audio is None:
                global_video_audio = _CreateEmptyAudio(global_video_duration)
            else:
                global_video_audio = _FitAudioLength(global_video_audio, global_video_duration)
        else:
            global_video = None
            global_video_audio = None
    else:
        global_video = None
        global_video_audio = None

    global_audio_duration = _GetAudioLength(global_audio)
    if global_audio_duration <= 0:
        global_audio = None
        global_audio_locked = False
    if global_audio_locked != True:
        fit_locked_audio_length = False

    segment_groups = []
    segment_index = 0
    start_frame_index = 0
    total_frame_index = 0
    for group in groups:
        eff_frame_count = math.floor(group["duration_sec"] * fps / 17 + 0.5) * 17
        start_index = start_frame_index
        frame_count = eff_frame_count + img_overlay + img_geiru_drop
        actual_duration_sec = frame_count / fps
        start_frame_index = start_index + eff_frame_count
        total_frame_index = start_index + frame_count
        audio_start = math.floor(start_index / fps * audio_hz + 0.5) / audio_hz
        audio_duration = math.floor(actual_duration_sec * audio_hz + 0.5) / audio_hz

        global_video_clip = None
        global_video_audio_clip = None
        if global_video is not None:
            global_video_clip = _GetImageFromBatch(global_video, start_index, frame_count)
            _, _, clip_image_count = _GetImageSizeAndCount(global_video_clip)
            if clip_image_count < 5:
                global_video_clip = None
                global_video_audio_clip = None
            else:
                clip_image_count = math.floor((max(clip_image_count, 5) - 5) / 17) * 17 + 5
                global_video_clip = _FitImageCount(global_video_clip, clip_image_count)
                t_start = math.floor(start_index / fps * audio_hz + 0.5) / audio_hz
                t_duration = math.floor(clip_image_count / fps * audio_hz + 0.5) / audio_hz
                global_video_audio_clip = _TrimAudioDuration(global_video_audio, t_start, t_duration)

        global_audio_clip = None
        if global_audio is not None:
            global_audio_clip = _TrimAudioDuration(global_audio, audio_start, audio_duration)
            if fit_locked_audio_length:
                global_audio_clip_length = _GetAudioLength(global_audio_clip)
                if global_audio_clip_length == 0:
                    global_audio_clip = _CreateEmptyAudio(audio_duration)
                else:
                    global_audio_clip = _FitAudioLength(global_audio_clip, audio_duration)

        segment = _media_group_2_segment(
            group=group,
            segment_index = segment_index,
            frame_index = start_index,
            frame_count=frame_count,
            actual_duration_sec = actual_duration_sec,

            seed = seed,
            video_width=video_width,
            video_height=video_height,
            img_overlay=img_overlay,
            img_geiru_drop=img_geiru_drop,
            overlay_video_mask_noise=overlay_video_mask_noise,
            overlay_audio_mask_noise=overlay_audio_mask_noise,
            overlay_ratio=overlay_ratio,

            global_video_clip=global_video_clip,
            global_video_audio_clip=global_video_audio_clip,
            global_audio_clip=global_audio_clip,
            global_audio_locked=global_audio_locked,
            fit_locked_audio_length=fit_locked_audio_length
        )
        segment_groups.append(segment)
        segment_index += 1

    segment_count = len(segment_groups)
    planner = {
        "version": MEDIA_PLANNER_VERSION,
        "total_frame_index": total_frame_index,
        "segment_count": segment_count,
        "segment_groups": segment_groups,
        "global_video": global_video,
        "global_audio": global_audio,
        "global_audio_locked": global_audio_locked,
        "fit_locked_audio_length": fit_locked_audio_length,
        "fps": fps,
        "audio_hz": audio_hz,
        "seed": seed,
        "video_width": video_width,
        "video_height": video_height,
        "img_overlay": img_overlay,
        "img_geiru_drop": img_geiru_drop,
        "overlay_video_mask_noise": overlay_video_mask_noise,
        "overlay_audio_mask_noise": overlay_audio_mask_noise,
        "overlay_ratio": overlay_ratio,
    }

    return planner, segment_count, total_frame_index

def _get_segment_data_from_planner(planner: dict[str, Any], segment_index: int) -> dict[str, Any]:
    if planner is None:
        raise ValueError("_get_segment_data_from_planner: planner is None.")
    if segment_index < 0 or segment_index >= planner["segment_count"]:
        raise ValueError(f"_get_segment_data_from_planner: invalid segment index: {segment_index}.")
    return planner["segment_groups"][segment_index]

def _get_segment_element_from_segment_data(segment_data: dict[str, Any], key: str) -> Any:
    if segment_data is None:
        raise ValueError("_get_segment_element_from_segment_data: segment_data is None.")
    return segment_data[key]

