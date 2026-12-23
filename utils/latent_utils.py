import os
import math
from typing import Any
import torch
import safetensors.torch
import comfy.utils
import comfy.nested_tensor
import folder_paths

from .define_utils import _AVLatent_Extensions, _AVLatent_Format_Version, _VIDEO_FPS, _AUDIO_HZ


def _GetVideoSamplesSizeAndCount(samples):
    if samples.ndim == 5:
        batch_size, channels, frames, height, width = samples.shape
    else:
        batch_size, channels, height, width = samples.shape
        frames = 1

    return batch_size, channels, frames, height, width

def _GetAudioSamplesSizeAndCount(samples):
    if samples.ndim == 4:
        batch_size, latent_channels, audio_channels, length = samples.shape
    else:
        batch_size, latent_channels, length = samples.shape
        audio_channels = 1

    return batch_size, latent_channels, audio_channels, length

def _GetVideoLatentSizeAndCount(latent):
    return _GetVideoSamplesSizeAndCount(latent["samples"])

def _GetAudioLatentSizeAndCount(latent):
    return _GetAudioSamplesSizeAndCount(latent["samples"])

def _GetAVLatentInfo(av_latent):    
    latents = av_latent["samples"].unbind()
    video_samples = latents[0]
    audio_samples = latents[-1]
    video_batch_size, video_channels, video_frames, video_height, video_width = _GetVideoSamplesSizeAndCount(video_samples)
    audio_batch_size, audio_latent_channels, audio_channels, audio_length = _GetAudioSamplesSizeAndCount(audio_samples)
    
    masks = av_latent.get("noise_mask", None)
    if masks is None:
        video_noise_mask = torch.ones_like(video_samples[:, :1, :, :1, :1], dtype=torch.float32)
        video_noise_mask = video_noise_mask.expand_as(video_samples)
        audio_noise_mask = torch.ones_like(audio_samples[:, :1, :1, :], dtype=torch.float32)
        audio_noise_mask = audio_noise_mask.expand_as(audio_samples)
        masks = comfy.nested_tensor.NestedTensor((video_noise_mask, audio_noise_mask))

    masks = masks.unbind()
    video_noise_mask = masks[0]
    audio_noise_mask = masks[-1]
    return av_latent, video_batch_size, video_channels, video_frames, video_width, video_height, audio_batch_size, audio_latent_channels, audio_channels, audio_length, video_noise_mask, audio_noise_mask

def _ReshapeLatentTo(target_shape, latent, repeat_batch=True):
    if latent.shape[1:] != target_shape[1:]:
        latent = comfy.utils.common_upscale(latent, target_shape[-1], target_shape[-2], "bilinear", "center")
    if repeat_batch:
        return comfy.utils.repeat_to_batch_size(latent, target_shape[0])
    else:
        return latent

def _GetLatentFromBatch(latent, batch_index, length):
    s = latent.copy()
    s_in = latent["samples"]
    if batch_index < 0:
        batch_index += s_in.shape[0]
    batch_index = max(0, min(s_in.shape[0] - 1, batch_index))
    length = min(s_in.shape[0] - batch_index, length)
    s["samples"] = s_in[batch_index:batch_index + length].clone()
    if "noise_mask" in latent:
        masks = latent["noise_mask"]
        if masks.shape[0] == 1:
            s["noise_mask"] = masks.clone()
        else:
            if masks.shape[0] < s_in.shape[0]:
                masks = masks.repeat(math.ceil(s_in.shape[0] / masks.shape[0]), 1, 1, 1)[:s_in.shape[0]]
            s["noise_mask"] = masks[batch_index:batch_index + length].clone()
    if "batch_index" not in s:
        s["batch_index"] = [x for x in range(batch_index, batch_index+length)]
    else:
        s["batch_index"] = latent["batch_index"][batch_index:batch_index + length]
    return s

def _LatentBatchToList(latent: dict[str, torch.Tensor] | None):
    if latent is None:
        return []
    elif "batch_index" not in latent or latent["samples"].shape[0] <= 1:
        return [latent]
    else:
        latent_list = []
        for idx in range(0, latent["samples"].shape[0]):
            latent_list.extend(_GetLatentFromBatch(latent, idx, 1))
        return latent_list

def _LatentListToBatch(latents: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor] | None:
    if len(latents) == 0:
        return None
    samples_out = latents[0].copy()
    samples_out["batch_index"] = []
    first_samples = latents[0]["samples"]
    tensors: list[torch.Tensor] = []
    for latent in latents:
        # first, deal with latent tensors
        tensors.append(_ReshapeLatentTo(first_samples.shape, latent["samples"], repeat_batch=False))
        # next, deal with batch_index
        samples_out["batch_index"].extend(latent.get("batch_index", [x for x in range(0, latent["samples"].shape[0])]))
    samples_out["samples"] = torch.cat(tensors, dim=0)
    return samples_out

def _is_nested_tensor(samples: Any) -> bool:
    return isinstance(samples, comfy.nested_tensor.NestedTensor) or getattr(samples, "is_nested", False)

def _samples_members(samples: Any) -> list[torch.Tensor]:
    tensors = None
    if _is_nested_tensor(samples):
        tensors = list(samples.unbind())
    elif isinstance(samples, torch.Tensor):
        tensors = [samples]
    else:
        raise TypeError(f'LATENT "samples" must be a torch.Tensor or NestedTensor, got {type(samples).__name__}')

    if tensors is None or len(tensors) == 0:
        raise ValueError("Cannot save an empty NestedTensor latent")
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"NestedTensor index {index} is {type(tensor).__name__}, expected torch.Tensor")
    return tensors

def _SaveAVLatent(av_latent, filename_prefix="latents/ComfyUI", metadata = None):
    full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
    file_name = f"{filename}_{counter:05}_{_AVLatent_Extensions}"
    output_file_name = f"{filename_prefix}_{counter:05}_{_AVLatent_Extensions} [output]"
    full_file_path = os.path.abspath(os.path.join(full_output_folder, file_name))

    results = [{
        "filename": file_name,
        "subfolder": subfolder,
        "type": "output",
    }]

    tensors = _samples_members(av_latent["samples"])
    output = {
        "latent_format_version_0": torch.tensor([]),
        "format_version": torch.tensor([_AVLatent_Format_Version], dtype=torch.int32),
        "tensor_count": torch.tensor([len(tensors)], dtype=torch.int32),
    }
    for index, tensor in enumerate(tensors):
        output[f"latent_tensor_{index}"] = tensor.detach().contiguous()

    comfy.utils.save_torch_file(output, full_file_path, metadata=metadata)
    return av_latent, results, output_file_name, full_file_path

def _LoadAVLatent(file_name):
    av_latent_path = folder_paths.get_annotated_filepath(file_name)
    if av_latent_path is None or not isinstance(av_latent_path, str) or not av_latent_path.endswith(_AVLatent_Extensions) or not os.path.isfile(av_latent_path):
        raise Exception("av_latent is not a valid path: " + av_latent_path)
    latent = safetensors.torch.load_file(av_latent_path, device="cpu")
    
    multiplier = 1.0
    if "latent_format_version_0" not in latent:
        multiplier = 1.0 / 0.18215

    if "tensor_count" not in latent:
        raise ValueError("Not a AV latent file: missing tensor_count")
    count = int(latent["tensor_count"].item())
    if count < 1:
        raise ValueError(f"Invalid AV latent tensor_count: {count}")

    tensors = []
    for index in range(count):
        key = f"latent_tensor_{index}"
        if key not in latent:
            raise ValueError(f"Invalid AV latent file: missing {key}")
        tensors.append(latent[key].float() * multiplier)

    samples = tensors[0] if count == 1 else comfy.nested_tensor.NestedTensor(tensors)
    return samples

def _Fit_Audio_Samples_By_Length(audio_samples, length, dim, noise_mask = None):
    if noise_mask is not None:  # masks carry their own shape until sampling resizes them
        noise_mask = comfy.utils.reshape_mask(noise_mask, audio_samples.shape)

    if audio_samples.shape[dim] > length:
        audio_samples = audio_samples.narrow(dim, 0, length)
        if noise_mask is not None:
            noise_mask = noise_mask.narrow(dim, 0, length)
    else:
        pad = torch.zeros_like(audio_samples.narrow(dim, 0, 1), dtype=torch.float32).repeat(
            [length - audio_samples.shape[dim] if i == dim else 1 for i in range(audio_samples.ndim)])
        audio_samples = torch.cat([audio_samples, pad], dim=dim)
        if noise_mask is not None:
            noise_mask = torch.cat([noise_mask, torch.ones_like(pad, dtype=torch.float32)], dim=dim)
    return audio_samples, noise_mask

def _Fit_Audio_Samples_By_Reference(ref_audio_samples, audio_samples, noise_mask):
    """Trim or zero-pad the audio stream to the length of the one it replaces.

    The padded tail is left unmasked so the model generates it, which is what a
    clip shorter than the video should do.
    """
    dims = [i for i in range(ref_audio_samples.ndim) if ref_audio_samples.shape[i] != audio_samples.shape[i]]
    if len(dims) == 0:
        return audio_samples, noise_mask
    if len(dims) > 1 or dims[0] < 2:
        raise ValueError("audio samples {} cannot be fitted to {}".format(tuple(audio_samples.shape), tuple(ref_audio_samples.shape)))

    dim, length = dims[0], ref_audio_samples.shape[dims[0]]
    return _Fit_Audio_Samples_By_Length(audio_samples, length, dim, noise_mask)

def _AVLatentCombine(video_latent, audio_latent):
    output = {}
    output.update(video_latent)
    output.update(audio_latent)
    video_samples = video_latent["samples"]
    audio_samples = audio_latent["samples"]
    video_noise_mask = video_latent.get("noise_mask", None)
    audio_noise_mask = audio_latent.get("noise_mask", None)

    if video_samples.is_nested:  # already an AV latent: keep its video and swap the audio stream
        streams = video_samples.unbind()
        video_samples = streams[0]
        if video_noise_mask is not None:
            video_noise_mask = video_noise_mask.unbind()[0]
        audio_samples, audio_noise_mask = _Fit_Audio_Samples_By_Reference(streams[-1], audio_samples, audio_noise_mask)

    if video_noise_mask is not None or audio_noise_mask is not None:
        if video_noise_mask is None:
            video_noise_mask = torch.ones_like(video_samples, dtype=torch.float32)
        if audio_noise_mask is None:
            audio_noise_mask = torch.ones_like(audio_samples, dtype=torch.float32)
        output["noise_mask"] = comfy.nested_tensor.NestedTensor((video_noise_mask, audio_noise_mask))

    output["samples"] = comfy.nested_tensor.NestedTensor((video_samples, audio_samples))

    return output

def _AVLatentSeparate(av_latent):
    latents = av_latent["samples"].unbind()
    video_latent = av_latent.copy()
    video_latent["samples"] = latents[0]
    audio_latent = av_latent.copy()
    audio_latent["samples"] = latents[-1]
    if "noise_mask" in av_latent:
        masks = av_latent["noise_mask"]
        if masks is not None:
            masks = masks.unbind()
            video_latent["noise_mask"] = masks[0]
            audio_latent["noise_mask"] = masks[-1]
    return video_latent, audio_latent

def _reshape_latent_to(target_shape, latent, repeat_batch=True):
    if latent.shape[1:] != target_shape[1:]:
        latent = comfy.utils.common_upscale(latent, target_shape[-1], target_shape[-2], "bilinear", "center")
    if repeat_batch:
        return comfy.utils.repeat_to_batch_size(latent, target_shape[0])
    else:
        return latent

def _SamplesInterpolate(samples1, samples2, ratio):
    samples2 = _reshape_latent_to(samples1.shape, samples2)

    m1 = torch.linalg.vector_norm(samples1, dim=(1))
    m2 = torch.linalg.vector_norm(samples2, dim=(1))

    samples1 = torch.nan_to_num(samples1 / m1)
    samples2 = torch.nan_to_num(samples2 / m2)

    t = (samples1 * ratio + samples2 * (1.0 - ratio))
    mt = torch.linalg.vector_norm(t, dim=(1))
    st = torch.nan_to_num(t / mt)
    
    samples_out = st * (m1 * ratio + m2 * (1.0 - ratio))
    return samples_out

def _LatentInterpolate(latent1, latent2, ratio):
    latent_out = latent1.copy()
    latent_out["samples"] = _SamplesInterpolate(latent1["samples"], latent2["samples"], ratio)
    return latent_out

def _LatentLineBlend(latent1, latent2, dim, ratio):
    if "-" in dim:
        ltt1 = latent2
        ltt2 = latent1
    else:
        ltt1 = latent1
        ltt2 = latent2
    samples1 = ltt1["samples"]
    samples2 = ltt2["samples"]
    if "x" in dim:
        dim = samples1.ndim - 1
    elif "y" in dim:
        dim = samples1.ndim - 2
    elif "t" in dim:
        dim = samples1.ndim - 3
    else:
        raise ValueError("Latent line blend: invalid dimension: {}".format(dim))

    len1 = samples1.shape[dim]
    len2 = samples2.shape[dim]
    if len1 != len2:
        ValueError("Latent line blend: length mismatch: {} != {}".format(len1, len2))
    if len1 <= 0:
        return ltt1
    
    ratio = min(max(ratio, 0.0), 1.0)
    length = len1
    list_samples = []
    for i in range(0, length):
        t = i / (length - 1)
        r = 0.0 if ratio <= 0.0 else max(1 - t / ratio, 0)
        s1 = torch.narrow(samples1, dim, i, 1)
        s2 = torch.narrow(samples2, dim, i, 1)
        s = _SamplesInterpolate(s1, s2, r)
        list_samples.append(s)

    latent_out = ltt1.copy()
    latent_out["samples"] = torch.cat(list_samples, dim=dim)
    return latent_out

def _AVLatentLineBlend(latent1, latent2, ratio):
    video_latent1, audio_latent1 = _AVLatentSeparate(latent1)
    video_latent2, audio_latent2 = _AVLatentSeparate(latent2)
    video_latent_out = _LatentLineBlend(video_latent1, video_latent2, "t", ratio)
    audio_latent_out = _LatentLineBlend(audio_latent1, audio_latent2, "x", ratio)
    return _AVLatentCombine(video_latent_out, audio_latent_out)

def _LatentConcat(samples1, samples2, dim):
    samples_out = samples1.copy()

    s1 = samples1["samples"]
    s2 = samples2["samples"]
    s2 = comfy.utils.repeat_to_batch_size(s2, s1.shape[0])

    if "-" in dim:
        c = (s2, s1)
    else:
        c = (s1, s2)

    if "x" in dim:
        dim = -1
    elif "y" in dim:
        dim = -2
    elif "t" in dim:
        dim = -3

    samples_out["samples"] = torch.cat(c, dim=dim)
    return samples_out

def _LatentCut(samples, dim, index, amount):
    s1 = samples["samples"]

    if "x" in dim:
        dim = s1.ndim - 1
    elif "y" in dim:
        dim = s1.ndim - 2
    elif "t" in dim:
        dim = s1.ndim - 3
    length = s1.shape[dim]

    if index < 0:
        index = length + index
    index = min(max(index, 0), length)
    amount = min(length - index, amount)
    if index >= length:
        index = 0
        amount = 0

    samples_out = samples.copy()
    samples_out["samples"] = torch.narrow(s1, dim, index, amount)
    return samples_out

def _LatentSlice(samples, dim, index, overlay):
    ndim = samples["samples"].ndim
    _dim = dim
    if "x" in dim:
        _dim = ndim - 1
    elif "y" in dim:
        _dim = ndim - 2
    elif "t" in dim:
        _dim = ndim - 3
    length = samples["samples"].shape[_dim]

    if index < 0:
        index = length + index
    index = min(max(index, 0), length)
    overlay = min(max(overlay, 0), index)
    idx1 = 0
    amount1 = index
    idx2 = index - overlay
    amount2 = length - idx2
    
    head_out = _LatentCut(samples, dim, idx1, amount1)
    tail_out = _LatentCut(samples, dim, idx2, amount2)
    return head_out, tail_out, index, overlay, length

def _AVLatentSlice(av_latent, index, overlay):
    overlay = max(overlay, 0)
    video_latent, audio_latent = _AVLatentSeparate(av_latent)
    video_latent_head, video_latent_tail, index, overlay, _ = _LatentSlice(video_latent, "t", index, overlay)
    audio_latent_index = math.floor((math.ceil((index % 5) / 5) * ((index % 5) * 4  - 3) + math.floor(index / 5) * 17) / _VIDEO_FPS * _AUDIO_HZ + 0.5)
    audio_latent_overlay = math.floor((math.ceil((overlay % 5) / 5) * ((overlay % 5) * 4  - 3) + math.floor(overlay / 5) * 17) / _VIDEO_FPS * _AUDIO_HZ + 0.5)
    audio_latent_head, audio_latent_tail, _, _, _ = _LatentSlice(audio_latent, "x", audio_latent_index, audio_latent_overlay)
    av_head_out = _AVLatentCombine(video_latent_head, audio_latent_head)
    av_tail_out = _AVLatentCombine(video_latent_tail, audio_latent_tail)
    
    return av_head_out, av_tail_out, index, overlay, video_latent_head, video_latent_tail, audio_latent_head, audio_latent_tail

def _AVLatentConcat(av_latent_prev, av_latent_next, img_overlay, img_geiru_drop, overlay_ratio = 1.0):
    if img_overlay < 5:
        img_overlay = 0
        latent_video_overlay = 0
    else:
        img_overlay = max(math.floor((img_overlay - 5) / 17 + 0.5), 0) * 17 + 5
        latent_video_overlay = math.floor((img_overlay - 5) / 17) * 5 + 2
    img_geiru_drop = max(math.floor(img_geiru_drop / 17 + 0.5), 0) * 17
    latent_video_geiru_drop = math.floor(img_geiru_drop / 17) * 5
    # latent_audio_overlay = math.floor(img_overlay / _VIDEO_FPS * _AUDIO_HZ + 0.5)
    overlay_ratio = min(max(overlay_ratio, 0.0), 1.0)

    if av_latent_prev is None:
        return av_latent_next, img_overlay, img_geiru_drop, overlay_ratio
    if av_latent_next is None:
        return av_latent_prev, img_overlay, img_geiru_drop, overlay_ratio
    
    prev_total_length = av_latent_prev["samples"].unbind()[0].shape[av_latent_prev["samples"].unbind()[0].ndim - 3]
    prev_index = prev_total_length - (latent_video_overlay + latent_video_geiru_drop)
    prev_index = min(max(prev_index, 0), prev_total_length)
    _, av_latent_prev_tail, _, _, video_latent_prev_head, _, audio_latent_prev_head, _ = _AVLatentSlice(av_latent_prev, prev_index, 0)
    _, _, _, _, video_latent_prev_tail, _, audio_latent_prev_tail, _ = _AVLatentSlice(av_latent_prev_tail, latent_video_overlay, 0)
    _, _, _, _, video_latent_next_head, video_latent_next_tail, audio_latent_next_head, audio_latent_next_tail = _AVLatentSlice(av_latent_next, latent_video_overlay, 0)

    s_prev = video_latent_prev_tail["samples"]
    s_next = video_latent_next_head["samples"]
    prev_length = s_prev.shape[s_prev.ndim - 3]
    next_length = s_next.shape[s_next.ndim - 3]
    video_latent_overlay = video_latent_prev_tail
    audio_latent_overlay = audio_latent_prev_tail
    if prev_length <= 0:
        video_latent_overlay = video_latent_next_head
        audio_latent_overlay = audio_latent_next_head
    elif next_length > 0:
        video_latent_overlay = _LatentLineBlend(video_latent_prev_tail, video_latent_next_head, "t", overlay_ratio)
        audio_latent_overlay = _LatentLineBlend(audio_latent_prev_tail, audio_latent_next_head, "x", overlay_ratio)

    video_latent_out = video_latent_prev_head.copy()
    video_latent_out["samples"] = torch.cat((video_latent_prev_head["samples"], video_latent_overlay["samples"], video_latent_next_tail["samples"]), dim=-3)
    audio_latent_out = audio_latent_prev_head.copy()
    audio_latent_out["samples"] = torch.cat((audio_latent_prev_head["samples"], audio_latent_overlay["samples"], audio_latent_next_tail["samples"]), dim=-1)
    av_latent_out = _AVLatentCombine(video_latent_out, audio_latent_out)
    
    return av_latent_out, img_overlay, img_geiru_drop, overlay_ratio

def _AVLatentPinnedContext(av_latent, av_latent_prev, av_latent_next, audio_latent_locked, fit_locked_audio_length, img_overlay, img_geiru_drop, overlay_video_mask_noise = 0.0, overlay_audio_mask_noise = 0.0):
    img_overlay = max(math.floor((img_overlay - 5) / 17 + 0.5), 0) * 17 + 5
    img_geiru_drop = max(math.floor(img_geiru_drop / 17 + 0.5), 0) * 17
    latent_video_overlay = math.floor((img_overlay - 5) / 17) * 5 + 2
    latent_video_geiru_drop = math.floor(img_geiru_drop / 17) * 5
    latent_audio_overlay = math.floor(img_overlay / _VIDEO_FPS * _AUDIO_HZ + 0.5)
    latent_audio_overlay_geiru_drop = math.floor((img_overlay + img_geiru_drop) / _VIDEO_FPS * _AUDIO_HZ + 0.5)
    overlay_video_mask_noise = min(max(overlay_video_mask_noise, 0.0), 1.0)
    overlay_audio_mask_noise = min(max(overlay_audio_mask_noise, 0.0), 1.0)

    if av_latent is None or av_latent["samples"].unbind()[0].shape[av_latent["samples"].unbind()[0].ndim - 3] < latent_video_overlay + latent_video_geiru_drop:
        return av_latent, img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise
    if av_latent_prev is None or av_latent_prev["samples"].unbind()[0].shape[av_latent_prev["samples"].unbind()[0].ndim - 3] < latent_video_overlay + latent_video_geiru_drop:
        av_latent_prev = None
    if av_latent_next is None or av_latent_next["samples"].unbind()[0].shape[av_latent_next["samples"].unbind()[0].ndim - 3] < latent_video_overlay:
        av_latent_next = None
    if av_latent_prev is None and av_latent_next is None and audio_latent_locked is None:
        return av_latent, img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise
    
    av_latent_prev_tail = None
    if av_latent_prev is not None:
        _, av_latent_prev_tail, _, _, _, _, _, _ = _AVLatentSlice(av_latent_prev, -(latent_video_overlay + latent_video_geiru_drop), 0)
        av_latent_prev_tail, _, _, _, _, _, _, _ = _AVLatentSlice(av_latent_prev_tail, latent_video_overlay, 0)
        av_samples_prev_tail = av_latent_prev_tail["samples"].unbind()
        video_samples_prev_tail = av_samples_prev_tail[0]
        audio_samples_prev_tail = av_samples_prev_tail[-1]
        if audio_samples_prev_tail.shape[audio_samples_prev_tail.ndim - 1] != latent_audio_overlay:
            audio_samples_prev_tail, _ = _Fit_Audio_Samples_By_Length(audio_samples_prev_tail, latent_audio_overlay, audio_samples_prev_tail.ndim - 1)
            av_latent_prev_tail["samples"] = comfy.nested_tensor.NestedTensor((video_samples_prev_tail, audio_samples_prev_tail))

    av_latent_next_head = None
    if av_latent_next is not None:
        av_latent_next_head, _, _, _, _, _, _, _ = _AVLatentSlice(av_latent_next, latent_video_overlay, 0)
        av_samples_next_head = av_latent_next_head["samples"].unbind()
        video_samples_next_head = av_samples_next_head[0]
        audio_samples_next_head = av_samples_next_head[-1]
        if audio_samples_next_head.shape[audio_samples_next_head.ndim - 1] != latent_audio_overlay:
            audio_samples_next_head, _ = _Fit_Audio_Samples_By_Length(audio_samples_next_head, latent_audio_overlay, audio_samples_next_head.ndim - 1)
            av_latent_next_head["samples"] = comfy.nested_tensor.NestedTensor((video_samples_next_head, audio_samples_next_head))


    av_samples = av_latent["samples"].unbind()
    video_samples = av_samples[0]
    audio_samples = av_samples[-1]
    video_samples_frames = av_samples[0].shape[av_samples[0].ndim - 3]
    audio_samples_frames = math.floor((math.ceil((video_samples_frames % 5) / 5) * ((video_samples_frames % 5) * 4  - 3) + math.floor(video_samples_frames / 5) * 17) / _VIDEO_FPS * _AUDIO_HZ + 0.5)
    audio_samples, _ = _Fit_Audio_Samples_By_Length(audio_samples, audio_samples_frames, audio_samples.ndim - 1)
    av_latent_out = av_latent.copy()
    av_latent_out["samples"] = comfy.nested_tensor.NestedTensor((video_samples, audio_samples))

    if av_latent_prev_tail is not None:
        _, av_latent_mid, _, _, _, _, _, _ = _AVLatentSlice(av_latent_out, latent_video_overlay, 0)
        av_latent_out, _, _, _ = _AVLatentConcat(av_latent_prev_tail, av_latent_mid, 0, 0)
    if av_latent_next_head is not None:
        av_latent_mid, av_latent_mid_tail, _, _, _, _, _, _ = _AVLatentSlice(av_latent_out,  -(latent_video_overlay + latent_video_geiru_drop), 0)
        _, av_latent_mid_tail, _, _, _, _, _, _ = _AVLatentSlice(av_latent_mid_tail, latent_video_overlay, 0)
        av_latent_mid_tail, _, _, _ = _AVLatentConcat(av_latent_next_head, av_latent_mid_tail, 0, 0)
        av_latent_out, _, _, _ = _AVLatentConcat(av_latent_mid, av_latent_mid_tail, 0, 0)

    av_samples_out = av_latent_out["samples"].unbind()
    video_samples_out = av_samples_out[0]
    audio_samples_out = av_samples_out[-1]
    video_noise_mask = torch.ones_like(video_samples_out[:, :1, :, :1, :1], dtype=torch.float32)
    audio_noise_mask = torch.ones_like(audio_samples_out[:, :1, :1, :], dtype=torch.float32)
    if av_latent_prev_tail is not None:
        video_noise_mask[:, :, :latent_video_overlay] = overlay_video_mask_noise
        audio_noise_mask[..., :latent_audio_overlay] = overlay_audio_mask_noise
    if av_latent_next_head is not None:
        video_noise_mask[:, :, (video_samples_frames - latent_video_overlay - latent_video_geiru_drop):(video_samples_frames - latent_video_geiru_drop)] = overlay_video_mask_noise
        audio_noise_mask[..., (audio_samples_frames - latent_audio_overlay_geiru_drop):(audio_samples_frames - latent_audio_overlay_geiru_drop + latent_audio_overlay)] = overlay_audio_mask_noise
    if audio_latent_locked is not None:
        locked_audio_samples_frames = audio_latent_locked["samples"].shape[audio_latent_locked["samples"].ndim - 1]
        locked_audio_samples_frames = min(locked_audio_samples_frames, audio_samples_frames)
        audio_samples_out, _ = _Fit_Audio_Samples_By_Length(audio_latent_locked["samples"], audio_samples_frames, audio_samples_out.ndim - 1)
        audio_noise_mask = torch.ones_like(audio_samples_out[:, :1, :1, :], dtype=torch.float32)
        if fit_locked_audio_length:
            audio_noise_mask[..., :audio_samples_frames] = overlay_audio_mask_noise
        else:
            audio_noise_mask[..., :locked_audio_samples_frames] = overlay_audio_mask_noise
    video_noise_mask = video_noise_mask.expand_as(video_samples_out)
    audio_noise_mask = audio_noise_mask.expand_as(audio_samples_out)

    # av_latent_out = av_latent.copy()
    av_latent_out["samples"] = comfy.nested_tensor.NestedTensor((video_samples_out, audio_samples_out)) 
    av_latent_out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_noise_mask, audio_noise_mask))

    return av_latent_out, img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise

