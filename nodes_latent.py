import torch
import math
import nodes
import comfy.utils
from comfy_api.latest import ComfyExtension, io

_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
# H3's native rate; audio latents run at 40 Hz, hence FRAME_RESCALE 5/3
_VIDEO_FPS = 24
_AUDIO_HZ = 40.0

def _GetVideoLatentSizeAndCount(samples):
    if samples.ndim == 5:
        batch_size, channels, frames, height, width = samples.shape
    else:
        batch_size, channels, height, width = samples.shape
        frames = 1

    return batch_size, channels, frames, height, width

def _GetAudioLatentSizeAndCount(samples):
    if samples.ndim == 4:
        batch_size, latent_channels, audio_channels, length = samples.shape
    else:
        batch_size, latent_channels, length = samples.shape
        audio_channels = 1

    return batch_size, latent_channels, audio_channels, length

def _AVLatentInfo(av_latent):    
    latents = av_latent["samples"].unbind()
    video_samples = latents[0]
    audio_samples = latents[-1]
    video_batch_size, video_channels, video_frames, video_height, video_width = _GetVideoLatentSizeAndCount(video_samples)
    audio_batch_size, audio_latent_channels, audio_channels, audio_length = _GetAudioLatentSizeAndCount(audio_samples)
    
    masks = av_latent.get("noise_mask", None)
    if masks is None:
        video_noise_mask = torch.ones_like(video_samples[:, :1, :, :1, :1], dtype=torch.float32)
        video_noise_mask = video_noise_mask.expand_as(video_samples)
        audio_noise_mask = torch.ones_like(audio_samples[:, :1, :1, :], dtype=torch.float32)
        audio_noise_mask = audio_noise_mask.expand_as(audio_samples)
        masks = comfy.nested_tensor.NestedTensor((video_noise_mask, audio_noise_mask))

    masks = masks.unbind()
    video_noise_mask = masks[0]
    audio_noise_mask = masks[1]
    return av_latent, video_batch_size, video_channels, video_frames, video_width, video_height, audio_batch_size, audio_latent_channels, audio_channels, audio_length, video_noise_mask, audio_noise_mask

def _AVLatent_Fit_Audio_by_Length(audio_samples, length, dim):
    if audio_samples.shape[dim] > length:
        audio_samples = audio_samples.narrow(dim, 0, length)
    else:
        pad = torch.zeros_like(audio_samples.narrow(dim, 0, 1)).repeat(
            [length - audio_samples.shape[dim] if i == dim else 1 for i in range(audio_samples.ndim)])
        audio_samples = torch.cat([audio_samples, pad], dim=dim)
    return audio_samples

def _AVLatent_Fit_Audio(reference, audio, noise_mask):
    """Trim or zero-pad the audio stream to the length of the one it replaces.

    The padded tail is left unmasked so the model generates it, which is what a
    clip shorter than the video should do.
    """
    dims = [i for i in range(reference.ndim) if reference.shape[i] != audio.shape[i]]
    if len(dims) == 0:
        return audio, noise_mask
    if len(dims) > 1 or dims[0] < 2:
        raise ValueError("audio latent {} cannot be fitted to {}".format(tuple(audio.shape), tuple(reference.shape)))

    dim, length = dims[0], reference.shape[dims[0]]
    if noise_mask is not None:  # masks carry their own shape until sampling resizes them
        noise_mask = comfy.utils.reshape_mask(noise_mask, audio.shape)

    if audio.shape[dim] > length:
        audio = audio.narrow(dim, 0, length)
        if noise_mask is not None:
            noise_mask = noise_mask.narrow(dim, 0, length)
    else:
        pad = torch.zeros_like(audio.narrow(dim, 0, 1)).repeat(
            [length - audio.shape[dim] if i == dim else 1 for i in range(audio.ndim)])
        audio = torch.cat([audio, pad], dim=dim)
        if noise_mask is not None:
            noise_mask = torch.cat([noise_mask, torch.ones_like(pad)], dim=dim)
    return audio, noise_mask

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
        audio_samples, audio_noise_mask = _AVLatent_Fit_Audio(streams[1], audio_samples, audio_noise_mask)

    if video_noise_mask is not None or audio_noise_mask is not None:
        if video_noise_mask is None:
            video_noise_mask = torch.ones_like(video_samples)
        if audio_noise_mask is None:
            audio_noise_mask = torch.ones_like(audio_samples)
        output["noise_mask"] = comfy.nested_tensor.NestedTensor((video_noise_mask, audio_noise_mask))

    output["samples"] = comfy.nested_tensor.NestedTensor((video_samples, audio_samples))

    return output

def _AVLatentSeparate(av_latent):
    latents = av_latent["samples"].unbind()
    video_latent = av_latent.copy()
    video_latent["samples"] = latents[0]
    audio_latent = av_latent.copy()
    audio_latent["samples"] = latents[1]
    if "noise_mask" in av_latent:
        masks = av_latent["noise_mask"]
        if masks is not None:
            masks = masks.unbind()
            video_latent["noise_mask"] = masks[0]
            audio_latent["noise_mask"] = masks[1]
    return video_latent, audio_latent

def _reshape_latent_to(target_shape, latent, repeat_batch=True):
    if latent.shape[1:] != target_shape[1:]:
        latent = comfy.utils.common_upscale(latent, target_shape[-1], target_shape[-2], "bilinear", "center")
    if repeat_batch:
        return comfy.utils.repeat_to_batch_size(latent, target_shape[0])
    else:
        return latent

def _LatentInterpolate(samples1, samples2, ratio):
    samples_out = samples1.copy()

    s1 = samples1["samples"]
    s2 = samples2["samples"]

    s2 = _reshape_latent_to(s1.shape, s2)

    m1 = torch.linalg.vector_norm(s1, dim=(1))
    m2 = torch.linalg.vector_norm(s2, dim=(1))

    s1 = torch.nan_to_num(s1 / m1)
    s2 = torch.nan_to_num(s2 / m2)

    t = (s1 * ratio + s2 * (1.0 - ratio))
    mt = torch.linalg.vector_norm(t, dim=(1))
    st = torch.nan_to_num(t / mt)

    samples_out["samples"] = st * (m1 * ratio + m2 * (1.0 - ratio))
    return samples_out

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
    img_overlay = max(math.floor((img_overlay - 5) / 17 + 0.5), 0) * 17 + 5
    img_geiru_drop = max(math.floor(img_geiru_drop / 17 + 0.5), 0) * 17
    latent_video_overlay = math.floor((img_overlay - 5) / 17) * 5 + 2
    latent_video_geiru_drop = math.floor(img_geiru_drop / 17) * 5
    latent_audio_overlay = math.floor(img_overlay / _VIDEO_FPS * _AUDIO_HZ + 0.5)
    overlay_ratio = min(max(overlay_ratio, 0.0), 1.0)

    _, av_latent_prev_tail, _, _, video_latent_prev_head, _, audio_latent_prev_head, _ = _AVLatentSlice(av_latent_prev, -(latent_video_overlay + latent_video_geiru_drop), 0)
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
        video_latent_overlay = _LatentInterpolate(video_latent_prev_tail, video_latent_next_head, overlay_ratio)
        audio_latent_overlay = _LatentInterpolate(audio_latent_prev_tail, audio_latent_next_head, overlay_ratio)

    video_latent_out = video_latent_prev_head.copy()
    video_latent_out["samples"] = torch.cat((video_latent_prev_head["samples"], video_latent_overlay["samples"], video_latent_next_tail["samples"]), dim=-3)
    audio_latent_out = audio_latent_prev_head.copy()
    audio_latent_out["samples"] = torch.cat((audio_latent_prev_head["samples"], audio_latent_overlay["samples"], audio_latent_next_tail["samples"]), dim=-1)
    av_latent_out = _AVLatentCombine(video_latent_out, audio_latent_out)
    
    return av_latent_out, img_overlay, img_geiru_drop, overlay_ratio

def _AVLatentPinnedContext(av_latent, av_latent_prev, audio_latent_locked, img_overlay, img_geiru_drop, overlay_video_mask_noise = 0.0, overlay_audio_mask_noise = 0.0):
    img_overlay = max(math.floor((img_overlay - 5) / 17 + 0.5), 0) * 17 + 5
    img_geiru_drop = max(math.floor(img_geiru_drop / 17 + 0.5), 0) * 17
    latent_video_overlay = math.floor((img_overlay - 5) / 17) * 5 + 2
    latent_video_geiru_drop = math.floor(img_geiru_drop / 17) * 5
    latent_audio_overlay = math.floor(img_overlay / _VIDEO_FPS * _AUDIO_HZ + 0.5)
    overlay_video_mask_noise = min(max(overlay_video_mask_noise, 0.0), 1.0)
    overlay_audio_mask_noise = min(max(overlay_audio_mask_noise, 0.0), 1.0)

    av_samples = av_latent["samples"].unbind()
    video_samples_frames = av_samples[0].shape[av_samples[0].ndim - 3]
    audio_samples_frames = math.floor((math.ceil((video_samples_frames % 5) / 5) * ((video_samples_frames % 5) * 4  - 3) + math.floor(video_samples_frames / 5) * 17) / _VIDEO_FPS * _AUDIO_HZ + 0.5)

    _, av_latent_prev_tail, _, _, _, _, _, _ = _AVLatentSlice(av_latent_prev, -(latent_video_overlay + latent_video_geiru_drop), 0)
    _, _, _, _, video_latent_prev_tail, _, audio_latent_prev_tail, _ = _AVLatentSlice(av_latent_prev_tail, latent_video_overlay, 0)
    latent_video_overlay = min(latent_video_overlay, video_latent_prev_tail["samples"].shape[video_latent_prev_tail["samples"].ndim - 3])
    latent_audio_overlay = math.floor((math.ceil((latent_video_overlay % 5) / 5) * ((latent_video_overlay % 5) * 4  - 3) + math.floor(latent_video_overlay / 5) * 17) / _VIDEO_FPS * _AUDIO_HZ + 0.5)
    _, _, _, _, _, video_latent_tail, _, audio_latent_tail = _AVLatentSlice(av_latent, latent_video_overlay, 0)
    
    video_samples = torch.cat((video_latent_prev_tail["samples"], video_latent_tail["samples"]), dim=-3)
    video_noise_mask = torch.ones_like(video_samples[:, :1, :, :1, :1], dtype=torch.float32)
    video_noise_mask[:, :, :latent_video_overlay] = overlay_video_mask_noise
    video_noise_mask = video_noise_mask.expand_as(video_samples)

    audio_samples = None
    if audio_latent_locked is None:
        audio_samples = torch.cat((audio_latent_prev_tail["samples"], audio_latent_tail["samples"]), dim=-1)
    else:
        audio_samples = audio_latent_locked["samples"]
    audio_samples = _AVLatent_Fit_Audio_by_Length(audio_samples, audio_samples_frames, audio_samples.ndim - 1)
    audio_noise_mask = torch.ones_like(audio_samples[:, :1, :1, :], dtype=torch.float32)
    if audio_latent_locked is None:
        audio_noise_mask[..., :latent_audio_overlay] = overlay_audio_mask_noise
        # audio_noise_mask[..., :latent_audio_overlay] = torch.linspace(overlay_audio_mask_noise, 1.0, latent_audio_overlay, dtype=torch.float32)
    else:
        audio_noise_mask[..., :audio_samples_frames] = overlay_audio_mask_noise
    audio_noise_mask = audio_noise_mask.expand_as(audio_samples)

    av_latent_out = av_latent.copy()
    av_latent_out["samples"] = comfy.nested_tensor.NestedTensor((video_samples, audio_samples)) 
    av_latent_out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_noise_mask, audio_noise_mask))

    return av_latent_out, img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise


class BZ_H3AVLatentInfo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3AVLatentInfo",
            display_name = "BZ_H3AVLatentInfo",
            description = "Get minimax h3 av latent info",
            search_aliases=["get latent info", "get latent size and count"],
            category="BZ_H3LongVideo/H3Latent",
            inputs=[
                io.Latent.Input("av_latent", tooltip="AV latent to get info from"),
            ],
            outputs=[
                io.Latent.Output(display_name="av_latent"),
                io.Int.Output(display_name="video_batch_size"),
                io.Int.Output(display_name="video_channels"),
                io.Int.Output(display_name="video_frames"),
                io.Int.Output(display_name="video_width"),
                io.Int.Output(display_name="video_height"),
                io.Int.Output(display_name="audio_batch_size"),
                io.Int.Output(display_name="audio_latent_channels"),
                io.Int.Output(display_name="audio_channels"),
                io.Int.Output(display_name="audio_length"),
                io.Mask.Output(display_name="video_noise_mask"),
                io.Mask.Output(display_name="audio_noise_mask"),
            ],
        )

    @classmethod
    def execute(cls, av_latent) -> io.NodeOutput:
        av_latent, video_batch_size, video_channels, video_frames, video_width, video_height, audio_batch_size, audio_latent_channels, audio_channels, audio_length, video_noise_mask, audio_noise_mask = _AVLatentInfo(av_latent)
        return io.NodeOutput(av_latent, video_batch_size, video_channels, video_frames, video_width, video_height, audio_batch_size, audio_latent_channels, audio_channels, audio_length, video_noise_mask, audio_noise_mask)

class BZ_H3AVLatentSlice(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3AVLatentSlice",
            search_aliases=["crop latent", "slice latent", "extract region"],
            category="BZ_H3LongVideo/H3Latent",
            inputs=[
                io.Latent.Input("av_latent"),
                io.Int.Input("index", default=0, min=-nodes.MAX_RESOLUTION, max=nodes.MAX_RESOLUTION, step=1, tooltip="Frame index of the AV Latent. The AV Latent is split into two slices ([0, index-1] and [index - overlay, end])."),
                io.Int.Input("overlay", default=7, min=0, max=nodes.MAX_RESOLUTION, step=1, tooltip="Number of frames to overlay between the two slices. Defaults to 7 (equivalent to 22 image frames)."),
            ],
            outputs=[
                io.Latent.Output(display_name="head_av_latent"),
                io.Latent.Output(display_name="tail_av_latent"),
                io.Int.Output(display_name="index"),
                io.Int.Output(display_name="overlay"),
            ],
        )

    @classmethod
    def execute(cls, av_latent, index, overlay) -> io.NodeOutput:
        head_out, tail_out, video_index, video_overlay, _, _, _, _ = _AVLatentSlice(av_latent, index, overlay)        
        return io.NodeOutput(head_out, tail_out, video_index, video_overlay)

class BZ_H3AVLatentConcat(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3AVLatentConcat",
            search_aliases=["join latents", "stitch latents"],
            category="BZ_H3LongVideo/H3Latent",
            inputs=[
                io.Latent.Input("av_latent_prev"),
                io.Latent.Input("av_latent_next"),
                io.Int.Input("img_overlay", default=22, min=5, max=nodes.MAX_RESOLUTION, step=1, tooltip = "Number of overlapping frames. Defaults to 22, minimum 5; the value must satisfy 17n+5."),
                io.Int.Input("img_geiru_drop", default=0, min=0, max=nodes.MAX_RESOLUTION, step=17, tooltip = "Number of tail frames dropped from the previous AV Latent. Defaults to 0; the value must be a multiple of 17."),
                io.Float.Input("overlay_ratio", default=1.0, min=0.0, max=1.0, step=0.001, tooltip="Blending coefficient for the overlapping frames. Defaults to 1.0."),
            ],
            outputs=[
                io.Latent.Output(display_name="av_latent"),
                io.Int.Output(display_name="img_overlay"),
                io.Int.Output(display_name="img_geiru_drop"),
            ],
        )

    @classmethod
    def execute(cls, av_latent_prev, av_latent_next, img_overlay, img_geiru_drop, overlay_ratio) -> io.NodeOutput:
        av_latent_out, img_overlay, img_geiru_drop, _ = _AVLatentConcat(av_latent_prev, av_latent_next, img_overlay, img_geiru_drop, overlay_ratio)
        return io.NodeOutput(av_latent_out, img_overlay, img_geiru_drop)

class BZ_H3AVLatentPinnedContext(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3AVLatentPinnedContext",
            search_aliases=["pinned latent", "context latent"],
            category="BZ_H3LongVideo/H3Latent",
            inputs=[
                io.Latent.Input("av_latent"),
                io.Latent.Input("av_latent_prev"),
                io.Latent.Input("audio_latent_locked", optional=True, tooltip="The encoded audio latent used to lock the audio. This is an optional parameter; if it is not provided, the model generates the audio."),
                io.Int.Input("img_overlay", default=22, min=5, max=nodes.MAX_RESOLUTION, step=1, tooltip = "Number of overlapping frames. Defaults to 22, minimum 5; the value must satisfy 17n+5."),
                io.Int.Input("img_geiru_drop", default=0, min=0, max=nodes.MAX_RESOLUTION, step=17, tooltip = "Number of tail frames dropped from the previous AV Latent. Defaults to 0; the value must be a multiple of 17."),
                io.Float.Input("overlay_video_mask_noise", default=0.0, min=0.0, max=1.0, step=0.001, tooltip="Mask strength for the video overlapping frames. Defaults to 0.0; recommended range [0.0, 0.1]."),
                io.Float.Input("overlay_audio_mask_noise", default=0.0, min=0.0, max=1.0, step=0.001, tooltip="Mask strength for the audio overlapping frames. Defaults to 0.0."),
            ],
            outputs=[
                io.Latent.Output(display_name="av_latent"),
                io.Int.Output(display_name="img_overlay"),
                io.Int.Output(display_name="img_geiru_drop"),
            ],
        )

    @classmethod
    def execute(cls, av_latent, av_latent_prev, audio_latent_locked = None, img_overlay = 22, img_geiru_drop = 0, overlay_video_mask_noise = 0.0, overlay_audio_mask_noise = 0.0) -> io.NodeOutput:
        av_latent_out, img_overlay, img_geiru_drop, _, _ = _AVLatentPinnedContext(av_latent, av_latent_prev, audio_latent_locked, img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise)
        return io.NodeOutput(av_latent_out, img_overlay, img_geiru_drop)


NODE_CLASS_MAPPINGS = {
    "BZ_H3AVLatentInfo": BZ_H3AVLatentInfo,
    "BZ_H3AVLatentSlice": BZ_H3AVLatentSlice,
    "BZ_H3AVLatentConcat": BZ_H3AVLatentConcat,
    "BZ_H3AVLatentPinnedContext": BZ_H3AVLatentPinnedContext,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_H3AVLatentInfo": "H3 AV Latent Info(Beizi)",
    "BZ_H3AVLatentSlice": "H3 AV Latent Slice(Beizi)",
    "BZ_H3AVLatentConcat": "H3 AV Latent Concat(Beizi)",
    "BZ_H3AVLatentPinnedContext": "H3 AV Latent PinnedContext(Beizi)",
}
