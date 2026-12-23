import nodes
from comfy_api.latest import io

from ..utils.latent_utils import _GetAVLatentInfo, _AVLatentLineBlend, _AVLatentSlice, _AVLatentConcat, _AVLatentPinnedContext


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
                io.Int.Output(display_name="video_latent_batch_size"),
                io.Int.Output(display_name="video_latent_channels"),
                io.Int.Output(display_name="video_latent_frames"),
                io.Int.Output(display_name="video_latent_width"),
                io.Int.Output(display_name="video_latent_height"),
                io.Int.Output(display_name="audio_latent_batch_size"),
                io.Int.Output(display_name="audio_latent_length"),
                io.Int.Output(display_name="audio_latent_channels"),
                io.Int.Output(display_name="audio_channels"),
                io.Mask.Output(display_name="video_noise_mask"),
                io.Mask.Output(display_name="audio_noise_mask"),
            ],
        )

    @classmethod
    def execute(cls, av_latent) -> io.NodeOutput:
        av_latent, video_batch_size, video_channels, video_frames, video_width, video_height, audio_batch_size, audio_latent_channels, audio_channels, audio_length, video_noise_mask, audio_noise_mask = _GetAVLatentInfo(av_latent)
        return io.NodeOutput(av_latent, video_batch_size, video_channels, video_frames, video_width, video_height, audio_batch_size, audio_length, audio_latent_channels, audio_channels, video_noise_mask, audio_noise_mask)

class BZ_H3AVLatentLinearBlend(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3AVLatentLinearBlend",
            search_aliases=["latents blend", "latents line blend"],
            category="BZ_H3LongVideo/H3Latent",
            inputs=[
                io.Latent.Input("av_latent_prev"),
                io.Latent.Input("av_latent_next"),
                # io.Combo.Input("dim", options=["x", "y", "t"]),
                io.Float.Input("ratio", default=1.0, min=0.0, max=1.0, step=0.001, tooltip="Blending coefficient for the overlapping frames. Defaults to 1.0."),
            ],
            outputs=[
                io.Latent.Output(display_name="av_latent"),
            ],
        )

    @classmethod
    def execute(cls, av_latent_prev, av_latent_next, ratio = 1.0) -> io.NodeOutput:
        av_latent_out = _AVLatentLineBlend(av_latent_prev, av_latent_next, ratio)
        return io.NodeOutput(av_latent_out)

class BZ_H3AVLatentSlice(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3AVLatentSlice",
            search_aliases=["crop latent", "slice latent", "extract region"],
            category="BZ_H3LongVideo/H3Latent",
            inputs=[
                io.Latent.Input("av_latent"),
                io.Int.Input("index", default=0, min=-nodes.MAX_RESOLUTION, max=nodes.MAX_RESOLUTION, step=1, tooltip="Frame index of the AV Latent. The AV Latent is split into two slices ([0, index-1] and [index - overlay, end]); the value must satisfy 5n+2 or be 0."),
                io.Int.Input("overlay", default=7, min=0, max=nodes.MAX_RESOLUTION, step=1, tooltip="Number of frames to overlay between the two slices. Defaults to 7 (equivalent to 22 image frames); the value must satisfy 5n+2 or be 0."),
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
                io.Int.Input("img_overlay", default=22, min=0, max=nodes.MAX_RESOLUTION, step=1, tooltip = "Number of overlapping frames. Defaults to 22; the value must satisfy 17n+5 or be 0."),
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
                io.Latent.Input("av_latent_prev", optional=True),
                io.Latent.Input("av_latent_next", optional=True),
                io.Latent.Input("audio_latent_locked", optional=True, tooltip="The encoded audio latent used to lock the audio. This is an optional parameter; if it is not provided, the model generates the audio."),
                io.Boolean.Input("fit_locked_audio_length", default=False, tooltip="Whether to adjust the length of the locked audio to match the video length. Takes effect when audio_latent_locked is not empty. Defaults to False, if the audio is too short, it is continued/extended; if True, silent audio is padded in when the audio is too short, and that audio is locked."),
                io.Int.Input("img_overlay", default=22, min=5, max=nodes.MAX_RESOLUTION, step=1, tooltip = "Number of overlapping frames. Defaults to 22, minimum 5; the value must satisfy 17n+5."),
                io.Int.Input("img_geiru_drop", default=0, min=0, max=nodes.MAX_RESOLUTION, step=17, tooltip = "Number of tail frames dropped from the previous AV Latent. Defaults to 0; the value must be a multiple of 17."),
                io.Float.Input("overlay_video_mask_noise", default=0.2, min=0.0, max=1.0, step=0.001, tooltip="Mask strength for the video overlapping frames. Defaults to 0.2; recommended range [0.0, 0.45]."),
                io.Float.Input("overlay_audio_mask_noise", default=0.0, min=0.0, max=1.0, step=0.001, tooltip="Mask strength for the audio overlapping frames. Defaults to 0.0."),
            ],
            outputs=[
                io.Latent.Output(display_name="av_latent"),
                io.Int.Output(display_name="img_overlay"),
                io.Int.Output(display_name="img_geiru_drop"),
            ],
        )

    @classmethod
    def execute(cls, av_latent, av_latent_prev = None, av_latent_next = None, audio_latent_locked = None, fit_locked_audio_length = False,
                img_overlay = 22, img_geiru_drop = 0, overlay_video_mask_noise = 0.2, overlay_audio_mask_noise = 0.0) -> io.NodeOutput:
        av_latent_out, img_overlay, img_geiru_drop, _, _ = _AVLatentPinnedContext(av_latent, av_latent_prev, av_latent_next, audio_latent_locked, fit_locked_audio_length,
                                                                                  img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise)
        return io.NodeOutput(av_latent_out, img_overlay, img_geiru_drop)


NODE_CLASS_MAPPINGS = {
    "BZ_H3AVLatentInfo": BZ_H3AVLatentInfo,
    "BZ_H3AVLatentLinearBlend": BZ_H3AVLatentLinearBlend,
    "BZ_H3AVLatentSlice": BZ_H3AVLatentSlice,
    "BZ_H3AVLatentConcat": BZ_H3AVLatentConcat,
    "BZ_H3AVLatentPinnedContext": BZ_H3AVLatentPinnedContext,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_H3AVLatentInfo": "H3 AV Latent Info(Beizi)",
    "BZ_H3AVLatentLinearBlend": "H3 AV Latent LinearBlend(Beizi)",
    "BZ_H3AVLatentSlice": "H3 AV Latent Slice(Beizi)",
    "BZ_H3AVLatentConcat": "H3 AV Latent Concat(Beizi)",
    "BZ_H3AVLatentPinnedContext": "H3 AV Latent PinnedContext(Beizi)",
}
