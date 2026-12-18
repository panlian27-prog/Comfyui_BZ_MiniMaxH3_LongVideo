import nodes
from comfy_api.latest import io

from .utils_media_group import (
    BZ_H3MediaSegmentData, 
    BZ_H3MediaPlannerData, 
    )
from .utils_mmh3_exec import (
    _encode_segment_conditioning,
    )


class BZ_H3SegmentCondition(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3SegmentCondition",
            search_aliases=["H3 Segment Condition", "H3 Segment Encode"],
            display_name="BZ_H3SegmentCondition",
            category = "BZ_H3LongVideo/MiniMaxH3",
            inputs=[
                BZ_H3MediaSegmentData.Input("segment"),
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE. Without it reference images/videos only condition the text encoder."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE. Without it reference audio only conditions the text encoder."),
                io.DynamicCombo.Input(
                    "override_settings",
                    options=[
                        io.DynamicCombo.Option("keep", []),
                        io.DynamicCombo.Option("override",
                            [
                                io.Int.Input("video_width", default=480, min=64, max=nodes.MAX_RESOLUTION, step=32, tooltip="Override video width."),
                                io.Int.Input("video_height", default=864, min=64, max=nodes.MAX_RESOLUTION, step=32, tooltip="Override video height."),
                                io.String.Input("prompt", default="", multiline=True, tooltip="Override prompt."),
                            ],
                        ),
                    ],
                    tooltip="Tools for merging videos: comfyui or ffmpeg. use the ffmpeg tool to merge the videos, segments are saved to disk first, and then merge them without loss, using lower memory; use the ComfyUI's built-in video merging feature, using higher memory.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(display_name="latent"),
                io.Latent.Output(display_name="locked_audio_latent"),
                io.Boolean.Output(display_name="fit_locked_audio_length"),
            ],
        )

    @classmethod
    def execute(cls, segment, clip, vae=None, audio_vae=None, override_settings: dict = None) -> io.NodeOutput:
        is_override_settings = False
        override_width = 0
        override_height = 0
        override_prompt = ""
        override_mode = "keep" if override_settings is None else override_settings.get("override_settings", "keep")
        if override_mode == "override":
            is_override_settings = True
            override_width = override_settings.get("video_width", 480)
            override_height = override_settings.get("video_height", 864)
            override_prompt = override_settings.get("prompt", "")

        positive, latent, locked_audio_latent, fit_locked_audio_length = _encode_segment_conditioning(segment_data=segment, clip=clip, vae=vae, audio_vae=audio_vae,
            is_override_settings=is_override_settings, override_width=override_width, override_height=override_height, override_prompt=override_prompt)
        return io.NodeOutput(positive, latent, locked_audio_latent, fit_locked_audio_length)


NODE_CLASS_MAPPINGS = {
    "BZ_H3SegmentCondition": BZ_H3SegmentCondition,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_H3SegmentCondition": "BZ_H3SegmentCondition",
}
