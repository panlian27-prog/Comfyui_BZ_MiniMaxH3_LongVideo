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
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE. Without it reference images/videos only condition the text encoder."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE. Without it reference audio only conditions the text encoder."),
                BZ_H3MediaSegmentData.Input("segment"),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(display_name="latent"),
                io.Latent.Output(display_name="locked_audio_latent"),
                io.Boolean.Output(display_name="fit_locked_audio_length"),
            ],
        )

    @classmethod
    def execute(cls, segment, clip, vae=None, audio_vae=None) -> io.NodeOutput:
        positive, latent, locked_audio_latent, fit_locked_audio_length = _encode_segment_conditioning(segment_data=segment, clip=clip, vae=vae, audio_vae=audio_vae)
        return io.NodeOutput(positive, latent, locked_audio_latent, fit_locked_audio_length)


NODE_CLASS_MAPPINGS = {
    "BZ_H3SegmentCondition": BZ_H3SegmentCondition,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_H3SegmentCondition": "BZ_H3SegmentCondition",
}
