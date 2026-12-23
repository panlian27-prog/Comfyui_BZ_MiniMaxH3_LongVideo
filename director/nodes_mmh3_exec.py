import json
import nodes
from comfy_api.latest import io
from comfy.samplers import KSampler
from comfy.cli_args import args

from .utils_media_group import (
    BZ_H3MediaSegmentData, 
    BZ_H3MediaPlannerData, 
    BZ_H3MediaPlannerPartialCfg,
    MediaPlannerPartialCfg,
    )
from .utils_mmh3_exec import (
    _encode_segment_conditioning,
    _sampler_planner,
    )
from ..vendor.utils_h3_latent_upscaler import (
    BZ_H3LatentUpscaleCfg,
    )


def _create_metadata(prompt=None, extra_pnginfo=None) -> dict[str, str]:
    metadata = None
    if not args.disable_metadata:
        prompt_info = ""
        if prompt is not None:
            prompt_info = json.dumps(prompt)
        metadata = {"prompt": prompt_info}
        if extra_pnginfo is not None:
            for x in extra_pnginfo:
                metadata[x] = json.dumps(extra_pnginfo[x])
    return metadata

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

class BZ_H3PlannerSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        _ListSamplers = KSampler.SAMPLERS
        _ListSchedulers = KSampler.SCHEDULERS
        return io.Schema(
            node_id="BZ_H3PlannerSampler",
            search_aliases=["H3 Planner Sampler"],
            display_name="BZ_H3PlannerSampler",
            category = "BZ_H3LongVideo/MiniMaxH3",
            inputs=[
                BZ_H3MediaPlannerData.Input("planner"),
                io.String.Input("filename_prefix", default = "video/H3LongVideo/avlatent"),
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Vae.Input("vae", tooltip="Video VAE."),
                io.Vae.Input("audio_vae", tooltip="Audio VAE."),
                BZ_H3MediaPlannerPartialCfg.Input("planner_partial_cfg", display_name="planner partial config", optional=True, tooltip="Media planner partial config."),
                BZ_H3LatentUpscaleCfg.Input("latent_upscale_cfg", display_name="h3 latent upscale cfg", optional=True, tooltip="Latent upscale config."),
                io.Combo.Input("sampler", options=_ListSamplers, default=_ListSamplers[0], tooltip="Sampler to use."),
                io.Combo.Input("scheduler", options=_ListSchedulers, default=_ListSchedulers[0], tooltip="Schedule to use."),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
                io.Int.Input("steps", default=20, min=1, max=1000, step=1),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            outputs=[
                io.Latent.Output(display_name="av_latent"),
                io.String.Output(display_name="output_file_name"),
                io.String.Output(display_name="full_file_path"),
            ]
        )

    @classmethod
    def execute(cls, planner, filename_prefix, model, clip, vae, audio_vae,
                planner_partial_cfg: MediaPlannerPartialCfg | None = None, latent_upscale_cfg=None, 
                sampler="euler", scheduler="simple", cfg=1.0, steps=20) -> io.NodeOutput:
        saved_metadata = _create_metadata(cls.hidden.prompt, cls.hidden.extra_pnginfo)
        av_latent_out, results, output_file_name, full_file_path = _sampler_planner(planner, filename_prefix, model, clip, vae, audio_vae,
                                                                                   sampler, scheduler, cfg, steps, latent_upscale_cfg,
                                                                                   planner_partial_cfg, saved_metadata)
        
        return io.NodeOutput(av_latent_out, output_file_name, full_file_path)


NODE_CLASS_MAPPINGS = {
    "BZ_H3SegmentCondition": BZ_H3SegmentCondition,
    "BZ_H3PlannerSampler": BZ_H3PlannerSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_H3SegmentCondition": "BZ_H3SegmentCondition",
    "BZ_H3PlannerSampler": "BZ_H3PlannerSampler",
}
