from comfy_api.latest import io
from comfy.model_patcher import ModelPatcher
from comfy.samplers import KSampler

from .utils_h3_latent_upscaler import (
    BZ_H3LatentUpscaleCfg,
    UpscaleMode,
    UpscaleConfig,
    LatentUpscaleCfg,
    _get_latent_upscale_models_list,
    _create_latent_upscale_2d_cfg,
    _create_latent_upscale_3d_cfg,
    )


class BZ_H3LatentUpscale2dCfg(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        _ListSamplers = KSampler.SAMPLERS
        _ListSchedulers = KSampler.SCHEDULERS
        return io.Schema(
            node_id="BZ_H3LatentUpscale2dCfg",
            search_aliases=["H3 Latent Upscale 2d"],
            display_name="BZ_H3LatentUpscale2dCfg",
            category = "BZ_H3LongVideo/MiniMaxH3",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("sampler", options=_ListSamplers, default=_ListSamplers[0], tooltip="Sampler to use."),
                io.Combo.Input("scheduler", options=_ListSchedulers, default=_ListSchedulers[0], tooltip="Schedule to use."),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
                io.Int.Input("steps", default=20, min=1, max=1000, step=1),
                io.Int.Input("steps_tail", default=6, min=1, max=1000, step=1),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),

                io.Combo.Input("upscale_model_name", options=_get_latent_upscale_models_list(), tooltip="Minimax H3 upscale model."),
                io.DynamicCombo.Input(
                    "mode",
                    tooltip="How the target size is computed.",
                    options=[
                        io.DynamicCombo.Option(UpscaleMode.SCALE_BY, [
                            io.Float.Input("scale", default=2.0, min=1.0, max=4.0, step=0.05, tooltip="Upscale factor."),
                        ]),
                        io.DynamicCombo.Option(UpscaleMode.TARGET_DIMENSIONS, [
                            io.Int.Input("width", default=1280, min=64, max=8192, step=32, tooltip="Target pixel width."),
                            io.Int.Input("height", default=704, min=64, max=8192, step=32, tooltip="Target pixel height.")
                        ]),
                        io.DynamicCombo.Option(UpscaleMode.MEGAPIXELS, [
                            io.Float.Input("megapixels", default=1.0, min=0.1, max=16.0, step=0.1, tooltip="Target megapixels.")
                        ])
                    ],
                ),

                io.Int.Input("sharpness", display_name="Sharpness",
                             default=1, min=1, max=6, step=1,
                             tooltip="1 = most faithful to the reference (softest, lowest MSE); "
                                     "6 = sharpest (most detail, furthest from the exact target). "
                                     "Only models trained with tier conditioning respond. / "
                                     "1 = 最贴近原图（最柔和，MSE 最低）；6 = 最锐（细节最多，偏离精确目标最远）。"
                                     "只对带档位训练的权重生效，旧权重自动忽略。"),
                io.Int.Input("align", default=32, min=32, max=512, step=32,
                             tooltip="Pixel-space alignment. 32 is strictly recommended."),
                # 【2026-11-05】时间分块：选 on 时才出现「分块帧数」，选 off 时该参数消失
                io.DynamicCombo.Input(
                    "temporal_chunking",
                    display_name="Temporal Chunking",
                    tooltip="Chunked inference for long videos to save VRAM. "
                            "chunked = customise frames per chunk; single pass = one forward "
                            "for the whole clip (most VRAM). / "
                            "长视频分块推理以省显存。选 chunked 可自定义每块帧数；选 single pass 则整段一次前向（最费显存）。",
                    # 注意：选项值不要用 "on"/"off" —— DD-Translation 插件会把字面量 "off"
                    # 全局翻成「关闭」，导致下拉里冒中文。这里用不会被翻译的英文词，
                    # 后端同时兼容旧工作流里存的 "on"/"off"。
                    options=[
                        io.DynamicCombo.Option("chunked", [
                            io.Int.Input("chunk_frames", display_name="Frames per chunk",
                                         default=32, min=4, max=256, step=4,
                                         tooltip="Fewer frames per chunk = less VRAM, more chunks. "
                                                 "Each chunk actually forwards this value + 48 frames "
                                                 "(temporal receptive-field context). / "
                                                 "每块的帧数。越小越省显存、块数越多；"
                                                 "单块实际前向帧数 = 该值 + 48（时间感受野上下文），"
                                                 "所以放得下就别调太小。"),
                        ]),
                        io.DynamicCombo.Option("single pass", []),
                    ],
                ),
                io.Boolean.Input("force_unload", default=True,
                                 tooltip="Unload model to CPU after inference to free VRAM for subsequent nodes."),
                io.Combo.Input("device", options=["cuda", "rocm", "cpu"], default="cuda"),
                io.Combo.Input("precision", options=["fp32", "fp16", "bf16"], default="fp16"),
            ],
            outputs=[
                BZ_H3LatentUpscaleCfg.Output(display_name="h3 latent upscale cfg"),
            ],
        )

    @classmethod
    def execute(cls, model: ModelPatcher, sampler: str, scheduler: str, cfg: float, steps: int, steps_tail: int, denoise: float,
                upscale_model_name: str, mode: UpscaleConfig,
                align: int, force_unload: bool,
                device: str, precision: str,
                sharpness: int = 1, temporal_chunking: dict = None) -> io.NodeOutput:
        if upscale_model_name.startswith('('):
            raise ValueError("Please place model files into the latent_upscale_models directory")
        cfg = _create_latent_upscale_2d_cfg(model, sampler, scheduler, cfg, steps, steps_tail, denoise,
                                            upscale_model_name, mode, align, force_unload, device, precision, sharpness, temporal_chunking)
        return io.NodeOutput(cfg)

class BZ_H3LatentUpscale3dCfg(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        _ListSamplers = KSampler.SAMPLERS
        _ListSchedulers = KSampler.SCHEDULERS
        return io.Schema(
            node_id="BZ_H3LatentUpscale3dCfg",
            search_aliases=["H3 Latent Upscale 3d"],
            display_name="BZ_H3LatentUpscale3dCfg",
            category = "BZ_H3LongVideo/MiniMaxH3",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("sampler", options=_ListSamplers, default=_ListSamplers[0], tooltip="Sampler to use."),
                io.Combo.Input("scheduler", options=_ListSchedulers, default=_ListSchedulers[0], tooltip="Schedule to use."),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
                io.Int.Input("steps", default=20, min=1, max=1000, step=1),
                io.Int.Input("steps_tail", default=6, min=1, max=1000, step=1),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),

                io.Combo.Input("upscale_model_name", options=_get_latent_upscale_models_list(), tooltip="Minimax H3 upscale model."),
                io.DynamicCombo.Input(
                    "mode",
                    tooltip="How the target size is computed.",
                    options=[
                        io.DynamicCombo.Option(UpscaleMode.SCALE_BY, [
                            io.Float.Input("scale", default=2.0, min=1.0, max=4.0, step=0.05, tooltip="Upscale factor."),
                        ]),
                        io.DynamicCombo.Option(UpscaleMode.TARGET_DIMENSIONS, [
                            io.Int.Input("width", default=1280, min=64, max=8192, step=32, tooltip="Target pixel width."),
                            io.Int.Input("height", default=704, min=64, max=8192, step=32, tooltip="Target pixel height.")
                        ]),
                        io.DynamicCombo.Option(UpscaleMode.MEGAPIXELS, [
                            io.Float.Input("megapixels", default=1.0, min=0.1, max=16.0, step=0.1, tooltip="Target megapixels.")
                        ])
                    ],
                ),

                io.Int.Input("align", default=32, min=32, max=512, step=32,
                             tooltip="Pixel-space alignment. 32 is strictly recommended."),

                # ---- 推理行为开关组 ----
                io.Boolean.Input("enable_temporal_chunking", default=True,
                                 tooltip="Enable temporal chunking to save VRAM for long videos and fix end-frame flickering."),
                io.Boolean.Input("force_unload", default=True,
                                 tooltip="Unload model to CPU after inference to free VRAM for subsequent nodes. "
                                         "Disable if you run this node repeatedly to avoid reload overhead."),

                # ---- 硬件 / 精度选项组 ----
                io.Combo.Input("device", options=["cuda", "rocm", "cpu"], default="cuda"),
                io.Combo.Input("precision", options=["fp32", "fp16", "bf16"], default="fp16"),
            ],
            outputs=[
                BZ_H3LatentUpscaleCfg.Output(display_name="h3 latent upscale cfg"),
            ],
        )

    @classmethod
    def execute(cls, model: ModelPatcher, sampler: str, scheduler: str, cfg: float, steps: int, steps_tail: int, denoise: float,
                upscale_model_name: str, mode: UpscaleConfig,
                align: int, enable_temporal_chunking: bool, force_unload: bool,
                device: str, precision: str) -> io.NodeOutput:
        if upscale_model_name.startswith('('):
            raise ValueError("Please place model files into the latent_upscale_models directory")
        cfg = _create_latent_upscale_3d_cfg(model, sampler, scheduler, cfg, steps, steps_tail, denoise,
                                            upscale_model_name, mode, align, force_unload, device, precision, enable_temporal_chunking)
        return io.NodeOutput(cfg)


NODE_CLASS_MAPPINGS = {
    "BZ_H3LatentUpscale2dCfg": BZ_H3LatentUpscale2dCfg,
    "BZ_H3LatentUpscale3dCfg": BZ_H3LatentUpscale3dCfg,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_H3LatentUpscale2dCfg": "BZ_H3LatentUpscale2dCfg",
    "BZ_H3LatentUpscale3dCfg": "BZ_H3LatentUpscale3dCfg",
}
