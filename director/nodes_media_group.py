import nodes
from comfy_api.latest import io

from ..utils.define_utils import _VIDEO_FPS, _AUDIO_HZ

from .utils_media_group import (
    MAX_REFERENCE_IMAGES, 
    REF_IMAGE_KEY_PREFIX, 
    MAX_REFERENCE_AUDIOS, 
    REF_AUDIO_KEY_PREFIX, 
    MAX_REFERENCE_VIDEOS, 
    REF_VIDEO_KEY_PREFIX, 
    REF_VIDEO_AUDIO_KEY_PREFIX, 
    REF_IMAGE_SIZE_MODE_MATCH, 
    REF_IMAGE_SIZE_MODE_MAX, 
    DEFAULT_H3_DURATION_SEC, 
    BZ_H3MediaGroup, 
    BZ_H3MediaSegmentData, 
    BZ_H3MediaPlannerData, 
    BZ_H3MediaPlannerPartialCfg,
    MediaPlannerPartialCfg,
    _SEGMENT_ELEMENT_KEYS, 
    _make_r2v_group, 
    _make_i2v_group, 
    _combine_groups,
    _create_media_planner,
    _get_segment_data_from_planner,
    _get_segment_element_from_segment_data,)


class BZ_H3MediaGroupI2V(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3MediaGroupI2V",
            search_aliases=["I2V Media Group", "Make I2V Media Group", "Create I2V Media Group"],
            display_name="BZ_H3MediaGroupI2V",
            category = "BZ_H3LongVideo/Media",
            inputs=[
                io.String.Input("prompt", multiline=True, default="", tooltip="Prompt; use <Picture N> / <Video K> / <Audio J> tags.",),
                io.Float.Input("duration_sec", default=DEFAULT_H3_DURATION_SEC, min=0.708, max=15.0, step=0.1, tooltip="The effective duration of the clip (in seconds), actual duration (in seconds) = (math.round(duration * 24.0 / 17) * 17 + overlay + geirudrop) / 24.0.",),
                io.Image.Input("first_image", optional=True,),
                io.Image.Input("last_image", optional=True,),
            ],
            outputs=[
                BZ_H3MediaGroup.Output("groups"),
                io.Int.Output("groups_count"),
            ],
        )

    @classmethod
    def execute(cls, prompt, duration_sec, first_image = None, last_image = None) -> io.NodeOutput:
        group = _make_i2v_group(
        prompt=prompt,
        duration_sec=duration_sec,
        first_image=first_image,
        last_image=last_image,)
        return io.NodeOutput(group, len(group))

class BZ_H3MediaGroupR2V(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3MediaGroupR2V",
            search_aliases=["R2V Media Group", "Make R2V Media Group", "Create R2V Media Group"],
            display_name="BZ_H3MediaGroupR2V",
            category = "BZ_H3LongVideo/Media",
            inputs=[
                io.String.Input("prompt", multiline=True, default="", tooltip="Prompt; use <Picture N> / <Video K> / <Audio J> tags.",),
                io.Float.Input("duration_sec", default=DEFAULT_H3_DURATION_SEC, min=0.708, max=15.0, step=0.1, tooltip="The effective duration of the clip (in seconds), actual duration (in seconds) = (math.round(duration * 24.0 / 17) * 17 + overlay + geirudrop) / 24.0.",),
                io.Autogrow.Input("ref_images", optional=True, tooltip="Reference images → <Picture N>.",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_image", tooltip="Reference image (→ <Picture N>).",),
                        prefix=REF_IMAGE_KEY_PREFIX, min=0, max=MAX_REFERENCE_IMAGES,
                    ),
                ),
                io.Autogrow.Input("ref_videos", optional=True, tooltip="Reference video frame batches → <Video K>.",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_video", tooltip="Reference video frames (IMAGE batch) → <Video K>.",),
                        prefix=REF_VIDEO_KEY_PREFIX, min=0, max=MAX_REFERENCE_VIDEOS,
                    ),
                ),
                io.Autogrow.Input("ref_video_audios", optional=True, tooltip="Soundtrack paired with the same-numbered reference video.",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_video_audio", tooltip="Audio paired with ref_video_N.",),
                        prefix=REF_VIDEO_AUDIO_KEY_PREFIX, min=0, max=MAX_REFERENCE_VIDEOS,
                    ),
                ),
                io.Autogrow.Input("ref_audios", optional=True, tooltip="Standalone reference audio → <Audio J>.",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_audio", tooltip="Standalone reference audio → <Audio J>.", ),
                        prefix=REF_AUDIO_KEY_PREFIX, min=0, max=MAX_REFERENCE_AUDIOS,
                    ),
                ),
                io.Combo.Input("ref_image_size_mode",
                    options=[REF_IMAGE_SIZE_MODE_MATCH, REF_IMAGE_SIZE_MODE_MAX],
                    default=REF_IMAGE_SIZE_MODE_MATCH,
                ),
            ],
            outputs=[
                BZ_H3MediaGroup.Output("groups"),
                io.Int.Output("groups_count"),
            ],
        )

    @classmethod
    def execute(cls, prompt, duration_sec, ref_images = None, ref_videos = None, ref_video_audios = None, ref_audios = None, ref_image_size_mode = None) -> io.NodeOutput:
        group = _make_r2v_group(
        prompt=prompt,
        duration_sec=duration_sec,
        ref_image_size=ref_image_size_mode,
        ref_images=ref_images,
        ref_videos=ref_videos,
        ref_video_audios=ref_video_audios,
        ref_audios=ref_audios,)
        return io.NodeOutput(group, len(group))

class BZ_H3MediaGroupCombine(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3MediaGroupCombine",
            search_aliases=["Combine Media Group", "Merge Media Group"],
            display_name="BZ_H3MediaGroupCombine",
            category = "BZ_H3LongVideo/Media",
            description=("Combine multiple Media Group outputs into one list."),
            inputs=[
                io.Autogrow.Input(
                    "groups",
                    optional=True,
                    tooltip="Media Group slots. Linking the last empty slot adds another.",
                    template=io.Autogrow.TemplatePrefix(
                        input=BZ_H3MediaGroup.Input("group", tooltip="Media Group (Image to Video or Reference to Video).",),
                        prefix="group_", min=0, max=100,
                    ),
                ),
            ],
            outputs=[
                BZ_H3MediaGroup.Output("groups"),
                io.Int.Output("groups_count"),
            ],
        )

    @classmethod
    def execute(cls, groups = None) -> io.NodeOutput:
        all_groups = _combine_groups(groups)
        return io.NodeOutput(all_groups, len(all_groups))

class BZ_H3MediaPlanner(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3MediaPlanner",
            search_aliases=["Media Planner", "Create Media Planner"],
            display_name="BZ_H3MediaPlanner",
            category = "BZ_H3LongVideo/Media",
            inputs=[
                io.Image.Input("global_video", optional=True, tooltip="Global video frames (IMAGE batch). Optional. If not empty, Used the first video slot(ref_video_0), Slice according to the duration of the media groups. ",),
                io.Audio.Input("global_video_audio", optional=True, tooltip="Global video audio. Optional. If it is empty and the global video is not empty, it will be silent according to the global video duration. If not empty, Used the first video_audio slot(ref_video_audio_0)",),
                io.Audio.Input("global_audio", optional=True, tooltip="Global audio. Optional. If not empty, Used the first audio slot(ref_audio_0), Slice according to the duration of the media groups.",),
                io.Boolean.Input("global_audio_locked", default=False, tooltip="Whether to lock the global audio, commonly used for MV. Defaults to False."),
                io.Boolean.Input("fit_locked_audio_length", default=False, tooltip="Whether to adjust the length of the locked audio to match the video length. Takes effect when locked global audio is not empty. Defaults to False, if the audio is too short, it is continued/extended; if True, silent audio is padded in when the audio is too short, and that audio is locked."),
                BZ_H3MediaGroup.Input("groups", tooltip="Media Groups (Image to Video or Reference to Video).",),

                io.Float.Input("fps", display_name="video fps", default=24.0, min=1.0, max=120.0, step=1.0, tooltip="Video Image Frames per second of the output video. Minimax H3 is fixed at 24.0."),
                io.Float.Input("audio_hz", display_name="audio hz", default=40.0, min=1.0, step=1.0, tooltip="Audio Latent Frames per second of the output video. Minimax H3 is fixed at 40.0."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("video_width", default=480, min=64, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("video_height", default=864, min=64, max=nodes.MAX_RESOLUTION, step=32),
                                
                io.Int.Input("img_overlay", default=22, min=5, max=nodes.MAX_RESOLUTION, step=1, tooltip = "Number of overlapping frames. Defaults to 22, minimum 5; the value must satisfy 17n+5."),
                io.Int.Input("img_geiru_drop", default=0, min=0, max=nodes.MAX_RESOLUTION, step=17, tooltip = "Number of tail frames dropped from the previous AV Latent. Defaults to 0; the value must be a multiple of 17."),
                io.Float.Input("overlay_video_mask_noise", default=0.2, min=0.0, max=1.0, step=0.001, tooltip="Mask strength for the video overlapping frames. Defaults to 0.2; recommended range [0.0, 0.45]."),
                io.Float.Input("overlay_audio_mask_noise", default=0.0, min=0.0, max=1.0, step=0.001, tooltip="Mask strength for the audio overlapping frames. Defaults to 0.0."),
                io.Float.Input("overlay_ratio", default=1.0, min=0.0, max=1.0, step=0.001, tooltip="The blending coefficient of overlapping frames when merging AV Latent. The default value is 1.0."),
            ],
            outputs=[
                BZ_H3MediaPlannerData.Output("planner"),
                io.Int.Output("segments_count"),
                io.Int.Output("total_frame"),
                io.Int.Output("seed"),
            ],
        )

    @classmethod
    def execute(cls, groups, global_video = None, global_video_audio = None, global_audio = None, global_audio_locked = False, fit_locked_audio_length = False, 
                fps = 24.0, audio_hz = 40.0, seed = 0, video_width = 480, video_height = 864,
                img_overlay = 22, img_geiru_drop = 0, overlay_video_mask_noise = 0.2, overlay_audio_mask_noise = 0.0, overlay_ratio = 1.0) -> io.NodeOutput:
        fps = float(_VIDEO_FPS)
        audio_hz = float(_AUDIO_HZ)
        planner, segments_count, total_frame = _create_media_planner(groups, global_video, global_video_audio, global_audio, global_audio_locked, fit_locked_audio_length, 
                fps, audio_hz, seed, video_width, video_height,
                img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise, overlay_ratio)
        return io.NodeOutput(planner, segments_count, total_frame, seed)

class BZ_H3GetSegmentFromPlanner(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3GetSegmentFromPlanner",
            search_aliases=["Segment From Planner", "Get Segment From Planner"],
            display_name="BZ_H3GetSegmentFromPlanner",
            category = "BZ_H3LongVideo/Media",
            inputs=[
                BZ_H3MediaPlannerData.Input("planner"),
                io.Int.Input("segment_index", default=0, min=0, max=nodes.MAX_RESOLUTION),
            ],
            outputs=[
                BZ_H3MediaSegmentData.Output("segment"),
            ],
        )

    @classmethod
    def execute(cls, planner, segment_index = 0) -> io.NodeOutput:
        segment = _get_segment_data_from_planner(planner, segment_index)
        return io.NodeOutput(segment)

class BZ_H3GetSegmentElement(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3GetSegmentElement",
            search_aliases=["Segment Element", "Get Segment Element"],
            display_name="BZ_H3GetSegmentElement",
            category = "BZ_H3LongVideo/Media",
            inputs=[
                BZ_H3MediaSegmentData.Input("segment"),
                io.Combo.Input("element", default=_SEGMENT_ELEMENT_KEYS[0], options=_SEGMENT_ELEMENT_KEYS),
            ],
            outputs=[
                io.AnyType.Output("element"),
            ],
        )

    @classmethod
    def execute(cls, segment, element = _SEGMENT_ELEMENT_KEYS[0]) -> io.NodeOutput:
        element_value = _get_segment_element_from_segment_data(segment, element)
        return io.NodeOutput(element_value)

class BZ_H3GetSegmentInfo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3GetSegmentInfo",
            search_aliases=["Segment Information", "Get Segment Information"],
            display_name="BZ_H3GetSegmentInfo",
            category = "BZ_H3LongVideo/Media",
            inputs=[
                BZ_H3MediaSegmentData.Input("segment"),
            ],
            outputs=[
                BZ_H3MediaSegmentData.Output("segment"),
                io.Int.Output("segment_index"),
                io.Int.Output("frame_index"),
                io.Int.Output("frame_count"),
                io.Float.Output("actual_duration_sec"),
                io.Int.Output("seed"),
                io.String.Output("prompt"),
                io.Int.Output("video_width"),
                io.Int.Output("video_height"),
                io.Int.Output("img_overlay"),
                io.Int.Output("img_geiru_drop"),
                io.Float.Output("overlay_video_mask_noise"),
                io.Float.Output("overlay_audio_mask_noise"),
                io.Float.Output("overlay_ratio"),
            ],
        )

    @classmethod
    def execute(cls, segment) -> io.NodeOutput:
        index = segment["segment_index"]
        frame_index = segment["frame_index"]
        frame_count = segment["frame_count"]
        actual_duration_sec = segment["actual_duration_sec"]
        seed = segment["seed"]
        prompt = segment["prompt"]
        video_width = segment["video_width"]
        video_height = segment["video_height"]
        img_overlay = segment["img_overlay"]
        img_geiru_drop = segment["img_geiru_drop"]
        overlay_video_mask_noise = segment["overlay_video_mask_noise"]
        overlay_audio_mask_noise = segment["overlay_audio_mask_noise"]
        overlay_ratio = segment["overlay_ratio"]
        
        return io.NodeOutput(segment, index, frame_index, frame_count, actual_duration_sec, seed, prompt, video_width, video_height, 
                             img_overlay, img_geiru_drop, overlay_video_mask_noise, overlay_audio_mask_noise, overlay_ratio)

class BZ_H3MediaPlannerPartial(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3MediaPlannerPartial",
            search_aliases=["Media Planner Partial Cfg", "Media Planner Partial Config"],
            display_name="BZ_H3MediaPlannerPartial",
            category = "BZ_H3LongVideo/Media",
            description="Create a partial media planner config." \
            "Selects a subset of media segments from the media plan, for generating part of the media plan or regenerating some media segments." \
            "The segment range is [segment_start, segment_end-1].",
            inputs=[
                io.Latent.Input("av_latent_segment_prev", optional=True, tooltip="The AV latent of the media segment preceding the start segment. Optional."),
                io.Latent.Input("av_latent_segment_prev_high", optional=True, tooltip="The AV latent (high resolution) of the media segment preceding the start segment. Optional."),
                io.Latent.Input("av_latent_segment_next", optional=True, tooltip="The AV latent of the segment at the end. Optional."),
                io.Latent.Input("av_latent_segment_next_high", optional=True, tooltip="The AV latent (high resolution) of the segment at the end. Optional."),
                io.Int.Input("segment_start", default=0, min=0, max=nodes.MAX_RESOLUTION, step = 1, tooltip="Index of the start segment (indexes start at 0, so the first segment has index 0)."),
                io.Int.Input("segment_end", default=-1, min=-nodes.MAX_RESOLUTION, max=nodes.MAX_RESOLUTION, step = 1, tooltip="Index of the end segment (a positive value specifies the index counting forward from the beginning; a negative value specifies the index counting backward from the end)."),
            ],
            outputs=[
                BZ_H3MediaPlannerPartialCfg.Output(display_name="planner partial config"),
            ],
        )

    @classmethod
    def execute(cls, av_latent_segment_prev = None, av_latent_segment_prev_high = None, av_latent_segment_next = None, av_latent_segment_next_high = None,
                segment_start = 0, segment_end = -1) -> io.NodeOutput:
        config = MediaPlannerPartialCfg(
            av_latent_segment_prev=av_latent_segment_prev,
            av_latent_segment_prev_high=av_latent_segment_prev_high,
            av_latent_segment_next=av_latent_segment_next,
            av_latent_segment_next_high=av_latent_segment_next_high,
            segment_start=segment_start,
            segment_end=segment_end,
            )
        return io.NodeOutput(config)


NODE_CLASS_MAPPINGS = {
    "BZ_H3MediaGroupI2V": BZ_H3MediaGroupI2V,
    "BZ_H3MediaGroupR2V": BZ_H3MediaGroupR2V,
    "BZ_H3MediaGroupCombine": BZ_H3MediaGroupCombine,
    "BZ_H3MediaPlanner": BZ_H3MediaPlanner,
    "BZ_H3GetSegmentFromPlanner": BZ_H3GetSegmentFromPlanner,
    "BZ_H3GetSegmentElement": BZ_H3GetSegmentElement,
    "BZ_H3GetSegmentInfo": BZ_H3GetSegmentInfo,
    "BZ_H3MediaPlannerPartial": BZ_H3MediaPlannerPartial,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_H3MediaGroupI2V": "BZ_H3MediaGroupI2V",
    "BZ_H3MediaGroupR2V": "BZ_H3MediaGroupR2V",
    "BZ_H3MediaGroupCombine": "BZ_H3MediaGroupCombine",
    "BZ_H3MediaPlanner": "BZ_H3MediaPlanner",
    "BZ_H3GetSegmentFromPlanner": "BZ_H3GetSegmentFromPlanner",
    "BZ_H3GetSegmentElement": "BZ_H3GetSegmentElement",
    "BZ_H3GetSegmentInfo": "BZ_H3GetSegmentInfo",
    "BZ_H3MediaPlannerPartial": "BZ_H3MediaPlannerPartial",
}
