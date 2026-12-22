import os
# import math
# import json
# import weakref
# from fractions import Fraction

#import comfy.utils
#from typing import Optional
import folder_paths
from comfy_api.latest import ComfyExtension, io, ui, Input, InputImpl, Types
from comfy.cli_args import args

from ..utils.define_utils import _Video_Format_Name
from ..utils.video_utils import _GetVideoFilesFromFolder, _GetVideoInfo, _LoadVideoFromFile, _PreviewVideoResult, _SaveVideoTemp
from ..utils.string_utils import _SaveString
from ..utils.ffmpeg_utils import _ConcatVideoFile, _ExtractAudioFromVideo


class BZ_GetVideoInfo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # input_dir = folder_paths.get_input_directory()
        # files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        # files = folder_paths.filter_files_content_types(files, ["video"])
        return io.Schema(
            node_id="BZ_GetVideoInfo",
            search_aliases=["get video info", "video info"],
            display_name="BZ_GetVideoInfo",
            category = "BZ_H3LongVideo/Video",
            essentials_category="Video Tools",
            has_intermediate_output=True,
            inputs=[
                #io.Combo.Input("file", options=sorted(files), upload=io.UploadType.video),
                io.Video.Input("video"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[
                io.Video.Output("video"),
                io.Float.Output("fps"),
                io.Combo.Output("bit_depth"),
                io.Combo.Output("color_space"),
                io.Float.Output("duration", tooltip = "The duration of the video in seconds."),
                io.Int.Output("frame_count", tooltip = "The number of frames in the video."),
                io.Int.Output("display_width", tooltip = "The width of the video in pixels."),
                io.Int.Output("display_height", tooltip = "The height of the video in pixels."),
                
            ],
        )

    @classmethod
    def execute(cls, video) -> io.NodeOutput:
        fps, duration, frame_count, display_width, display_height, bit_depth, color_space = _GetVideoInfo(video)
        return io.NodeOutput(video, fps, bit_depth, color_space, duration, frame_count, display_width, display_height)

class BZ_LoadVideoFullPath(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # input_dir = folder_paths.get_input_directory()
        # files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        # files = folder_paths.filter_files_content_types(files, ["video"])
        return io.Schema(
            node_id="BZ_LoadVideoFullPath",
            search_aliases=["import video", "open video", "preview video", "load video"],
            display_name="BZ_LoadVideoFullPath",
            category = "BZ_H3LongVideo/Video",
            essentials_category="Video Tools",
            has_intermediate_output=True,
            inputs=[
                io.String.Input("full_video_path", default = "C:/Users/Desktop/video.mp4", tooltip="Full path to the video file."),
                io.Boolean.Input("enable_preview", default = False,
                                 tooltip="Enable preview. If enabled, the video file will be copied to the temporary directory of ComfyUI and the video will be displayed."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[
                io.Video.Output(),
            ],
        )

    @classmethod
    def execute(cls, full_video_path, enable_preview = False) -> io.NodeOutput:
        video_path = os.path.abspath(full_video_path)
        video = _LoadVideoFromFile(video_path)
        if enable_preview:
            output_file_name, full_file_path = _SaveVideoTemp(video, "bz_temp_video", None, None)
            video, result = _PreviewVideoResult(output_file_name)
            return io.NodeOutput(video, ui=ui.PreviewVideo([result]))
        else:
            return io.NodeOutput(video, ui=ui.PreviewVideo([ui.SavedResult("", "", io.FolderType.temp)]))

    @classmethod
    def fingerprint_inputs(cls, full_video_path, enable_preview = False):
        video_path = os.path.abspath(full_video_path)
        mod_time = os.path.getmtime(video_path)
        # Instead of hashing the file, we can just use the modification time to avoid
        # rehashing large files.
        return mod_time

    @classmethod
    def validate_inputs(cls, full_video_path, enable_preview = False):
        if full_video_path is None or not isinstance(full_video_path, str):
            return True
        video_path = os.path.abspath(full_video_path)
        if not os.path.isfile(video_path):
            return "Invalid video file: {}".format(full_video_path)

        return True

class BZ_LoadVideoPath(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # input_dir = folder_paths.get_input_directory()
        # files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        # files = folder_paths.filter_files_content_types(files, ["video"])
        return io.Schema(
            node_id="BZ_LoadVideoPath",
            search_aliases=["import video", "open video", "preview video", "load video"],
            display_name="BZ_LoadVideoPath",
            category = "BZ_H3LongVideo/Video",
            essentials_category="Video Tools",
            has_intermediate_output=True,
            inputs=[
                #io.Combo.Input("file", options=sorted(files), upload=io.UploadType.video),
                io.String.Input("file_name", default = "video/ComfyUI_00001_.mp4 [output]",
                                tooltip="Path to the video file. A filename followed by [output] means the file is in the output directory, [temp] means it is in the temp directory, and [input] means it is in the input directory; otherwise, the file is treated as being in the input directory."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[
                io.Video.Output(),
            ],
        )

    @classmethod
    def execute(cls, file_name) -> io.NodeOutput:
        video, result = _PreviewVideoResult(file_name)
        return io.NodeOutput(video, ui=ui.PreviewVideo([result]))

    @classmethod
    def fingerprint_inputs(cls, file_name):
        video_path = folder_paths.get_annotated_filepath(file_name)
        mod_time = os.path.getmtime(video_path)
        # Instead of hashing the file, we can just use the modification time to avoid
        # rehashing large files.
        return mod_time

    @classmethod
    def validate_inputs(cls, file_name):
        if file_name is None or not isinstance(file_name, str):
            return True
        if not folder_paths.exists_annotated_filepath(file_name):
            return "Invalid video file: {}".format(file_name)

        return True

class BZ_ConcatVideoFilesByFFMpeg(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # input_dir = folder_paths.get_input_directory()
        # files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        # files = folder_paths.filter_files_content_types(files, ["video"])
        return io.Schema(
            node_id="BZ_ConcatVideoFilesByFFMpeg",
            search_aliases=["concat video", "merge video"],
            display_name="BZ_ConcatVideoFiles(ffmpeg)",
            category = "BZ_H3LongVideo/Video",
            essentials_category="Video Tools",
            has_intermediate_output=True,
            inputs=[
                #io.Combo.Input("file", options=sorted(files), upload=io.UploadType.video),
                io.String.Input("filename_prefix", default = "video/ComfyUI"),
                io.String.Input("video_directory", default = "C:/Users/Desktop/"),
                io.Audio.Input("completed_audio", optional=True),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[
                io.Video.Output("video"),
                io.String.Output("output_file_name", tooltip = "The file name of the decoded video in the output directory."),
                io.String.Output("full_file_path", tooltip = "The full path of the decoded video file."),
            ],
        )

    @classmethod
    def execute(cls, filename_prefix, video_directory, completed_audio = None) -> io.NodeOutput:
        video_directory = os.path.abspath(video_directory).strip()
        if not os.path.isdir(video_directory):
            raise ValueError(f"video_directory is not a directory: {video_directory}")

        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        extension = Types.VideoContainer.get_extension(_Video_Format_Name)
        output_file_name = f"{filename_prefix}_{counter:05}_.{extension} [output]"
        full_file_path = os.path.abspath(os.path.join(full_output_folder, f"{filename}_{counter:05}_.{extension}"))

        video_files = _GetVideoFilesFromFolder(video_directory)
        video_files_list = []
        for v_file in video_files:
            video_files_list.append(f"file \'{v_file}\'")
        str_file_list = "\n".join(video_files_list)
        file_list_full_path = _SaveString(str_file_list, f"{filename_prefix}_{counter:05}")
        _ConcatVideoFile(file_list_full_path, full_file_path, completed_audio)
        
        video, result = _PreviewVideoResult(output_file_name)
        return io.NodeOutput(video, output_file_name, full_file_path, ui=ui.PreviewVideo([result]))

class BZ_GetAudioFromVideoByFFMpeg(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_GetAudioFromVideoByFFMpeg",
            search_aliases=["Get Audio From Video"],
            display_name="BZ_GetAudioFromVideo(ffmpeg)",
            category = "BZ_H3LongVideo/Video",
            essentials_category="Video Tools",
            inputs=[
                io.String.Input("full_video_path", default = "C:/Users/Desktop/video.mp4", tooltip="Full path to the video file."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
            outputs=[
                io.Audio.Output("audio"),
            ],
        )

    @classmethod
    def execute(cls, full_video_path) -> io.NodeOutput:
        full_video_path = os.path.abspath(full_video_path).strip()
        if not os.path.isfile(full_video_path):
            raise ValueError(f"Invalid  full_video_path: {full_video_path}")

        audio = _ExtractAudioFromVideo(full_video_path)
        return io.NodeOutput(audio)


NODE_CLASS_MAPPINGS = {
    "BZ_GetVideoInfo": BZ_GetVideoInfo,
    "BZ_LoadVideoFullPath": BZ_LoadVideoFullPath,
    "BZ_LoadVideoPath": BZ_LoadVideoPath,
    "BZ_ConcatVideoFilesByFFMpeg": BZ_ConcatVideoFilesByFFMpeg,
    "BZ_GetAudioFromVideoByFFMpeg": BZ_GetAudioFromVideoByFFMpeg,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_GetVideoInfo": "BZ_GetVideoInfo",
    "BZ_LoadVideoFullPath": "BZ_LoadVideoFullPath",
    "BZ_LoadVideoPath": "BZ_LoadVideoPath",
    "BZ_ConcatVideoFilesByFFMpeg": "BZ_ConcatVideoFiles(ffmpeg)",
    "BZ_GetAudioFromVideoByFFMpeg": "BZ_GetAudioFromVideo(ffmpeg)",
}
