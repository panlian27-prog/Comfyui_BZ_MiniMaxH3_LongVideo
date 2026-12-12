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
from ..utils.video_utils import _GetVideoFilesFromFolder, _PreviewVideoResult
from ..utils.string_utils import _SaveString
from ..utils.ffmpeg_utils import _ConcatVideoFile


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


NODE_CLASS_MAPPINGS = {
    "BZ_LoadVideoPath": BZ_LoadVideoPath,
    "BZ_ConcatVideoFilesByFFMpeg": BZ_ConcatVideoFilesByFFMpeg,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_LoadVideoPath": "BZ_LoadVideoPath",
    "BZ_ConcatVideoFilesByFFMpeg": "BZ_ConcatVideoFilesByFFMpeg",
}
