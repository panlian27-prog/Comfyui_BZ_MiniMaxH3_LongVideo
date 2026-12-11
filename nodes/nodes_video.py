import os
# import math
# import json
# import weakref
# from fractions import Fraction

#import comfy.utils
from typing import Optional
import folder_paths
from comfy_api.latest import ComfyExtension, io, ui, Input, InputImpl, Types
from comfy.cli_args import args


def _preview_video_result(file_name):
    video_path = folder_paths.get_annotated_filepath(file_name)
    video = InputImpl.VideoFromFile(video_path)

    folder_type = io.FolderType.input
    if file_name.endswith("[output]"):
        folder_type = io.FolderType.output
    elif file_name.endswith("[input]"):
        folder_type = io.FolderType.input
    elif file_name.endswith("[temp]"):
        folder_type = io.FolderType.temp
    name, _ = folder_paths.annotated_filepath(file_name)
    subfolder, _, filename = name.replace("\\", "/").rpartition("/")
    result = ui.SavedResult(filename, subfolder, folder_type)
    return video, result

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
        video, result = _preview_video_result(file_name)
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


NODE_CLASS_MAPPINGS = {
    "BZ_LoadVideoPath": BZ_LoadVideoPath,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_LoadVideoPath": "BZ_LoadVideoPath",
}
