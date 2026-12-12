import os
import glob
from fractions import Fraction
import folder_paths
from comfy_api.latest import io, ui, InputImpl, Types

from ..utils.define_utils import _VIDEO_FPS, _AUDIO_HZ, _Video_Format_Name, _Video_Codec_Name


def _GetVideoFilesFromFolder(dir):
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv','*.rmvb', '*.wmv', '*.flv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(dir, ext)))
    # 排序文件名
    video_files.sort()
    return video_files

def _PreviewVideoResult(file_name):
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

def _CreateVideo(images, audio, fps, bit_depth, color_space, chroma_subsampling):
    video = InputImpl.VideoFromComponents(
        Types.VideoComponents(images=images, audio=audio, frame_rate=Fraction(fps)),
        bit_depth=bit_depth,
        color_space=color_space,
        chroma_subsampling=chroma_subsampling,
    )
    #video = InputImpl.VideoFromList([video], codec)    
    return video

def _SaveVideo(video, filename_prefix, crf, saved_metadata = None):
    extension = Types.VideoContainer.get_extension(_Video_Format_Name)
    format=Types.VideoContainer(_Video_Format_Name)
    codec=Types.VideoCodec(_Video_Codec_Name)
    width, height = video.get_dimensions()
    full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory(), width, height)
    file = f"{filename}_{counter:05}_.{extension}"
    output_file_name = f"{filename_prefix}_{counter:05}_.{extension} [output]"
    full_file_path = os.path.abspath(os.path.join(full_output_folder, file))
    video.save_to(
        full_file_path,
        format=format,
        codec=codec,
        metadata=saved_metadata,
        crf=crf,
    )
    return output_file_name, full_file_path
    # return io.NodeOutput(video, ui=ui.PreviewVideo([ui.SavedResult(file, subfolder, io.FolderType.output)]))

def _CreateAndSaveVideo(images, audio, filename_prefix, fps, crf, bit_depth, color_space, chroma_subsampling, saved_metadata = None):
    video = _CreateVideo(images, audio, fps, bit_depth, color_space, chroma_subsampling)
    output_file_name, full_file_path = _SaveVideo(video, filename_prefix, crf, saved_metadata)
    return output_file_name, full_file_path, video

def _ConcatVideo(videos:list, complete_audio = None):
    codec = Types.VideoCodec(_Video_Codec_Name)
    video = InputImpl.VideoFromList(videos, complete_audio, codec)
    return video

def _ConcatAndSaveVideo(videos:list, complete_audio = None, crf = 18.0, filename_prefix = "video/ComfyUI", saved_metadata = None):
    video = _ConcatVideo(videos, complete_audio)
    output_file_name, full_file_path = _SaveVideo(video, filename_prefix, crf, saved_metadata)
    return output_file_name, full_file_path, video
