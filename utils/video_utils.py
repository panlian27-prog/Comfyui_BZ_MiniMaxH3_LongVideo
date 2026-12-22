import os
import glob
from fractions import Fraction
import folder_paths
from comfy_api.latest import io, ui, InputImpl, Types

from ..utils.define_utils import _VIDEO_FPS, _AUDIO_HZ, _Video_Format_Name, _Video_Codec_Name


def _GetVideoFilesFromFolder(full_dir):
    full_dir = os.path.abspath(full_dir).strip()
    if not os.path.isdir(full_dir):
        raise ValueError(f"_GetVideoFilesFromFolder: video_directory is not a directory: {full_dir}")
    
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv','*.rmvb', '*.wmv', '*.flv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(full_dir, ext)))
    # 排序文件名
    video_files.sort()
    return video_files

def _LoadVideoFromFile(full_file_path):
    full_file_path = os.path.abspath(full_file_path).strip()
    if not os.path.isfile(full_file_path) or not os.path.exists(full_file_path):
        raise ValueError(f"_LoadVideoFromFile: invalid video_file: {full_file_path}")
    
    video = InputImpl.VideoFromFile(full_file_path)
    return video

def _PreviewVideoResult(file_name):
    video_path = folder_paths.get_annotated_filepath(file_name)
    video = _LoadVideoFromFile(video_path)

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

def _GetVideoInfo(video):
    # components = video.get_components()
    # audio = components.audio
    # fps = float(components.frame_rate)
    fps = float(video.get_frame_rate())
    duration = video.get_duration()
    frame_count = video.get_frame_count()
    display_width, display_height = video.get_dimensions()
    bit_depth = video.get_bit_depth()
    color_space = video.get_color_space()
    return fps, duration, frame_count, display_width, display_height, bit_depth, color_space

def _CreateVideo(images, audio, fps, bit_depth, color_space, chroma_subsampling):
    video = InputImpl.VideoFromComponents(
        Types.VideoComponents(images=images, audio=audio, frame_rate=Fraction(fps)),
        bit_depth=bit_depth,
        color_space=color_space,
        chroma_subsampling=chroma_subsampling,
    )
    #video = InputImpl.VideoFromList([video], codec)    
    return video

def _SaveVideoByFolderType(video, folder_type: io.FolderType, filename_prefix, crf: float | None = None, saved_metadata = None):
    if folder_type == io.FolderType.input:
        out_dir = folder_paths.get_input_directory()
        suffix = "[input]"
    elif folder_type == io.FolderType.output:
        out_dir = folder_paths.get_output_directory()
        suffix = "[output]"
    elif folder_type == io.FolderType.temp:
        out_dir = folder_paths.get_temp_directory()
        suffix = "[temp]"
    else:
        raise ValueError(f"_SaveVideoByFolderType: invalid folder_type: {folder_type}")
    
    extension = Types.VideoContainer.get_extension(_Video_Format_Name)
    format=Types.VideoContainer(_Video_Format_Name)
    codec=Types.VideoCodec(_Video_Codec_Name)
    width, height = video.get_dimensions()
    full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, out_dir, width, height)
    file = f"{filename}_{counter:05}_.{extension}"
    output_file_name = f"{filename_prefix}_{counter:05}_.{extension} {suffix}"
    full_file_path = os.path.abspath(os.path.join(full_output_folder, file))
    video.save_to(
        full_file_path,
        format=format,
        codec=codec,
        metadata=saved_metadata,
        crf=crf,
    )
    return output_file_name, full_file_path

def _SaveVideo(video, filename_prefix, crf: float | None = None, saved_metadata = None):
    return _SaveVideoByFolderType(video, io.FolderType.output, filename_prefix, crf, saved_metadata)

def _SaveVideoTemp(video, filename_prefix, crf: float | None = None, saved_metadata = None):
    return _SaveVideoByFolderType(video, io.FolderType.temp, filename_prefix, crf, saved_metadata)

def _CreateAndSaveVideo(images, audio, filename_prefix, fps, crf, bit_depth, color_space, chroma_subsampling, saved_metadata = None):
    video = _CreateVideo(images, audio, fps, bit_depth, color_space, chroma_subsampling)
    output_file_name, full_file_path = _SaveVideo(video, filename_prefix, crf, saved_metadata)
    return output_file_name, full_file_path, video

def _ConcatVideo(videos:list, complete_audio = None):
    codec = Types.VideoCodec(_Video_Codec_Name)
    video = InputImpl.VideoFromList(videos, complete_audio, codec)
    return video

def _ConcatAndSaveVideo(videos:list, complete_audio = None, crf: float | None = None, filename_prefix = "video/ComfyUI", saved_metadata = None):
    video = _ConcatVideo(videos, complete_audio)
    output_file_name, full_file_path = _SaveVideo(video, filename_prefix, crf, saved_metadata)
    return output_file_name, full_file_path, video
