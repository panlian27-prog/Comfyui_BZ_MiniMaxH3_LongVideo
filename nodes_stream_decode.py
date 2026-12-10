import os
import subprocess
import tempfile
import math
import shutil
import numpy as np
import torch

#import comfy.nested_tensor
from comfy.utils import ProgressBar
from typing import Optional
import folder_paths
from fractions import Fraction
from comfy_api.latest import ComfyExtension, io, ui, Input, InputImpl, Types
from comfy.cli_args import args
from .nodes_latent import _GetVideoLatentSizeAndCount, _GetAudioLatentSizeAndCount

_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
# H3's native rate; audio latents run at 40 Hz, hence FRAME_RESCALE 5/3
_VIDEO_FPS = 24.0
_AUDIO_HZ = 40.0

_Video_Format_Name = "mp4"
_Video_Codec_Name = "h264"

def ffmpeg_exe():
    ff = shutil.which("ffmpeg")
    if ff:
        print(ff)
        return ff
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    print(ff)
    return ff

def _concat_clip_video(cache_clip_file_list_full_path, full_file_path, complete_audio = None):
    proc = None
    audio_temp_path = None
    try:
        cmd = [ffmpeg_exe(), "-f", "concat", "-safe", "0", "-i", cache_clip_file_list_full_path]
        if complete_audio is not None:
            #cmd.extend(["-i", complete_audio_file, "-c:v", "copy", "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0", "-shortest"])
            wf = complete_audio["waveform"][0].float().cpu()                      # [C, N]
            fd, audio_temp_path = tempfile.mkstemp(suffix=".f32")
            with os.fdopen(fd, "wb") as f:
                f.write(wf.t().contiguous().numpy().tobytes())
            cmd.extend(["-f", "f32le", "-ar", str(complete_audio["sample_rate"]), "-ac", str(wf.shape[0]), "-i", audio_temp_path,
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-map", "0:v:0", "-map", "1:a:0", "-shortest"])
        else:
            cmd.extend(["-c", "copy"])
        cmd.extend(["-y", full_file_path])
        print(f"@_concat_clip_video() ffmpeg command: {" ".join(cmd)}")

        proc = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8')
        if proc.returncode != 0:
            print(f"Error: {proc.stderr}")
            raise ValueError(f"Error: {proc.stderr}")
        else:
            print(proc.stdout)
    except Exception as e:
        print(f"Error: {e}")
        raise ValueError(f"Error: {e}")
    finally:
        #if proc:
        #    proc.kill()
        if audio_temp_path:
            os.remove(audio_temp_path)

def _save_string(string, filename_prefix="text", file_extension=".txt"):
    output_dir = os.path.abspath(folder_paths.get_output_directory())
    full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, output_dir)
    file = f"{filename}_{counter}_{file_extension}"
    full_file_path = os.path.abspath(os.path.join(full_output_folder, file))
    if os.path.commonpath((output_dir, full_file_path)) != output_dir:
        raise ValueError(f"Refuse to write file outside of output directory: {full_file_path}")
    while os.path.exists(full_file_path):
        counter += 1
        file = f"{filename}_{counter}_{file_extension}"
        full_file_path = os.path.abspath(os.path.join(full_output_folder, file))
    parent_dir = os.path.abspath(os.path.dirname(full_file_path))
    os.makedirs(parent_dir, exist_ok=True)
    
    with open(full_file_path, 'w', encoding="utf-8") as f:
        f.write(string)
    return full_file_path

def _TrimAudioDuration(audio, start_index, duration):
    if audio is None:
        return None
    waveform = audio["waveform"]
    sample_rate = audio["sample_rate"]
    audio_length = waveform.shape[-1]
    if audio_length == 0:
        return audio

    if start_index < 0:
        start_frame = audio_length + int(round(start_index * sample_rate))
    else:
        start_frame = int(round(start_index * sample_rate))
    start_frame = max(0, min(start_frame, audio_length))

    end_frame = start_frame + int(round(duration * sample_rate))
    end_frame = max(0, min(end_frame, audio_length))

    if start_frame >= end_frame:
        raise ValueError("TrimAudioDuration: Start time must be less than end time and be within the audio length.")

    return {"waveform": waveform[..., start_frame:end_frame], "sample_rate": int(sample_rate)}

def _inner_samples_cut(samples, dim, index, amount):
    if "x" in dim:
        dim = samples.ndim - 1
    elif "y" in dim:
        dim = samples.ndim - 2
    elif "t" in dim:
        dim = samples.ndim - 3
    length = samples.shape[dim]

    if index < 0:
        index = length + index
    index = min(max(index, 0), length)
    amount = min(length - index, amount)
    if index >= length:
        index = 0
        amount = 0

    samples_out = torch.narrow(samples, dim, index, amount)
    return samples_out

def _save_video(images, audio, filename_prefix, fps, crf, bit_depth, color_space, chroma_subsampling, saved_metadata = None):
    extension = Types.VideoContainer.get_extension(_Video_Format_Name)
    format=Types.VideoContainer(_Video_Format_Name)
    codec=Types.VideoCodec(_Video_Codec_Name)
    video = InputImpl.VideoFromComponents(
        Types.VideoComponents(images=images, audio=audio, frame_rate=Fraction(fps)),
        bit_depth=bit_depth,
        color_space=color_space,
        chroma_subsampling=chroma_subsampling,
    )
    #video = InputImpl.VideoFromList([video], codec)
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

def _vae_decode_video(vae, samples):
    if samples is None or vae is None:
        return None
    
    images = vae.decode(samples)
    if len(images.shape) == 5: #Combine batches
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images

def _vae_decode_audio(vae, samples, audio_sample_rate = 44100):
    if samples is None or vae is None:
        return None
    
    audio = vae.decode(samples).movedim(-1, 1)
    std = torch.std(audio, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    audio /= std

    return {"waveform": audio, "sample_rate": int(audio_sample_rate)}

def _av_clip_decode(video_vae, audio_vae, video_samples, audio_samples, audio_sample_rate = 44100):
    images = _vae_decode_video(video_vae, video_samples)
    audio = _vae_decode_audio(audio_vae, audio_samples, audio_sample_rate)
    return images, audio


def _av_stream_decode_and_save(av_latent, video_vae, audio_vae, filename_prefix,
                               img_window_frame, img_overlay_frame, fps, crf,
                               bit_depth, color_space, chroma_subsampling, saved_metadata):
    output_file_name, full_file_path = None, None
    audio_sample_rate = 44100
    if audio_vae is not None:
        audio_sample_rate = getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 44100))
        audio_sample_rate = audio_sample_rate if "sample_rate" not in av_latent else av_latent["sample_rate"]
    print(f"audio_sample_rate: {audio_sample_rate} - {type(audio_sample_rate)}")

    fps = min(max(fps, 1.0), 120.0)
    if filename_prefix is None or not isinstance(filename_prefix, str) or not filename_prefix.strip():
        filename_prefix = "video/ComfyUI"
    filename_prefix = filename_prefix.strip()
    img_overlay_frame = math.floor((max(img_overlay_frame, 5) - 5) / 17 + 0.5) * 17 + 5
    img_window_frame = math.floor((max(img_window_frame, img_overlay_frame) - 5) / 17 + 0.5) * 17 + 5
    video_overlay_frame = math.ceil((img_overlay_frame - 5) / 17 * 5 + 2)
    video_window_frame = math.ceil((img_window_frame - 5) / 17 * 5 + 2)
    # audio_overlay_frame = math.floor(img_overlay_frame * _AUDIO_HZ / fps + 0.5)
    audio_window_duration = img_window_frame / fps
    audio_window_frame = math.ceil(audio_window_duration * _AUDIO_HZ)

    video_samples = None
    audio_samples = None
    av_samples = av_latent["samples"]
    if av_samples.is_nested:
        video_samples = av_samples.unbind()[0]
        audio_samples = av_samples.unbind()[-1]
    else:
        video_samples = av_samples
        audio_samples = None
    _, _, video_frames, _, _ = _GetVideoLatentSizeAndCount(video_samples)
    _, _, _, audio_frames = _GetAudioLatentSizeAndCount(audio_samples)
    if audio_frames <= 0:
        audio_samples = None

    if img_window_frame <= img_overlay_frame or video_window_frame >= video_frames:
        images, audio = _av_clip_decode(video_vae, audio_vae, video_samples, audio_samples, audio_sample_rate)
        output_file_name, full_file_path = _save_video(images, audio, filename_prefix, fps, crf, bit_depth, color_space, chroma_subsampling, saved_metadata)
    else:
        output_dir = os.path.abspath(folder_paths.get_output_directory())
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, output_dir)
        cache_clip_prefix = f"{filename_prefix}_{counter:05}/cache_clip"
        cache_clip_file_list_prefix = f"{filename_prefix}_{counter:05}/file_list"
        #full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        extension = Types.VideoContainer.get_extension(_Video_Format_Name)
        file = f"{filename}_{counter:05}_.{extension}"
        output_file_name = f"{filename_prefix}_{counter:05}_.{extension} [output]"
        full_file_path = os.path.abspath(os.path.join(full_output_folder, file))
        # 先创建目录，保持住 metadata
        full_clip_dir_path = os.path.abspath(os.path.join(full_output_folder, f"{filename}_{counter:05}/"))
        if os.path.commonpath((output_dir, full_clip_dir_path)) != output_dir:
            raise ValueError(f"Refuse to write file outside of output directory: {full_file_path}")
        os.makedirs(full_clip_dir_path, exist_ok=True)
        print(f"@_av_stream_decode_and_save() makedirs: {full_clip_dir_path}")
        # 分段解码并存盘，最后合并
        total_count = math.ceil((video_frames - video_overlay_frame) / (video_window_frame - video_overlay_frame)) + 1
        step_count = 0
        pbar = ProgressBar(total_count)
        video_frame_flag = 0
        images_overlay = None
        clip_file_list = []
        while video_frame_flag < video_frames:
            head_video_frame_overlay = 0
            if images_overlay is not None:
                head_video_frame_overlay = video_overlay_frame
            video_frame_index = video_frame_flag - head_video_frame_overlay
            video_frame_flag = video_frame_index + video_window_frame
            step_count += 1
            print(f"@_av_stream_decode_and_save() <decoding> <{step_count} / {total_count}> video_frame_index: {video_frame_index}")

            audio_start_time = video_frame_index / 5 * 17 / fps
            audio_frame_index = math.floor(audio_start_time * _AUDIO_HZ)

            video_clip_samples = _inner_samples_cut(video_samples, "t", video_frame_index, video_window_frame)
            audio_clip_samples = None
            if audio_samples is not None and audio_vae is not None:
                audio_clip_samples = _inner_samples_cut(audio_samples, "x", audio_frame_index, audio_window_frame)
            images, audio = _av_clip_decode(video_vae, audio_vae, video_clip_samples, audio_clip_samples, audio_sample_rate)
            head_images_overlay_count = 0
            if images_overlay is not None:
                head_images_overlay_count = images_overlay.shape[0]
                images[:head_images_overlay_count] = images_overlay
            ### Todo： video refine; need args: head_images_overlay_count, images, audio
            ###
            images_clip = None
            audio_clip = None
            if video_frame_flag < video_frames:
                images_count = images.shape[0]
                images_clip = images[:images_count - img_overlay_frame]
                images_overlay = images[images_count - img_overlay_frame:]
            else:
                images_clip = images
                images_overlay = None
            audio_clip = _TrimAudioDuration(audio, audio_start_time - (audio_frame_index / _AUDIO_HZ), audio_window_duration)
            
            output_clip_file_name, full_clip_file_path = _save_video(images_clip, audio_clip, cache_clip_prefix, fps, crf,
                                                                      bit_depth, color_space, chroma_subsampling, saved_metadata)
            clip_file_list.append(f"file \'{full_clip_file_path}\'")
            pbar.update(1)
        # 合并
        step_count += 1
        print(f"@_av_stream_decode_and_save() <concat> <{step_count} / {total_count}> video_frame_index: {video_frames}")
        complete_audio = _vae_decode_audio(audio_vae, audio_samples, audio_sample_rate)
        str_clip_file_list = "\n".join(clip_file_list)
        cache_clip_file_list_full_path = _save_string(str_clip_file_list, cache_clip_file_list_prefix)
        _concat_clip_video(cache_clip_file_list_full_path, full_file_path, complete_audio)
        pbar.update(1)

    return output_file_name, full_file_path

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


class BZ_H3AV_StreamDecodeAndSave(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BZ_H3AV_StreamDecodeAndSave",
            display_name="BZ_H3AV_StreamDecodeAndSave",
            search_aliases=["decode", "decode av latent", "stream decode av latent"],
            is_output_node=True,
            category = "BZ_H3LongVideo/Video",
            essentials_category="Video Tools",
            description="Stream decode Minimax H3 av latent and save video.",
            inputs=[
                io.Latent.Input("av_latent", tooltip = "The av latent to be decoded."),
                io.Vae.Input("video_vae", tooltip = "The Video VAE model used for decoding the latent."),
                io.Vae.Input("audio_vae", optional=True, tooltip = "The Audio VAE model used for decoding the latent."),
                io.String.Input("filename_prefix", default = "video/ComfyUI"),
                io.Int.Input("img_window_frame", default = 0, min = 0, max = 4096, step = 1, tooltip = "Amount of frames to decode at a time, Must be 17n+5."),
                io.Int.Input("img_overlay_frame", default = 5, min = 5, max = 4096, step = 1, tooltip = "Amount of frames to overlap, Must be 17n+5."),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=1.0),
                io.Float.Input("crf", default=18.0, min=0.0, max=51.0, step=1.0, tooltip="Lower values produce higher quality and larger files."),
                io.Combo.Input(
                    "bit_depth",
                    options=["auto", 8, 10],
                    default="auto",
                    tooltip="Auto uses 8-bit for sRGB and 10-bit for HDR. Explicit 8-bit and 10-bit choices are independent of colorspace.",
                    optional=True,
                ),
                io.Combo.Input(
                    "color_space",
                    options=["sRGB", "HDR", "HDR PQ"],
                    default="sRGB",
                    optional=True,
                    tooltip="Colorspace of the input images. HDR selects BT.2020/HLG and HDR PQ selects BT.2020/PQ.",
                ),
                io.Combo.Input(
                    "chroma_subsampling",
                    options=["auto", "444", "422", "420", "none"],
                    default="auto",
                    optional=True,
                    tooltip="444 keeps full color resolution, 422 halves horizontal color resolution, and 420 halves both axes. Auto uses the codec default. Unsupported choices use the closest supported mode and print a console warning.",
                ),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            outputs=[
                io.Video.Output("video"),
                io.String.Output("output_file_name", tooltip = "The file name of the decoded video in the output directory."),
                io.String.Output("full_file_path", tooltip = "The full path of the decoded video file."),
            ],
        )

    @classmethod
    def execute(cls, av_latent, video_vae, audio_vae = None, filename_prefix = "video/ComfyUI", 
                img_window_frame: int = 0, img_overlay_frame: int = 5, fps: float = 24.0, crf = 18.0, 
                bit_depth: int | str = "auto", color_space: str = "sRGB", chroma_subsampling: str = "auto") -> io.NodeOutput:
        fps = _VIDEO_FPS
        if bit_depth == "auto":
            bit_depth = 10 if color_space in ("HDR", "HDR PQ") else 8
        chroma_subsampling = chroma_subsampling if chroma_subsampling in ("444", "422", "420") else None

        saved_metadata = None
        if not args.disable_metadata:
            metadata = {}
            if cls.hidden.extra_pnginfo is not None:
                metadata.update(cls.hidden.extra_pnginfo)
            if cls.hidden.prompt is not None:
                metadata["prompt"] = cls.hidden.prompt
            if len(metadata) > 0:
                saved_metadata = metadata

        output_file_name, full_file_path = _av_stream_decode_and_save(av_latent, video_vae, audio_vae, filename_prefix,
                                                img_window_frame, img_overlay_frame, fps, crf,
                                                bit_depth, color_space, chroma_subsampling, saved_metadata)
        video, result = _preview_video_result(output_file_name)
        return io.NodeOutput(video, output_file_name, full_file_path, ui=ui.PreviewVideo([result]))


NODE_CLASS_MAPPINGS = {
    "BZ_H3AV_StreamDecodeAndSave": BZ_H3AV_StreamDecodeAndSave,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BZ_H3AV_StreamDecodeAndSave": "BZ_H3AV_StreamDecodeAndSave",
}
