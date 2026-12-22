import os
import shutil
import tempfile
import subprocess

import torch

import folder_paths


def ffmpeg_exe():
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    return ff

def _ConcatVideoFile(file_list_full_path, video_full_path, complete_audio = None):
    video_full_path = os.path.abspath(video_full_path).strip()
    proc = None
    audio_temp_path = None
    try:
        cmd = [ffmpeg_exe(), "-f", "concat", "-safe", "0", "-i", file_list_full_path]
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
        cmd.extend(["-y", video_full_path])
        print(f"_ConcatVideoFile, ffmpeg command: {" ".join(cmd)}")

        proc = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, encoding='utf-8')
        if proc.returncode != 0:
            print(f"_ConcatVideoFile: {proc.stderr}")
            raise ValueError(f"_ConcatVideoFile: {proc.stderr}")
        else:
            print(proc.stdout)
    except Exception as e:
        print(f"_ConcatVideoFile: {e}")
        raise ValueError(f"_ConcatVideoFile: {e}")
    finally:
        #if proc:
        #    proc.kill()
        if audio_temp_path:
            os.remove(audio_temp_path)

def _load_wav_audio(path: str) -> dict:
    try:
        import soundfile as sf  # type: ignore[import]

        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T).unsqueeze(0)
        return {"waveform": waveform, "sample_rate": int(sample_rate)}
    except Exception:
        try:
            import torchaudio  # type: ignore[import]

            waveform, sample_rate = torchaudio.load(path)
            return {"waveform": waveform.unsqueeze(0), "sample_rate": int(sample_rate)}
        except Exception as exc:
            raise RuntimeError("Failed to load extracted audio with soundfile or torchaudio.") from exc


def _ExtractAudioFromVideo(video_full_path: str):
    video_full_path = os.path.abspath(video_full_path).strip()
    if not os.path.isfile(video_full_path) or not os.path.exists(video_full_path):
        raise ValueError(f"_LoadVideoFromFile: invalid video_file: {video_full_path}")
    
    audio = None    
    ffmpeg = ffmpeg_exe()
    tmp_fd, audio_path = tempfile.mkstemp(suffix=".wav", dir=folder_paths.get_temp_directory())
    os.close(tmp_fd)
    cmd = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-loglevel", "error",
        "-i",
        video_full_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        audio_path,
    ]
    print(f"_ExtractAudio, ffmpeg command: {" ".join(cmd)}")
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            print(f"_ExtractAudio: {proc.stderr}")
            raise ValueError(f"_ExtractAudio: {proc.stderr}")
        else:
            print(proc.stdout)
            audio = _load_wav_audio(audio_path)
    except Exception as e:
        print(f"_ExtractAudio: {e}")
        raise ValueError(f"_ExtractAudio: {e}")
    finally:
        try:
            os.unlink(audio_path)
        except OSError:
            pass

    return audio
