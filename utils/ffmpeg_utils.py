import os
import shutil
import tempfile
import subprocess


def ffmpeg_exe():
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    return ff

def _ConcatVideoFile(file_list_full_path, video_full_path, complete_audio = None):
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
        print(f"@_ConcatVideo() ffmpeg command: {" ".join(cmd)}")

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
