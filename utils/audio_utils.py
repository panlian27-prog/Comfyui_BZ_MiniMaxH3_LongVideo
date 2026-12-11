
def _TrimAudioDuration(audio, start_time, duration):
    if audio is None:
        return None
    waveform = audio["waveform"]
    sample_rate = audio["sample_rate"]
    audio_length = waveform.shape[-1]
    if audio_length == 0:
        return audio

    if start_time < 0:
        start_frame = audio_length + int(round(start_time * sample_rate))
    else:
        start_frame = int(round(start_time * sample_rate))
    start_frame = max(0, min(start_frame, audio_length))

    end_frame = start_frame + int(round(duration * sample_rate))
    end_frame = max(0, min(end_frame, audio_length))

    if start_frame >= end_frame:
        print("TrimAudioDuration: Start time must be less than end time and be within the audio length.")
        return None

    return {"waveform": waveform[..., start_frame:end_frame], "sample_rate": int(sample_rate)}
