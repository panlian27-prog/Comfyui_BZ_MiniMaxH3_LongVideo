import torch
import comfy.audio as comfy_audio


def _match_audio_sample_rates(waveform_1, sample_rate_1, waveform_2, sample_rate_2):
    if sample_rate_1 != sample_rate_2:
        if sample_rate_1 > sample_rate_2:
            waveform_2 = comfy_audio.resample(waveform_2, sample_rate_2, sample_rate_1)
            output_sample_rate = sample_rate_1
        else:
            waveform_1 = comfy_audio.resample(waveform_1, sample_rate_1, sample_rate_2)
            output_sample_rate = sample_rate_2
    else:
        output_sample_rate = sample_rate_1
    return waveform_1, waveform_2, output_sample_rate

def _GetAudioLength(audio):
    if audio is None:
        return 0
    waveform = audio["waveform"]
    sample_rate = audio["sample_rate"]
    audio_length = waveform.shape[-1]
    if audio_length == 0:
        return 0
    return audio_length * 1.0 / sample_rate

def _CreateEmptyAudio(duration, sample_rate = 44100, channels = 2):
    duration = max(duration, 0.0)
    sample_rate = min(max(sample_rate, 1), 192000)
    channels = min(max(channels, 1), 2)    
    num_samples = int(round(duration * sample_rate))
    waveform = torch.zeros((1, channels, num_samples), dtype=torch.float32)
    return {"waveform": waveform, "sample_rate": sample_rate}

def _ConcatAudio(audio1, audio2, direction = 'after'):
    if audio2 is None:
        return audio1
    if audio1 is None:
        return audio2
    
    waveform_1 = audio1["waveform"]
    waveform_2 = audio2["waveform"]
    sample_rate_1 = audio1["sample_rate"]
    sample_rate_2 = audio2["sample_rate"]

    if waveform_1.shape[1] == 1:
        waveform_1 = waveform_1.repeat(1, 2, 1)
    if waveform_2.shape[1] == 1:
        waveform_2 = waveform_2.repeat(1, 2, 1)

    waveform_1, waveform_2, output_sample_rate = _match_audio_sample_rates(waveform_1, sample_rate_1, waveform_2, sample_rate_2)

    if direction == 'after':
        concatenated_audio = torch.cat((waveform_1, waveform_2), dim=2)
    elif direction == 'before':
        concatenated_audio = torch.cat((waveform_2, waveform_1), dim=2)

    return {"waveform": concatenated_audio, "sample_rate": output_sample_rate}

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

def _PadAudio(audio, duration):
    if audio is None or duration <= 0:
        return audio
    
    waveform = audio["waveform"]
    sample_rate = audio["sample_rate"]
    empty_audio = _CreateEmptyAudio(duration, sample_rate)
    new_audio = _ConcatAudio(audio, empty_audio)
    return new_audio

def _FitAudioLength(audio, length):
    if audio is None:
        return audio
    length = max(length, 0.0)
    audio_length = _GetAudioLength(audio)
    if audio_length == length:
        return audio
    elif audio_length > length:
        return _TrimAudioDuration(audio, 0, length)
    else:
        return _PadAudio(audio, length - audio_length)

