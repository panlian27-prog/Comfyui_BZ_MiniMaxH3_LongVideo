#import os
import torch


def _VaeDecodeVideo(vae, samples):
    if samples is None or vae is None:
        return None
    
    images = vae.decode(samples)
    if len(images.shape) == 5: #Combine batches
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images

def _VaeDecodeAudio(vae, samples, audio_sample_rate = 44100):
    if samples is None or vae is None:
        return None
    
    audio = vae.decode(samples).movedim(-1, 1)
    std = torch.std(audio, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    audio /= std

    return {"waveform": audio, "sample_rate": int(audio_sample_rate)}

def _VaeDecodeAV(video_vae, audio_vae, video_samples, audio_samples, audio_sample_rate = 44100):
    images = _VaeDecodeVideo(video_vae, video_samples)
    audio = _VaeDecodeAudio(audio_vae, audio_samples, audio_sample_rate)
    return images, audio
