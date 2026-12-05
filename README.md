# MiniMax H3 Long Video

[English](README.md) | [简体中文](README.zh-CN.md)

Long video generation for MiniMax H3:

This node pack provides nodes dedicated to H3.

## Nodes

- **BZ_H3AVLatentSlice**
  - Slices the AV Latent of MiniMax H3.
  - Node parameters:
    - av_latent: The AV Latent of MiniMax H3.
    - index: Frame index of the AV Latent. The AV Latent is split into two slices ([0, index-1] and [index - overlay, end]).
    - overlay: Number of overlapping frames in the AV Latent. Defaults to 7 (equivalent to 22 image frames).

- **BZ_H3AVLatentConcat**
  - Concatenates two AV Latents into one AV Latent.
  - Node parameters:
    - av_latent_prev: The previous AV Latent.
    - av_latent_next: The next AV Latent.
    - overlay: Number of overlapping frames between the two AV Latents. Defaults to 7 (equivalent to 22 image frames).
    - overlay_ratio: Blending coefficient for the overlapping frames. Defaults to 1.0.

- **BZ_H3AVLatentPinnedContext**
  - Pins (replaces) the tail overlapping frames of the previous AV Latent into the head overlapping frame positions of the current AV Latent, and adds a video mask and an audio mask to the head overlapping frames.
  - Node parameters:
    - av_latent: The current AV Latent.
    - av_latent_prev: The previous AV Latent.
    - overlay: Number of overlapping frames between the two AV Latents. Defaults to 7 (equivalent to 22 image frames).
    - overlay_video_mask_noise: Mask strength for the video overlapping frames. Defaults to 0.0; recommended range [0.0, 0.1].
    - overlay_audio_mask_noise: Mask strength for the audio overlapping frames. Defaults to 0.0.

- **BZ_H3AVLatentInfo**
  - Retrieves information about the AV Latent.
  - Node parameters:
    - av_latent: The AV Latent of MiniMax H3.
