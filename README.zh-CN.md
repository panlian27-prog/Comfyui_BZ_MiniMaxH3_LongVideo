# MiniMax H3 Long Video

[English](README.md) | [简体中文](README.zh-CN.md)

用于 MiniMax H3 的长视频生成：

这个节点包提供 H3 专用的节点。

## 节点

- **BZ_H3AVLatentInfo**
  - 用于获取 AV Latent 的信息 。
  - 节点参数如下：
    - av_latent ： MiniMax H3 的 AV Latent 。

- **BZ_H3AVLatentSlice**
  - 用于将 MiniMax H3 的 AV Latent 切片。
  - 节点参数如下：
    - av_latent ： MiniMax H3 的 AV Latent 。
    - index ： AV Latent 的帧索引，会将 AV Latent 切成2片（[0, index-1] 和 [index - overlay, end]）。
    - overlay ： AV Latent 的重叠帧数量，默认为7（等于22个图像帧）。

- **BZ_H3AVLatentConcat**
  - 用于将2个 AV Latent 拼接成1个 AV Latent 。
  - 节点参数如下：
    - av_latent_prev ： 前一个 AV Latent 。
    - av_latent_next ： 后一个 AV Latent 。
    - img_overlay ： 重叠帧数量，默认值为22，最小值为5，数值符合 17n+5 。
    - img_geiru_drop ： 前一个 AV Latent 的尾帧丢弃数量，默认值为0，数值为17的整数倍。
    - overlay_ratio ： 重叠帧的混合系数，默认为1.0。

- **BZ_H3AVLatentPinnedContext**
  - 用于将上一个 AV Latent 的尾部重叠帧 固定(替换)到 当前 AV Latent 的头部重叠帧的位置，并为头部重叠帧添加视频遮罩和音频遮罩。
  - 节点参数如下：
    - av_latent ： 当前 AV Latent 。
    - av_latent_prev ： 前一个 AV Latent 。
    - audio_latent_locked ： 编码后的音频latent，用于锁定音频，可选参数，若不传此参数，则由模型生成音频。
    - img_overlay ： 重叠帧数量，默认值为22，最小值为5，数值符合 17n+5 。
    - img_geiru_drop ： 前一个 AV Latent 的尾帧丢弃数量，默认值为0，数值为17的整数倍。
    - overlay_video_mask_noise ： 视频重叠帧的遮罩强度，默认为0.0，推荐[0.0, 0.1]。
    - overlay_audio_mask_noise ： 音频重叠帧的遮罩强度，默认为0.0。
