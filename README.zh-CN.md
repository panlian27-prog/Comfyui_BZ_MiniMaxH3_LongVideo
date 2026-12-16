# MiniMax H3 Long Video

[English](README.md) | [简体中文](README.zh-CN.md)

用于 MiniMax H3 的长视频生成：

这个节点包提供 H3 专用的节点。

## 注意事项

- img_geiru_drop 参数
  - 这个参数用于控制 AV Latent 的尾帧丢弃数量，默认值为0，数值为17的整数倍。
  - minimax h3 生成视频的尾部几帧：画质会劣化，音频会静音，在循环生成长视频时，可以丢弃这些帧，从而保证画质不劣化，音频能续接。
  - 若是视频时长较短且有固定的音频时（比如两分钟以内的MV），可以将此参数设置为0；其他时候建议设置为17。


## 节点

- **BZ_H3AVLatentInfo**
  - 用于获取 AV Latent 的信息 。
  - 节点参数如下：
    - av_latent ： MiniMax H3 的 AV Latent 。

- **BZ_H3AVLatentSlice**
  - 用于将 MiniMax H3 的 AV Latent 切片。
  - 节点参数如下：
    - av_latent ： MiniMax H3 的 AV Latent 。
    - index ： AV Latent 的帧索引，会将 AV Latent 切成2片（[0, index-1] 和 [index - overlay, end]），数值符合 5n+2 或 0 。
    - overlay ： AV Latent 的重叠帧数量，默认为7（等于22个图像帧），数值符合 5n+2 或 0 。

- **BZ_H3AVLatentConcat**
  - 用于将2个 AV Latent 拼接成1个 AV Latent 。
  - 节点参数如下：
    - av_latent_prev ： 前一个 AV Latent 。
    - av_latent_next ： 后一个 AV Latent 。
    - img_overlay ： 重叠帧数量，默认值为22，数值符合 17n+5 或者为0。
    - img_geiru_drop ： 前一个 AV Latent 的尾帧丢弃数量，默认值为0，数值为17的整数倍。
    - overlay_ratio ： 重叠帧的混合系数，默认为1.0。

- **BZ_H3AVLatentPinnedContext**
  - MiniMax H3的潜空间上下文工具。
    - 可以将上一个 AV Latent 的尾部重叠帧 固定(替换)到 当前 AVLatent 的头部，并添加视频遮罩和音频遮罩。
    - 可以将下一个 AV Latent 的头部重叠帧 固定(替换)到 当前 AV Latent 的尾部，并添加视频遮罩和音频遮罩。
    - 可以为当前 AV Latent 添加固定音频，并添加音频遮罩。
  - 节点参数如下：
    - av_latent ： 当前 AV Latent 。
    - av_latent_prev ： 上一个 AV Latent ，可选参数。
    - av_latent_next ： 下一个 AV Latent ，可选参数。
    - audio_latent_locked ： 编码后的音频latent，用于锁定音频，可选参数，若不传此参数，则由模型生成音频。
    - fit_locked_audio_length : 是否将锁定音频的长度调整到与视频长度一致，仅audio_latent_locked非空时生效。默认为False，音频长度不足时，续写音频；若为True，音频长度不足时，补上无声音频并锁定。
    - img_overlay ： 重叠帧数量，默认值为22，最小值为5，数值符合 17n+5 。
    - img_geiru_drop ： 前一个 AV Latent 的尾帧丢弃数量，默认值为0，数值为17的整数倍。
    - overlay_video_mask_noise ： 视频重叠帧的遮罩强度，默认为0.0，推荐[0.0, 0.1]。
    - overlay_audio_mask_noise ： 音频重叠帧的遮罩强度，默认为0.0。

- **BZ_SaveH3AVLatent**
  - 用于保存 AV Latent 。
  - 节点参数如下：
    - av_latent ： MiniMax H3 的 AV Latent 。
    - filename_prefix ： AV Latent 文件的保存路径。

- **BZ_LoadH3AVLatent**
  - 从input目录中，加载 AV Latent 文件。
  - 节点参数如下：
    - av_latent ： AV Latent 文件的路径。

- **BZ_LoadH3AVLatentSimple**
  - 从input目录和output目录中，加载 AV Latent 文件。
  - 节点参数如下：
    - av_latent ： AV Latent 文件的路径。

- **BZ_LoadH3AVLatentPath**
  - 从input、output、temp目录中，加载 AV Latent 文件。
  - 节点参数如下：
    - av_latent ： AV Latent 文件的路径。文件名后接[output]表示文件在输出目录中，后接[temp]表示文件在临时目录中，后接[input]表示文件在输入目录中，否则表示文件在输入目录中。

- **BZ_H3AV_StreamDecodeAndSave**
  - 流式解码 AV Latent 到视频：分段解码后，再合并视频。
  - 节点参数如下：
    - av_latent ： 需要解码的 AV Latent 。
    - video_vae ： 视频的 VAE 。
    - audio_vae ： 音频的 VAE ，可选项，若为空，则不会解码音频。
    - filename_prefix ： 视频文件的保存路径。
    - merge_tool ： 使用comfyui或者ffmpeg合并分段视频。
      - comfyui ： 使用 comfyui自带功能 合并视频。
        - segments_to_disk ： 是否将分段视频存盘。默认为True，先分段存盘，后合并(使用较低内存)；若为False，则分段不会存盘，只输出最终视频(使用极高内存，只适用于短视频)。
      - ffmpeg ： 使用 ffmpeg工具 合并视频，先分段存盘，后无损合并，使用较低内存。
    - img_window_frame ： 每次解码的图像帧数，数值符合 17n+5 ；若小于等于img_overlay_frame或者大于等于AVLatent的视频总帧数，则一次性全部解码。
    - img_overlay_frame ： 每次解码的图像重叠帧数，数值符合 17n+5 ，最小值为5。
    - fps ： 视频的帧率，Minimax H3 恒定为24.0 。
    - crf ： 视频质量，数值越小，质量越高，体积越大。
    - bit_depth ： 视频的位深度，sRGB为8，HDR为10。
    - color_space ： 视频的颜色空间（"sRGB", "HDR", "HDR PQ"）。
    - chroma_subsampling ： 视频的色度抽样（"444", "422", "420"）。

- **BZ_LoadVideoPath**
  - 从input、output、temp目录中，加载视频文件。
  - 节点参数如下：
    - file_name ： 视频文件的路径。文件名后接[output]表示文件在输出目录中，后接[temp]表示文件在临时目录中，后接[input]表示文件在输入目录中，否则表示文件在输入目录中。

- **BZ_ConcatVideoFiles(ffmpeg)**
  - 使用ffmpeg工具，将指定文件目录中的所有视频文件 合并成一个视频文件，需要确保这些视频文件的尺寸、编码等等相关参数都一致。
  - 节点参数如下：
    - filename_prefix ： 视频文件的保存路径。
    - video_directory ： 原始视频文件的目录，绝对路径。
    - completed_audio ： 完整音频（可选参数），用于替换掉视频原有的音频。
