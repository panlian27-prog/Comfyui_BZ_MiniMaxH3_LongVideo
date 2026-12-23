# MiniMax H3 Long Video

[English](README.md) | [简体中文](README.zh-CN.md)

用于 MiniMax H3 的长视频生成：

这个节点包提供 H3 专用的节点。

## 注意事项

- overlay_video_mask_noise 参数 ： 视频重叠帧的遮罩强度，默认为0.2，推荐[0.0, 0.45]。常用于修复长视频的画质劣化问题，值过大会导致连接处重影。

- img_geiru_drop 参数 ： 用于控制 AV Latent 的尾帧丢弃数量，默认值为0，数值为17的整数倍。常用于修复长视频的音频不连续问题。
  - minimax h3 生成视频的尾部几帧：画质会劣化，音频会静音，在循环生成长视频时，可以丢弃这些帧，从而保证画质不劣化，音频能续接。
  - 若是视频时长较短且有固定的音频时（比如两分钟以内的MV），可以将此参数设置为0；其他时候建议设置为17。


## 节点

- **BZ_H3AVLatentInfo**
  - 用于获取 AV Latent 的信息 。
  - 节点参数如下：
    - av_latent ： MiniMax H3 的 AV Latent 。

- **BZ_H3AVLatentLinearBlend**
  - 用于将2个 AV Latent 线性混合，常用于重叠帧的混合。请确保2个 AV Latent 的尺寸一致。
  - 节点参数如下：
    - av_latent_prev ： 前一个 AV Latent 。
    - av_latent_next ： 后一个 AV Latent 。
    - ratio ： 混合系数，默认为1.0。若为0，则返回第二个latent；若为0.5，则只对前半部分的帧做线性混合，并接上第二个latent的后半部分；若为1，则两个latent整体做线性混合。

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
    - overlay_video_mask_noise ： 视频重叠帧的遮罩强度，默认为0.2，推荐[0.0, 0.45]。用于修复长视频的画质劣化。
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

- **BZ_GetVideoInfo**
  - 获取视频的帧率、时长等等相关信息。
  - 节点参数如下：
    - video ： 视频。

- **BZ_LoadVideoFullPath**
  - 用绝对路径加载视频文件。用于处理超大视频文件，因为ComfyUI原生节点无法加载超过100M的视频文件。
  - 节点参数如下：
    - full_video_path ： 视频文件的绝对路径。
    - enable_preview ： 是否开启预览，默认为False。若开启预览，会先将视频拷贝到ComfyUI的临时目录中，然后再加载视频并展示。

- **BZ_LoadVideoPath**
  - 从input、output、temp目录中，加载视频文件。用于处理超大视频文件，因为ComfyUI原生节点无法加载超过100M的视频文件。
  - 节点参数如下：
    - file_name ： 视频文件的路径。文件名后接[output]表示文件在输出目录中，后接[temp]表示文件在临时目录中，后接[input]表示文件在输入目录中，否则表示文件在输入目录中。

- **BZ_ConcatVideoFiles(ffmpeg)**
  - 使用ffmpeg工具，将指定文件目录中的所有视频文件 合并成一个视频文件，需要确保这些视频文件的尺寸、编码等等相关参数都一致。
  - 节点参数如下：
    - filename_prefix ： 视频文件的保存路径。
    - video_directory ： 原始视频文件的目录，绝对路径。
    - completed_audio ： 完整音频（可选参数），用于替换掉视频原有的音频。

- **BZ_GetAudioFromVideo(ffmpeg)**
  - 使用ffmpeg工具，提取视频文件的音频。用于处理超大视频文件，因为ComfyUI原生节点无法加载超过100M的视频文件。
  - 节点参数如下：
    - full_video_path ： 视频文件的绝对路径。


- **BZ_H3MediaGroupI2V**
  - MiniMax H3 I2V的素材组，不可与 BZ_H3MediaGroupR2V 混用。
  - 节点参数如下：
    - prompt ： 提示词。
    - duration_sec ： 有效时长（秒），实际时长 = 有效时长 + 重叠帧时长 + 尾部丢弃帧时长，实际时长的范围：4-15（秒）。
    - first_image ： 首帧图像，可选。
    - last_image ： 尾帧图像，可选。

- **BZ_H3MediaGroupR2V**
  - MiniMax H3 R2V的素材组，不可与 BZ_H3MediaGroupI2V 混用。
  - 节点参数如下：
    - prompt ： 提示词。
    - duration_sec ： 有效时长（秒），实际时长 = 有效时长 + 重叠帧时长 + 尾部丢弃帧时长，实际时长的范围：4-15（秒）。
    - ref_image_[0-9] ： 引用图像列表，可选。
    - ref_video_[0-3] ： 引用视频的图像帧列表，可选。
    - ref_video_audio_[0-3] ： 引用视频的音频列表，可选。
    - ref_audio_[0-3] ： 引用音频列表，可选。
    - ref_image_size_mode ： 引用图像的尺寸模式：match、max。

- **BZ_H3MediaGroupCombine**
  - 合并多个素材组，并返回素材组列表。
  - 节点参数如下：
    - group_[0-100] ： 素材组列表，可选。

- **BZ_H3MediaPlanner**
  - 素材规划，类似于导演台。
  - 节点参数如下：
    - global_video ： 全局视频的图像帧，可选，仅在R2V模式下有效。按素材组的时长切分为多段，每一段对应一个素材组。该参数有效时，占据 ref_video_0 槽位。
    - global_video_audio : 全局视频的音频，可选，全局视频有效时，会自动对齐到全局视频的时长，不足或为空时，补上静音音频。按素材组的时长切分为多段，每一段对应一个素材组。该参数有效时，占据 ref_video_audio_0 槽位。
    - global_audio ： 全局音频，可选。按素材组的时长切分为多段，每一段对应一个素材组。该参数有效时，占据 ref_audio_0 槽位。
    - global_audio_locked ： 是否锁定全局音频(global_audio)。一旦锁定，会在潜空间固定音频，常用于MV制作。
    - fit_locked_audio_length ： 是否将全局音频(global_audio)长度与输出视频的总长度对齐。若为True，则音频长度不足时，补上无声音频；若为False，则音频长度不足时，续写音频。
    - groups ： 素材组，至少有一个素材组。
    - fps ： 帧率，MiniMaxH3 恒定为24.0。
    - audio_hz ： 音频潜空间帧率，MiniMaxH3 恒定为40.0。
    - seed : 随机数种子
    - video_width ： 视频宽度，数值为32的整数倍。
    - video_height ： 视频高度，数值为32的整数倍。
    - img_overlay ： 重叠帧数量，默认值为22，最小值为5，数值符合 17n+5 。
    - img_geiru_drop ： 前一个 AV Latent 的尾帧丢弃数量，默认值为0，数值为17的整数倍。
    - overlay_video_mask_noise ： 视频重叠帧的遮罩强度，默认为0.2，推荐[0.0, 0.45]。用于修复长视频的画质劣化。
    - overlay_audio_mask_noise ： 音频重叠帧的遮罩强度，默认为0.0。
    - overlay_ratio ： 合并 AV Latent 时，重叠帧的混合系数，默认为1.0。

- **BZ_H3GetSegmentFromPlanner**
  - 从素材规划中获取指定素材段。
  - 节点参数如下：
    - planner ： 素材规划
    - segment_index ： 素材段索引（从0开始）。

- **BZ_H3GetSegmentElement**
  - 从素材段中获取指定元素。
  - 节点参数如下：
    - segment ： 素材段。
    - element ： 素材段中的元素（名）。

- **BZ_H3GetSegmentInfo**
  - 从获取素材段的部分相关信息。
  - 节点参数如下：
    - segment ： 素材段。

- **BZ_H3MediaPlannerPartial**
  - 从素材规划中指定部分素材段，用于素材规划的部分生成，或重新生成部分素材段。素材段的范围：[segment_start, segment_end-1]。
  - 节点参数如下：
    - av_latent_segment_prev ： 开始素材段的前一个素材段的 av latent ，可选。
    - av_latent_segment_prev_high ： 开始素材段的前一个素材段的 av latent （高分辨率），可选。
    - av_latent_segment_next ： 结束素材段的 av latent ，可选。
    - av_latent_segment_next_high ： 结束素材段的 av latent （高分辨率），可选。
    - segment_start ： 开始素材段的索引（索引值从0开始，所以第一段素材的索引为0）。
    - segment_end ： 结束素材段的索引（正值从前向后计数，负值从后向前计数）。


- **BZ_H3SegmentCondition**
  - 使用 MiniMaxH3 对素材段进行条件编码，输出： positive、latent、locked_audio_latent。
  - 节点参数如下：
    - segment ： 素材段。
    - clip ： clip。
    - vae ： video vae，可选(R2V 模式时，必选)。
    - audio_vae ： audio vae，可选(R2V 模式时，必选)。
    - override_settings : 覆盖设置，可选模式：keep、override。
      - keep ： 保留素材规划中的设置。
      - override ： 用下面的设置覆盖素材规划中的设置。
        - video_width ： 视频宽度，数值为32的整数倍。
        - video_height ： 视频高度，数值为32的整数倍。
        - prompt ： 提示词。

- **BZ_H3PlannerSampler**
  - 使用 MiniMaxH3 对整个素材规划（包括所有素材段）进行采样，输出： av_latent、output_file_name、full_file_path。
  - 节点参数如下：
    - planner ： 素材规划。
    - filename_prefix ： 保存 latent 时的文件名前缀。
    - model：MiniMax H3 模型。
    - clip ： clip。
    - vae ： video vae。
    - audio_vae ： audio vae。
    - planner_partial_cfg : 素材规划的部分选取配置，可选。若为空，则直接做 素材规划 的全量采样。
    - latent_upscale_cfg : 潜空间放大设置，可选。若为空，则不会启用放大流程。
    - sampler ： 采样器。
    - scheduler ： 调度器。
    - cfg : cfg。
    - steps ： 采样总步数。

- **BZ_H3LatentUpscale2dCfg**
  - 潜空间放大模型（2D）的参数设置面板。
  - 节点参数如下：
    - model：MiniMax H3 模型。
    - sampler ： 采样器。
    - scheduler ： 调度器。
    - cfg : cfg。
    - steps ： 采样总步数。
    - steps_tail ： 尾部采样步数，只执行后面n步采样。
    - denoise : 降噪，默认为1.0，范围[0.0, 1.0]。
    - 其他放大参数请参考 [LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)

- **BZ_H3LatentUpscale3dCfg**
  - 潜空间放大模型（3D）的参数设置面板。
  - 节点参数如下：
    - model：MiniMax H3 模型。
    - sampler ： 采样器。
    - scheduler ： 调度器。
    - cfg : cfg。
    - steps ： 采样总步数。
    - steps_tail ： 尾部采样步数，只执行后面n步采样。
    - denoise : 降噪，默认为1.0，范围[0.0, 1.0]。
    - 其他放大参数请参考 [LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)


## 致谢

- [Comfy-Org / ComfyUI](https://github.com/Comfy-Org/ComfyUI) — 官方 MiniMax H3 支持
- [MiniMax-AI](https://github.com/MiniMax-AI) — MiniMax H3 模型
- [LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) — H3 3D latent 放大架构与权重格式参考

## 许可证

Apache-2.0
