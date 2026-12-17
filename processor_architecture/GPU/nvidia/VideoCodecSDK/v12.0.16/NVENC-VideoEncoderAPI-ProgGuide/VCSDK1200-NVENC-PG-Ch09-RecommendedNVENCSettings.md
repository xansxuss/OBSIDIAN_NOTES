---
title: Video Codec SDK 12.0 NVENC Video Encoder API Programming Guide Ch9 - Recommended NVENC Settings
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/nvenc-video-encoder-api-prog-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「NVENC Video Encoder API Programming Guide」Ch9：Recommended NVENC Settings。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/NVENC-VideoEncoderAPI-ProgGuide
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVENC
  - v12-0
---

# 9. Recommended NVENC Settings

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `NVENC_VideoEncoder_API_ProgGuide.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-AN-Ch01-NVIDIAHardwareVideoEncoder]]、[[VCSDK1200-NVENC-PM-Ch01-Introduction]]、[[VCSDK1200-FFMPEG-Ch01-Introduction]]

The NVIDIA hardware video encoder is used for several purposes in various applications. Some of the common applications include: Video-recording (archiving), game-casting (broadcasting/multicasting video gameplay online), transcoding (live and video-on-demand) and streaming (games or live content). Each of these use-cases has its unique requirements for quality, bitrate, latency tolerance, performance constraints etc. Although NVIDIA encoder interface provides flexibility to control the settings with many API’s, the table below can be used as a general guideline for recommended settings for some of the popular use-cases to deliver the best encoded bitstream quality. These recommendations are particularly applicable to GPUs based on second generation Maxwell architecture beyond. For earlier GPUs (Kepler and first-generation Maxwell), it is recommended that clients use the information in Table 3 as a starting point and adjust the settings to achieve appropriate performance-quality tradeoff.

| Use-case | Recommended settings for optimal quality and performance |
|---|---|
| Recording/Archiving | High quality Tuning Info  Rate control mode = VBR  Very large VBV buffer size (4 seconds)  B Frames*  Look-ahead  B frame as reference  Finite GOP length (2 seconds)  Adaptive quantization (AQ) enabled** |
| Game-casting & cloud transcoding | High quality Tuning Info  Rate control mode = CBR  Medium VBV buffer size (1 second)  B Frames*  Look-ahead  B frame as reference  Finite GOP length (2 seconds)  Adaptive quantization (AQ) enabled** |
| Low-latency use cases like game-streaming, video conferencing etc. | Ultra-low latency or low latency Tuning Info  Rate control mode = CBR  Multi Pass – Quarter/Full (evaluate and decide)  Very low VBV buffer size (e.g. single frame = bitrate/framerate)  No B Frames  Infinite GOP length  Adaptive quantization (AQ) enabled**  Long term reference pictures***  Intra refresh***  Non-reference P frames***  Force IDR*** |
| Lossless Encoding | Lossless Tuning Info |

*: Recommended for low motion games and natural video.

**: Recommended on second generation Maxwell GPUs and above.

***: These features are useful for error recovery during transmission across noisy mediums.
 For usecases where the client requires reduced video memory footprint, following guidelines should be followed.

- Avoid using B-frames. B-frames requires additional buffers for reordering, hence avoiding B-frames would result to savings in video memory usage.
- Reduce maximum number of reference frames. Reducing number of maximum reference frames results in NVIDIA display driver allocating lesser number of buffers internally thereby reducing video memory footprint.
- Use single pass rate control modes. Two pass rate control consume additional video memory in comparison to single pass due to additional allocations for first pass encoding. Two pass rate control mode with first pass with full resolution consumes more than first pass with quarter resolution.
- Avoid Adaptive Quantization / Weighted Prediction. Features such as Adaptive Quantization / Weighted Prediction allocate additional buffers in video memory. These allocations can be avoided if these features are not used.

Note, however, that the above guidelines may result in some loss in encode quality. Clients are, therefore, recommended to do a proper evaluation to achieve right balance between encoded quality, speed and memory consumption.

---
上一篇：[[VCSDK1200-NVENC-PG-Ch08-AdvancedFeaturesAndSettings]]｜索引：[[VideoCodecSDK/v12.0.16/NVENC-VideoEncoderAPI-ProgGuide/_index|索引]]｜下一篇：[[VCSDK1200-NVENC-PG-Notices]]
