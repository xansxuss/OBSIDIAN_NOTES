---
title: Video Codec SDK 12.0 NVDEC Video Decoder API Programming Guide Ch2 - Video Decoder Capabilities
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/nvdec-video-decoder-api-prog-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「NVDEC Video Decoder API Programming Guide」Ch2：Video Decoder Capabilities。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/NVDEC-VideoDecoderAPI-ProgGuide
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVDEC
  - v12-0
---

# 2. Video Decoder Capabilities

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `NVDEC_VideoDecoder_API_ProgGuide.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVDEC-AN-Ch01-NVIDIAHardwareVideoDecoder]]、[[VCSDK1200-NVENC-PG-Ch01-Introduction]]

Table 1 shows the codec support and capabilities of the hardware video decoder for each GPU architecture.

| GPU Architecture | MPEG-1 & MPEG-2 | VC-1 & MPEG-4 | H.264/AVCHD | H.265/HEVC | VP8 | VP9 | AV1 |
|---|---|---|---|---|---|---|---|
| Fermi (GF1xx) | Maximum Resolution: 4080x4080 | Maximum Resolution: 2048x1024 & 1024x2048 | Maximum Resolution: 4096x4096 Profile: Baseline, Main, High profile up to Level 4.1 | Unsupported | Unsupported | Unsupported | Unsupported |
| Kepler (GK1xx) | Maximum Resolution: 4080x4080 | Maximum Resolution: 2048x1024 & 1024x2048 | Maximum Resolution: 4096x4096 Profile: Main, Highprofile up to Level4.1 | Unsupported | Unsupported | Unsupported | Unsupported |
| First generation Maxwell (GM10x) | Maximum Resolution: 4080x4080 | Maximum Resolution: 2048x1024 & 1024x2048 | Maximum Resolution: 4096x4096 Profile: Baseline, Main, High profile up to Level5.1 | Unsupported | Unsupported | Unsupported | Unsupported |
| Second generation Maxwell (GM20x, except GM206) | Maximum Resolution: 4080x4080 | Maximum Resolution: 2048x1024 & 1024x2048 Max bitrate: 60 Mbps | Maximum Resolution: 4096x4096 Profile: Baseline, Main, High profile up to Level5.1 | Unsupported | Maximum Resolution: 4096x4096 | Unsupported | Unsupported |
| GM206 | Maximum Resolution: 4080x4080 | Maximum Resolution: 2048x1024 & 1024x2048 | Maximum Resolution: 4096x4096 Profile: Baseline, Main, High profile up to Level5.1 | Maximum Resolution: 4096x2304 Profile: Main profile up to Level5.1 and main10 profile | Maximum Resolution: 4096x4096 | Maximum Resolution: 4096x2304 Profile: Profile 0 | Unsupported |
| GP100 | Maximum Resolution: 4080x4080 | Maximum Resolution: 2048x1024 & 1024x2048 | Maximum Resolution: 4096x4096 Profile: Baseline, Main, High profile up to Level 5.1 | Maximum Resolution: 4096x4096 Profile: Main profile up to Level 5.1, main10 and main12 profile | Maximum Resolution: 4096x4096 | Maximum Resolution: 4096x4096 Profile: Profile 0 | Unsupported |
| GP10x/GV100/Turing/GA100 | Maximum Resolution: 4080x4080 | Maximum Resolution: 2048x1024 & 1024x2048 | Maximum Resolution: 4096x4096 Profile: Baseline, Main, High profile up to Level 5.1 | Maximum Resolution: 8192x8192 Profile: Main profile up to Level 5.1, main10 and main12 profile | Maximum Resolution: 4096x4096 [1] | Maximum Resolution: 8192x8192 [2] Profile: Profile 0, 10-bit and 12-bit decoding | Unsupported |
| GA10x | Maximum Resolution: 4080x4080 | Maximum Resolution: 2048x1024 & 1024x2048 | Maximum Resolution: 4096x4096 Profile: Baseline, Main, High profile up to Level 5.1 | Maximum Resolution: 8192x8192 Profile: Main profile up to Level 5.1, main10 and main12 profile | Maximum Resolution: 4096x4096 | Maximum Resolution: 8192x8192 Profile: Profile 0, 10-bit and 12-bit decoding | Maximum Resolution: 8192x8192 Profile: Profile 0 upto level 6.0 |

[1] Supported only on select GP10x GPUs, all Turing GPUs and GA100

[2] VP9 10-bit and 12-bit decoding is supported on select GP10x GPUs, all Turing GPUs and GA100

---
上一篇：[[VCSDK1200-NVDEC-PG-Ch01-Overview]]｜索引：[[VideoCodecSDK/v12.0.16/NVDEC-VideoDecoderAPI-ProgGuide/_index|索引]]｜下一篇：[[VCSDK1200-NVDEC-PG-Ch03-VideoDecoderPipeline]]
