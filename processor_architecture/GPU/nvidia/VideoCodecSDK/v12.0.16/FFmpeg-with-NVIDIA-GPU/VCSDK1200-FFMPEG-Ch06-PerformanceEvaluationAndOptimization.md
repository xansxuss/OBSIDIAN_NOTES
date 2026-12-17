---
title: Video Codec SDK 12.0 Using FFmpeg with NVIDIA GPU Hardware Acceleration Ch6 - Performance Evaluation and Optimization
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/ffmpeg-with-nvidia-gpu/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「Using FFmpeg with NVIDIA GPU Hardware Acceleration」Ch6：Performance Evaluation and Optimization。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/FFmpeg-with-NVIDIA-GPU
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVENC
  - v12-0
---

# 6. Performance Evaluation and Optimization

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `Using_FFmpeg_with_NVIDIA_GPU_Hardware_Acceleration.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-PG-Ch01-Introduction]]、[[VCSDK1200-NVDEC-PG-Ch01-Overview]]

Various factors affect the performance of hardware accelerated transcoding on the GPU. Getting the highest performance for your workload requires some tuning. This section provides some tips for measuring and optimizing end-to-end transcode performance.

NVIDIA Video Codec SDK documentation publishes performance of GPU hardware accelerated encoder and decoder as stand-alone numbers, measured using high-performance encode or decode application included in the SDK. Although FFmpeg software is highly optimized, its performance is slightly lower than the performance reported in the SDK documentation, mainly due to software overheads and additional setup/initialization time within FFmpeg code. Therefore, to get high transcoding throughput using FFmpeg, it is essential to saturate the hardware encoder and decoder engines such that the initialization time overhead for one session gets hidden behind the transcoding time of other sessions. This can be achieved by running multiple parallel encode/decode sessions on the hardware (see Section 1:N HWACCEL encode from YUV or RAW Data). In such a case, the aggregate transcode performance with FFmpeg matches closely with the theoretically expected hardware performance.

### Measuring Aggregate Performance

To measure GPU hardware accelerated aggregate performance, follow the steps below:

- Run multiple simultaneous sessions (say 4 FFmpeg sessions) in parallel, each performing transcoding.
- Ensure the inputs have large number of frames (more than 15 seconds of video is recommended) so that initialization time overhead can be ignored.
- Measure the time required by each transcode.
- Derive the aggregate performance in terms of frames per second (FPS).

### Settings for Reduced Initialization Time

To prepare longer videos for streamed distribution, they are typically split into smaller chunks and each chunk is encoded separately. Such chunk-based encoding avoids error propagation, provides clean boundaries for streaming bandwidth adaptation and helps parallelizing transcoding workloads on the servers. Transcoding smaller video chunks using GPU-hardware-accelerated transcoding, however, poses a challenge because the initialization time overhead of each FFmpeg process becomes significant.

To minimize the overhead when transcoding M input files into MN output files (i.e. when each of the M inputs is transcoded into N outputs), it is better to minimize the number of FFmpeg processes launched (see Section 1:N HWACCEL encode from YUV or RAW Data for example command lines).

Additionally, follow these tips to reduce the FFmpeg initialization time overhead:

- Set the following environment variables:
- Use FFmpeg command lines such as those in Sections 1:N HWACCEL Transcode with Scaling and 1:N HWACCEL encode from YUV or RAW Data. These command lines share the CUDA context across multiple transcode sessions, thereby reducing the CUDA context initialization time overhead significantly.

---
上一篇：[[VCSDK1200-FFMPEG-Ch05-AdvancedQualitySettings]]｜索引：[[VideoCodecSDK/v12.0.16/FFmpeg-with-NVIDIA-GPU/_index|索引]]｜下一篇：[[VCSDK1200-FFMPEG-Notices]]
