---
title: Video Codec SDK 12.0 Using FFmpeg with NVIDIA GPU Hardware Acceleration Ch4 - Quality Testing
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/ffmpeg-with-nvidia-gpu/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「Using FFmpeg with NVIDIA GPU Hardware Acceleration」Ch4：Quality Testing。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/FFmpeg-with-NVIDIA-GPU
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVENC
  - v12-0
---

# 4. Quality Testing

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `Using_FFmpeg_with_NVIDIA_GPU_Hardware_Acceleration.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-PG-Ch01-Introduction]]、[[VCSDK1200-NVDEC-PG-Ch01-Overview]]

Once basic FFmpeg setup is confirmed to be working properly, other options provided on the FFmpeg command line can be used to test encoding, decoding, and transcoding.

This chapter lists FFmpeg commands for accelerating video encoding, decoding, and transcoding using NVENC and NVDEC.

### Video Encoding

The quality of encoded video depends on various features in use by the encoder. To encode a 720p YUV, use the following command.

This generates the output file in MP4 format (output.mp4) with H264 encoded video.

Video encoding can be broadly classified into two types of use cases:

- Latency tolerant high quality: In these kind of use cases latency is permitted. Encoder features such as B-frames, look-ahead, reference B frames, variable bitrate (VBR) and higher VBV buffer sizes can be used. Typical use cases include cloud transcoding, recording and archiving, etc.
- Low latency: In these kind of use cases latency should be low and can be as low as 16 ms. In this mode, B-frames are disabled, constant bitrate modes are used, and VBV-buffer sizes are kept very low. Typical use cases include real-time gaming, live streaming and video conferencing etc. This encoding mode results in a lower encoding quality due to the above constraints.

NVENCODEAPI supports several features for adjusting quality, performance, and latency which are exposed through the FFmpeg command line. It is recommended to enable the feature(s) and command line option(s) depending on the use case.

### Video Decoding

The FFmpeg video decoder is straightforward to use. To decode an input bitstream from input.mp4, use the following command.

This generates the output file in NV12 format (output.yuv).

To decode multiple input bitstreams concurrently within a single FFmpeg process, use the following command.

This uses a separate thread per decode operation, a single Cuda context shared among all threads and generates the output files in NV12 format (outputN.yuv).

### Command Line for Latency-Tolerant High-Quality Transcoding

Input: input.mp4

Output: same resolution as input, bitrate = 5M (audio same as input)

- Slow Preset
- Medium Preset

Use -preset p4 instead of -preset p6 in the above command line.

- Fast Preset

Use -preset p2 instead of -preset p6 in the above command line.

### Command Line for Low Latency Transcoding

Input: input.mp4 (30fps)

Output: same resolution as input, bitrate = 5M (audio same as input)

- Low Latency High Quality
- Low Latency High performance

Use -preset p2 instead of -preset p6 in above command line.

---
上一篇：[[VCSDK1200-FFMPEG-Ch03-BasicTesting]]｜索引：[[VideoCodecSDK/v12.0.16/FFmpeg-with-NVIDIA-GPU/_index|索引]]｜下一篇：[[VCSDK1200-FFMPEG-Ch05-AdvancedQualitySettings]]
