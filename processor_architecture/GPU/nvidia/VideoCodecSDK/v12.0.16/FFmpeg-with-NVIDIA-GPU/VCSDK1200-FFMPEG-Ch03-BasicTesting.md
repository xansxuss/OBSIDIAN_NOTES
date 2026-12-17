---
title: Video Codec SDK 12.0 Using FFmpeg with NVIDIA GPU Hardware Acceleration Ch3 - Basic Testing
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/ffmpeg-with-nvidia-gpu/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「Using FFmpeg with NVIDIA GPU Hardware Acceleration」Ch3：Basic Testing。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/FFmpeg-with-NVIDIA-GPU
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVENC
  - v12-0
---

# 3. Basic Testing

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `Using_FFmpeg_with_NVIDIA_GPU_Hardware_Acceleration.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-PG-Ch01-Introduction]]、[[VCSDK1200-NVDEC-PG-Ch01-Overview]]

Once the FFmpeg binary with NVIDIA hardware acceleration support is compiled, hardware-accelerated video transcode should be tested to ensure everything works well. To automatically detect NV-accelerated video codec and keep video frames in GPU memory for transcoding, the ffmpeg cli option "-hwaccel cuda -hwaccel_output_format cude" is used in further code snippets.

The NVENC plugin in FFMPEG supports the following codecs: h264_nvenc - H264 Encoder hevc_nvenc - HEVC Encoder av1_nvenc - AV1 Encoder The command lines in this document use h264_nvenc, and should be replaced by hevc_nvenc for HEVC encode and av1_nvenc for AV1 encode.

### 1:1 HWACCEL Transcode without Scaling

The following command reads file input.mp4 and transcodes it to output.mp4 with H.264 video at the same resolution and with the same audio codec.

### 1:1 HWACCEL Transcode with Scaling

The following command reads file input.mp4 and transcodes it to output.mp4 with H.264 video at 720p resolution and with the same audio codec. The following command uses the built in resizer in cuvid decoder.

There is a built-in cropper in cuvid decoder as well. The following command illustrates the use of cropping. (-crop (top)x(bottom)x(left)x(right))

Alternately scale_cuda or scale_npp resize filters could be used as shown below

### 1:N HWACCEL Transcode with Scaling

The following command reads file input.mp4 and transcodes it to two different H.264 videos at various output resolutions and bit rates. Note that while using the GPU video encoder and decoder, this command also uses the scaling filter (scale_npp) in FFmpeg for scaling the decoded video output into multiple desired resolutions. Doing this ensures that the memory transfers (system memory to video memory and vice versa) are eliminated, and that transcoding is performed with the highest possible performance on the GPU hardware.

Input: input.mp4

Outputs: 1080p, 720p (audio same as input)

### 1:N HWACCEL encode from YUV or RAW Data

Encode from YUV or RAW Files can result in disk I/O being bottleneck and it is advised to do such encodes from an SSD to get maximum performance. The following command reads file input.yuv and encodes it to four different H.264 videos at various output bit rates. Note that this command results in a single YUV load only for all encode operations, resulting in more efficient disk I/O to improve the overall encode performance.

Input: input.yuv (420p, 1080p)

Outputs: 1080p (8M), 1080p (10M), 1080p (12M), 1080p (14M)

The pixel format (pix_fmt) should be changed to yuv444p/p010/yuv444p16 for encoding YUV 444, 420-10 and 444-10 files respectively.

### Multiple 1:N HWACCEL Transcode with Scaling

This method should be used to realize the full potential of GPU hardware-accelerated transcoding. One of the typical workloads for transcoding consists of videos being transcoded and archived at different resolutions and bitrates so that they can be served to different clients later. The following command reads file input1.mp4 as the input, decodes it in GPU hardware, scales the input in hardware, and re-encodes as H.264 videos to output11.mp4 at 480pand output12.mp4 at 240p using the GPU hardware encoder. Simultaneously it reads file input2.mp4 and transcodes it to output21.mp4 at 720pand output22.mp4 at 480p as H.264 videos. These are achieved using a single command line.

Input: input1.mp4, input2.mp4

Output: 480p 240p (from input1.mp4), 720p. 480p (from input2.mp4) (audio same as input)

### Multiple 1:N Transcode with Scaling (SW Decode->HW Scaling->HW Encode)

In some situations, it is necessary to perform video decoding in software. For example, consider the situation in which the hardware encoder has more capacity than the decoder. To realize the full potential of the encoder hardware in such cases, it is beneficial to run part of the decode workload in hardware (until the hardware decoder saturates), and the rest in software.

The following command reads file input1.mp4, decodes it in software, scales the input in hardware, and transcodes it to output11.mp4 at 480pand output12.mp4 at 240p as H.264 videos and simultaneously reads file input2.mp4 and transcodes it to output21.mp4 at 720pand output22.mp4 at 480p as H.264 videos.

Input: input1.mp4, input2.mp4

Output: 480p 240p (from input1.mp4), 720p. 480p (from input2.mp4) (audio same as input)

---
上一篇：[[VCSDK1200-FFMPEG-Ch02-Setup]]｜索引：[[VideoCodecSDK/v12.0.16/FFmpeg-with-NVIDIA-GPU/_index|索引]]｜下一篇：[[VCSDK1200-FFMPEG-Ch04-QualityTesting]]
