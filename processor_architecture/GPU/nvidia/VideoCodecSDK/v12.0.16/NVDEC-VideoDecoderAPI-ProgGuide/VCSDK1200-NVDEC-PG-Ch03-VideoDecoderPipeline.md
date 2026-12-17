---
title: Video Codec SDK 12.0 NVDEC Video Decoder API Programming Guide Ch3 - Video Decoder Pipeline
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/nvdec-video-decoder-api-prog-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「NVDEC Video Decoder API Programming Guide」Ch3：Video Decoder Pipeline。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/NVDEC-VideoDecoderAPI-ProgGuide
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVDEC
  - v12-0
---

# 3. Video Decoder Pipeline

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `NVDEC_VideoDecoder_API_ProgGuide.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVDEC-AN-Ch01-NVIDIAHardwareVideoDecoder]]、[[VCSDK1200-NVENC-PG-Ch01-Introduction]]

Decoder pipeline consists of three major components - Demuxer, Video Parser, and Video Decoder. The components are not dependent on each other and hence can be used independently. NVDECODE API provide API’s for NVIDIA video parser and NVIDIA video decoder. Of these, NVIDIA video parser is purely a software component and user can plug-in any parser in place of NVIDIA video parser, if required (e.g. FFmpeg parser).

Figure 1. Video decoder pipeline using NVDECODE API

At a high level the following steps should be followed for decoding any video content using NVDECODEAPI:

- Create a CUDA context.
- Query the decode capabilities of the hardware decoder.
- Create the decoder instance(s).
- De-Mux the content (like .mp4). This can be done using third party software like FFMPEG.
- Parse the video bitstream using parser provided by NVDECODE API or third-party parser such as FFmpeg.
- Kick off the Decoding using NVDECODE API.
- Obtain the decoded YUV for further processing.
- Query the status of the decoded frame.
- Depending on the decoding status, use the decoded output for further processing like rendering, inferencing, postprocessing etc.
- If the application needs to display the output,
- Convert decoded YUV surface to RGBA.
- Map RGBA surface to DirectX or OpenGL texture.
- Draw texture to screen.
- Destroy the decoder instance(s) after the completion of decoding process.
- Destroy the CUDA context.

The above steps are explained in the rest of the document and demonstrated in the sample application(s) included in the Video Codec SDK package.

---
上一篇：[[VCSDK1200-NVDEC-PG-Ch02-VideoDecoderCapabilities]]｜索引：[[VideoCodecSDK/v12.0.16/NVDEC-VideoDecoderAPI-ProgGuide/_index|索引]]｜下一篇：[[VCSDK1200-NVDEC-PG-Ch04-UsingNVIDIAVideoDecoderNVDECODEAPI]]
