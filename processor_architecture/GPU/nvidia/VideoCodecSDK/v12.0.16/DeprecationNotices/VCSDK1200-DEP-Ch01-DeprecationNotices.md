---
title: Video Codec SDK 12.0 Deprecation Notices Ch1 - Deprecation Notices
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/deprecation-notices/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「Deprecation Notices」Ch1：Deprecation Notices。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/DeprecationNotices
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - VideoCodec
  - v12-0
---

# 1. Deprecation Notices

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `Deprecation_Notices.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-PG-Ch01-Introduction]]、[[VCSDK1200-NVDEC-PG-Ch01-Overview]]

### NVENCODE API

- The support for NVENC presets listed below will be removed after Q1'2023.
 Users are therefore recommended to move to the new presets. Please note that the sample applications in the SDK illustrate the new presets only.
- NV_ENC_PRESET_DEFAULT_GUID
- NV_ENC_PRESET_HP_GUID
- NV_ENC_PRESET_HQ_GUID
- NV_ENC_PRESET_BD_GUID
- NV_ENC_PRESET_LOW_LATENCY_DEFAULT_GUID
- NV_ENC_PRESET_LOW_LATENCY_HQ_GUID
- NV_ENC_PRESET_LOW_LATENCY_HP_GUID
- NV_ENC_PRESET_LOSSLESS_DEFAULT_GUID
- NV_ENC_PRESET_LOSSLESS_HP_GUID

Users are therefore recommended to move to the new presets. Please note that the sample applications in the SDK illustrate the new presets only.

- The support for NVENC rate control modes listed below will be removed after Q1'2023.
- NV_ENC_PARAMS_RC_CBR_LOWDELAY_HQ
- NV_ENC_PARAMS_RC_CBR_HQ
- NV_ENC_PARAMS_RC_VBR_HQ
- Refer to the migration guide for achieving the equivalent functionality for the presets and rate control modes listed above.
- The support for ltrUsageMode for H264 and HEVC will be removed in future SDK versions

### NVDECODE API

- Support for CUvideosource and the associated APIs including cuvidCreateVideoSource, cuvidCreateVideoSourceW, cuvidDestroyVideoSource, cuvidSetVideoSourceState, cuvidGetVideoSourceState, cuvidGetSourceVideoFormat, cuvidGetSourceAudioFormat will be removed from the decoder API after Q1'2023. Please note that the new decode sample applications in the SDK do not use these APIs, but use FFmpeg instead.
- Support for CUDA 3.1 API will be removed in future SDK versions.

---
上一篇：（首篇）｜索引：[[VideoCodecSDK/v12.0.16/DeprecationNotices/_index|索引]]｜下一篇：[[VCSDK1200-DEP-Notices]]
