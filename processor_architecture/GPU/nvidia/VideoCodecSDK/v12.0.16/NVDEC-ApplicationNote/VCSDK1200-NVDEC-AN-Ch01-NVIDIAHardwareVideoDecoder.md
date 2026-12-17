---
title: Video Codec SDK 12.0 NVDEC Application Note Ch1 - NVIDIA Hardware Video Decoder
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/nvdec-application-note/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「NVDEC Application Note」Ch1：NVIDIA Hardware Video Decoder。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/NVDEC-ApplicationNote
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVDEC
  - v12-0
---

# 1. NVIDIA Hardware Video Decoder

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `NVDEC_Application_Note.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVDEC-PG-Ch01-Overview]]、[[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]

### Introduction

### NVDEC Capabilities

At a high level, Table 1 summarizes the capabilities of the NVDEC engine exposed through NVDECODE APIs, and What’s new summarize the features exposed through NVDECODE APIs in Video Codec SDK 11.0.

| Hardware Features | 1st Gen Maxwell GPUs | 2nd Gen Maxwell GPUs | Pascal GPUs | Volta GPUs | Turing/GA100 GPUs | GA10x3 and Ada GPUs |
|---|---|---|---|---|---|---|
| VC1 Simple, Main & Advanced profiles | Y | Y | Y | Y | Y | Y |
| MPEG4 Simple and Advanced Simple Profiles | Y | Y | Y | Y | Y | Y |
| MPEG2 Simple & Main profiles | Y | Y | Y | Y | Y | Y |
| H.264 Baseline, Main, High Profiles | Y | Y | Y | Y | Y | Y |
| VP8 | N | Y | Y1 | Y | Y | Y |
| HEVC Main and Main 10 Profile1 | N | Y1 | Y | Y | Y | Y |
| VP9 Profile 01 | N | Y1 | Y | Y | Y | Y |
| 8192x8192 Decoding support (HEVC&VP9 only) | N | N | Y1 | Y | Y | Y |
| Multiple NVDECs2 | N | N | N | N | Y | Y |
| HEVC 444 decoding | N | N | N | N | Y | Y |
| AV1 Main Profile decoding | N | N | N | N | N | Y |

- Y: Supported, N: Unsupported
- 1: Present in select GPUs
- 2: Present in select GPUs
- 3: GA10x GPUs include all GPUs based on Ampere architecture except GA100

### What’s new

There are no new major decode features added in SDK 12.0. The following features were added in Video Codec SDK 11.0:

- Driver support for GA10x GPUs.
- AV1 Main profile decoding up to level 6.0.
- Histogram data of luma component for AV1, HEVC, H264 and VP9 codecs. Histogram data is collected by NVDEC during the decoding process resulting in zero performance penalty.

### NVDEC Performance

NVDEC natively supports multiple hardware decoding contexts with negligible context-switching penalty. As a result, subject to the hardware performance limit and available memory, an application can decode multiple videos simultaneously.

The hardware and software maintain the context for each decoding session, allowing many simultaneous decoding sessions to run in parallel with minimal context switch penalty. Table 2 provides indicative data of the decoding performance of NVDEC in GPUs based on Maxwell, Pascal, Turing and Ampere architectures for AV1, HEVC, VP9, and H.264 encoded bitstreams. The performance varies across GPU classes (e.g. Quadro, Tesla), and scales (almost) linearly with the clock speeds for each hardware.

| GPU Architecture | Codec | Performance in frames/second |
|---|---|---|
| Pascal(GTX1060) | H.264 | 696 |
| VP9 | 835 |  |
| HEVC | 803 |  |
| HEVC Main10 | 787 |  |
| Turing (RTX8000) | H.264 | 719 |
| VP9 | 864 |  |
| VP9 10 bit | 871 |  |
| HEVC | 1247 |  |
| HEVC Main10 | 1145 |  |
| Ampere (RTX3090) | H.264 | 742 |
| VP9 | 1069 |  |
| VP9 10 bit | 1116 |  |
| HEVC | 1419 |  |
| HEVC Main10 | 1323 |  |
| AV1 | 849 |  |
| Ada (RTX4090) | H.264 | 883 |
| VP9 | 1265 |  |
| VP9 10 bit | 1322 |  |
| HEVC | 1666 |  |
| HEVC Main10 | 1549 |  |
| AV1 | 1005 |  |

- All the measurement is done on the highest video clocks as reported by nvidia-smi (i.e. 1129 MHz, 1683 MHz, 1755 MHz, 1770 MHz for M2000, P2000, RTX8000 and RTX3090 respectively). The performance should scale according to the video clocks as reported by nvidia-smi for other GPUs of every individual family. Information on nvidia-smi can be found at https://developer.nvidia.com/nvidia-system-management-interface .
- Resolution/Input format: 1920x1080/YUV 4:2:0
- Software: Windows 11, Video Codec SDK 12.0, NVIDIA display driver: 522.25
- GA100 GPUs contain NVDEC with same architecture as Turing. As a result, the decoding performance on GA100 GPUs is same as that of Turing GPUs, scaled by the clock speed. To view the clocks available on your GPU, please use the tool nvidia-smi included with the NVIDIA driver.

While Maxwell, Pascal, and Volta generation GPUs had one NVDEC engine per chip, some GPUs based on Turing, Ampere, and Ada architecture have multiple NVDEC engines per chip. GA100 has 5 NVDECs. This increases the aggregate decoding throughput of the GPU. The NVIDIA driver takes care of load balancing among multiple NVDEC engines on the chip so that applications don’t require special code to take advantage of multiple decoders, and automatically benefit from higher decoder capacity on higher-end GPU hardware. The decode performance listed in Table 2 is given per NVDEC engine. Thus, if a Quadro or Tesla GPU has 2 NVDECs, multiply the corresponding number in Table 2 by the number of NVDECs per chip to get aggregate maximum performance (applicable only when running multiple simultaneous decode sessions). Note that performance with a single decoding session cannot exceed performance per NVDEC, regardless of the number of NVDECs present on the GPU. All GeForce products consist of a single NVDEC.

### Programming NVDEC

Refer to the SDK release notes for information regarding the required driver version.

Various capabilities of NVDEC are exposed to the application software via the NVIDIA proprietary application programming interface (NVDECODE APIs). Refer to the Video Decoder Programming guide for details on using these APIs.

For a complete list of GPUs supporting hardware accelerated decoding refer to https://developer.nvidia.com/nvidia-video-codec-sdk.

### FFmpeg Support

FFmpeg is the most popular multimedia transcoding tool used extensively for video and audio transcoding.

The video hardware accelerators in NVIDIA GPUs can be effectively used with FFmpeg to significantly speed up the video decoding, encoding and end-to-end transcoding at very high performance.

Note that FFmpeg is open-source project and its usage is governed by specific licenses and terms and conditions.

---
上一篇：（首篇）｜索引：[[VideoCodecSDK/v12.0.16/NVDEC-ApplicationNote/_index|索引]]｜下一篇：[[VCSDK1200-NVDEC-AN-Notices]]
