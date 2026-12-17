---
title: Video Codec SDK 12.0 NVENC Preset Migration Guide Ch3 - H264 Preset Migration Table
source: https://web.archive.org/web/20250115022748/https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/nvenc-preset-migration-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: Video Codec SDK 12.0.16「NVENC Preset Migration Guide」Ch3：H264 Preset Migration Table。
categorization: processor_architecture/GPU/nvidia/VideoCodecSDK/v12.0.16/NVENC-PresetMigrationGuide
tags:
  - VideoCodecSDK
  - nvidia
  - GPU
  - NVENC
  - v12-0
---

# 3. H264 Preset Migration Table

> 來源：Video Codec SDK 12.0 官方文件（Wayback 存檔，官方舊站已下線）；章號依官方 PDF `NVENC_Preset_Migration_Guide.pdf` 的章號。內文保留官方英文。

相關筆記：[[VCSDK1200-NVENC-PG-Ch09-RecommendedNVENCSettings]]

| Settings in Video Codec SDK 9.1 and earlier |  | Equivalent settings in Video Codec SDK 10.0 and later |  |  |  |  |  |  |  |  |  |  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Old Preset | Old RC Mode | Resol- ution | Tuning Info | RC Mode | Ampere/ Turing Multi- Pass | Ampere/ Turing Preset | Pascal/ Maxwell Multi- Pass | Pascal/ Maxwell Preset | Kepler Multi- Pass | Kepler preset | Features 1 | Features 2 |
| HP | VBR | 720 | High Quality | VBR | 0 | P2 | 0 | P1 | 0 | P1 | frameIntervalP 1 |  |
| HP | VBR | 1080 | High Quality | VBR | 0 | P2 | 0 | P1 | 0 | P1 | idr period 30 |  |
| HP | VBR | 2160 | High Quality | VBR | 0 | P2 | 0 | P1 | 0 | P1 | gop length 30 |  |
| HP | VBR_HQ | 720 | High Quality | VBR | 1 | P2 | 1 | P1 | 2 | P1 |  |  |
| HP | VBR_HQ | 1080 | High Quality | VBR | 1 | P2 | 1 | P1 | 2 | P1 |  |  |
| HP | VBR_HQ | 2160 | High Quality | VBR | 1 | P2 | 1 | P1 | 2 | P1 |  |  |
| Default | VBR | 720 | High Quality | VBR | 0 | P3 | 0 | P3 | 0 | P3 |  | sliceMode 3 |
| Default | VBR | 1080 | High Quality | VBR | 0 | P3 | 0 | P3 | 0 | P3 |  | sliceModeData 4 |
| Default | VBR | 2160 | High Quality | VBR | 0 | P3 | 0 | P3 | 0 | P3 |  |  |
| Default | VBR_HQ | 720 | High Quality | VBR | 2 | P3 | 2 | P3 | 2 | P3 |  |  |
| Default | VBR_HQ | 1080 | High Quality | VBR | 2 | P3 | 2 | P3 | 2 | P3 |  |  |
| Default | VBR_HQ | 2160 | High Quality | VBR | 1 | P4 | 1 | P3 | 2 | P3 |  |  |
| HQ | VBR | 720 | High Quality | VBR | 0 | P4 | 0 | P4 | 0 | P4 |  |  |
| HQ | VBR | 1080 | High Quality | VBR | 0 | P4 | 0 | P4 | 0 | P4 |  |  |
| HQ | VBR | 2160 | High Quality | VBR | 0 | P4 | 0 | P4 | 0 | P4 |  |  |
| HQ | VBR_HQ | 720 | High Quality | VBR | 2 | P4 | 2 | P4 | 2 | P4 |  |  |
| HQ | VBR_HQ | 1080 | High Quality | VBR | 1 | P5 | 1 | P5 | 2 | P4 |  |  |
| HQ | VBR_HQ | 2160 | High Quality | VBR | 1 | P5 | 1 | P5 | 2 | P4 |  |  |
| LowLatencyHP | CBR | 720 | Low Latency | CBR | 0 | P2 | 0 | P4 | 0 | P3 |  | sliceMode 3 |
| LowLatencyHP | CBR | 1080 | Low Latency | CBR | 0 | P2 | 0 | P3 | 0 | P3 |  | sliceModeData 4 |
| LowLatencyHP | CBR | 2160 | Low Latency | CBR | 0 | P2 | 0 | P2 | 0 | P2 |  |  |
| LowLatencyHP | CBR_HQ | 720 | Ultra Low Latency | CBR | 1 | P2 | 1 | P4 | 2 | P3 |  |  |
| LowLatencyHP | CBR_HQ | 1080 | Ultra Low Latency | CBR | 1 | P2 | 1 | P3 | 2 | P3 |  |  |
| LowLatencyHP | CBR_HQ | 2160 | Ultra Low Latency | CBR | 1 | P2 | 1 | P2 | 2 | P2 |  |  |
| LowLatencyHP | CBR_LOWDELAY_HQ | 720 | Low Latency | CBR | 1 | P2 | 1 | P4 | 2 | P3 |  |  |
| LowLatencyHP | CBR_LOWDELAY_HQ | 1080 | Low Latency | CBR | 1 | P2 | 1 | P3 | 2 | P3 |  |  |
| LowLatencyHP | CBR_LOWDELAY_HQ | 2160 | Low Latency | CBR | 1 | P2 | 1 | P2 | 2 | P2 |  |  |
| LowLatencyDefault | CBR | 720 | Low Latency | CBR | 0 | P4 | 0 | P4 | 0 | P4 |  |  |
| LowLatencyDefault | CBR | 1080 | Low Latency | CBR | 0 | P3 | 0 | P4 | 0 | P3 |  |  |
| LowLatencyDefault | CBR | 2160 | Low Latency | CBR | 0 | P2 | 0 | P2 | 0 | P2 |  |  |
| LowLatencyDefault | CBR_HQ | 720 | Ultra Low Latency | CBR | 2 | P4 | 2 | P4 | 2 | P4 |  |  |
| LowLatencyDefault | CBR_HQ | 1080 | Ultra Low Latency | CBR | 2 | P3 | 2 | P4 | 2 | P3 |  |  |
| LowLatencyDefault | CBR_HQ | 2160 | Ultra Low Latency | CBR | 1 | P2 | 1 | P2 | 2 | P2 |  |  |
| LowLatencyDefault | CBR_LOWDELAY_HQ | 720 | Low Latency | CBR | 2 | P4 | 2 | P4 | 2 | P4 |  |  |
| LowLatencyDefault | CBR_LOWDELAY_HQ | 1080 | Low Latency | CBR | 2 | P3 | 2 | P4 | 2 | P3 |  |  |
| LowLatencyDefault | CBR_LOWDELAY_HQ | 2160 | Low Latency | CBR | 1 | P2 | 1 | P2 | 2 | P2 |  |  |
| LowLatencyHQ | CBR | 720 | Low Latency | CBR | 0 | P4 | 0 | P4 | 0 | P4 |  |  |
| LowLatencyHQ | CBR | 1080 | Low Latency | CBR | 0 | P4 | 0 | P4 | 0 | P4 |  |  |
| LowLatencyHQ | CBR | 2160 | Low Latency | CBR | 0 | P4 | 0 | P4 | 0 | P4 |  |  |
| LowLatencyHQ | CBR_HQ | 720 | Ultra Low Latency | CBR | 2 | P4 | 2 | P5 | 2 | P4 |  |  |
| LowLatencyHQ | CBR_HQ | 1080 | Ultra Low Latency | CBR | 2 | P4 | 2 | P4 | 2 | P4 |  |  |
| LowLatencyHQ | CBR_HQ | 2160 | Ultra Low Latency | CBR | 1 | P4 | 1 | P4 | 2 | P4 |  |  |
| LowLatencyHQ | CBR_LOWDELAY_HQ | 720 | Low Latency | CBR | 2 | P4 | 2 | P5 | 2 | P4 |  |  |
| LowLatencyHQ | CBR_LOWDELAY_HQ | 1080 | Low Latency | CBR | 2 | P4 | 2 | P4 | 2 | P4 |  |  |
| LowLatencyHQ | CBR_LOWDELAY_HQ | 2160 | Low Latency | CBR | 1 | P4 | 1 | P4 | 2 | P4 |  |  |
| BD | VBR | 720 | High Quality | VBR | 0 | P4 | 0 | P4 | 0 | P4 | frameIntervalP 3 | outputseiBufferPeriod 1 |
| BD | VBR | 1080 | High Quality | VBR | 0 | P4 | 0 | P4 | 0 | P4 | idr period 30 | outputseiPictureTime 1 |
| BD | VBR | 2160 | High Quality | VBR | 0 | P4 | 0 | P4 | 0 | P4 | gop length 30 | outputAud 1 |
| BD | VBR_HQ | 720 | High Quality | VBR | 1 | P5 | 1 | P5 | 2 | P5 |  | basref 0 |
| BD | VBR_HQ | 1080 | High Quality | VBR | 1 | P5 | 1 | P5 | 2 | P5 |  | sliceMode 3 |
| BD | VBR_HQ | 2160 | High Quality | VBR | 1 | P5 | 1 | P5 | 2 | P5 |  | sliceModeData 4 |
| LosslessHP | CQP | 720 | lossless | CQP | X | P2 | X | P2 | X | X | frameIntervalP 1 | sliceMode 3 |
| LosslessHP | CQP | 1080 | lossless | CQP | X | P2 | X | P2 | X | X | idr period 30 | sliceModeData 1 |
| LosslessHP | CQP | 2160 | lossless | CQP | X | P2 | X | P2 | X | X | gop length 30 |  |
| LosslessDefault | CQP | 720 | lossless | CQP | X | P3 | X | P3 | X | X |  |  |
| LosslessDefault | CQP | 1080 | lossless | CQP | X | P3 | X | P3 | X | X |  |  |
| LosslessDefault | CQP | 2160 | lossless | CQP | X | P3 | X | P3 | X | X |  |  |

---
上一篇：[[VCSDK1200-NVENC-PM-Ch02-HEVCPresetMigrationTable]]｜索引：[[VideoCodecSDK/v12.0.16/NVENC-PresetMigrationGuide/_index|索引]]｜下一篇：[[VCSDK1200-NVENC-PM-Notices]]
