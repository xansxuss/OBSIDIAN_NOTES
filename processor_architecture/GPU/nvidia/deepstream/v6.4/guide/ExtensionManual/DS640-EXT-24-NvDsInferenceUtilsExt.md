---
title: DeepStream 6.4 Extensions Manual - NvDsInferenceUtilsExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsInferenceUtilsExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 推論工具元件：KITTI輸出、FPS/延遲量測、類別計數、OTA engine監看觸發、ROI分類解析與metadata序列化。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - Profiling
---

# DeepStream 6.4 NvDsInferenceUtilsExt

## 元件與參數

| 元件 | 基底 | 參數 | 說明 |
|------|------|------|------|
| `NvDsKittiDump` | InPlaceDataHandler | `output-dir`、`probe-connector` | 每幀物件以修改版 KITTI 格式寫檔 |
| `NvDsFpsMeasurement` | InPlaceDataHandler | `enable`（True）、`interval`（5 秒）、`print-time`（False）、`probe-connector` | 每路 FPS |
| `NvDsLatencyMeasurement` | InPlaceDataHandler | `enable`（True）、`probe-connector` | 管線 / 各元件延遲 |
| `NvDsPerClassObjectCounting` | InPlaceDataHandler | `overlay-count`（True）、`probe-connector` | 每類物件計數並疊字 |
| `NvDsModelEngineWatchOTFTrigger` | INvDsComponent | `watch-file`、`nvdsinfervideo-prop-controller` | 監看 engine 檔，變更時觸發 OTA 更新 |
| `NvDsRoiClassificationResultParse` | InPlaceDataHandler | `probe-connector` | 解析 ROI 分類結果附成 OSD 文字 |
| `NvDsMetaSerialize` | INvDsElement | `serialize-lib`、`video-in`、`video-out` | 序列化 buffer 上的 metadata |
| `NvDsMetaDeserialize` | INvDsElement | `deserialize-lib`、`video-in`、`video-out` | 反序列化並附回 buffer |

延遲量測需環境變數：

```bash
export NVDS_ENABLE_LATENCY_MEASUREMENT=1
export NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT=1   # 各元件延遲
```

## 相關筆記

- [[DS640-KF-03-On-the-Fly-Model-Update]]
