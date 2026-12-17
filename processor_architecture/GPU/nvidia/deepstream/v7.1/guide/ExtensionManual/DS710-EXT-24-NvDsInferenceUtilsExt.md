---
title: DeepStream 7.1 Extensions Manual - NvDsInferenceUtilsExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsInferenceUtilsExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 推論工具元件：KITTI 輸出、FPS / 延遲量測、類別計數、OTA engine 監看觸發、ROI 分類解析與 metadata 序列化。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Profiling
---

# DeepStream 7.1 NvDsInferenceUtilsExt

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `27856a43-5ad4-4d8e-be36-0ec2cf9bbb58` |
| 版本 | 1.4.0（通用版頁面） |

## 元件與參數

| 元件 | 基底 | 參數 | 說明 |
|------|------|------|------|
| `NvDsKittiDump` | InPlaceDataHandler | `output-dir`、`probe-connector` | 每幀物件以修改版 KITTI 格式寫檔 |
| `NvDsFpsMeasurement` | InPlaceDataHandler | `enable`（True）、`interval`（5 秒）、`print-time`（False）、`probe-connector` | 每路 FPS |
| `NvDsLatencyMeasurement` | InPlaceDataHandler | `enable`（True）、`probe-connector` | 管線 / 各元件延遲 |
| `NvDsAudioClassificationPrint` | InPlaceDataHandler | `probe-connector` | 印音訊分類標籤 |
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

- [[DS710-KF-06-On-the-Fly-Model-Update]]
