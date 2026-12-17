---
title: DeepStream 7.1 Reference Application - deepstream-app
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_ref_app_deepstream.html
author: NVIDIA
published:
created: 2026-11-23
description: deepstream-app 參考應用：架構、設定檔各群組關鍵參數、source/sink type 值與效能調校、降低誤偵測方法。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Samples
tags:
  - DeepStream
  - deepstream-7.1
  - deepstream-app
  - 設定檔
---

# DeepStream 7.1 Reference Application - deepstream-app

## 一、架構

接受相機、RTSP、編碼檔案等多來源輸入，以 GStreamer 插件組成：

```
source bins → nvstreammux → [nvdspreprocess] → nvinfer(PGIE) → nvtracker → nvinfer(SGIE…)
           → nvmultistreamtiler → nvdsosd → sink bins
                                 └─(tee)→ nvmsgconv → nvmsgbroker
```

設定檔為 key-file（freedesktop desktop-entry）格式，範例在 `samples/configs/deepstream-app`（亦支援 YAML 版）。

## 二、設定群組

### `[application]`
`enable-perf-measurement`、`perf-measurement-interval-sec`、`gie-kitti-output-dir`、`kitti-track-output-dir`、`reid-track-output-dir`、`terminated-track-output-dir`、`shadow-track-output-dir`、`global-gpu-id`

### `[tiled-display]`
`enable`（0 關、1 tiler、2 tiler + 平行 demux 到 sink）、`rows`、`columns`、`width`、`height`、`square-seq-grid`、`gpu-id`、`nvbuf-memory-type`、`compute-hw`（Jetson）

### `[sourceN]`

| 類別 | 參數 |
|------|------|
| 基本 | `enable`、`type`、`uri`、`num-sources`（僅 type 3） |
| 相機 | `camera-width/height`、`camera-fps-n/d`、`camera-v4l2-dev-node`、`camera-csi-sensor-id`（Jetson）、`camera-id` |
| RTSP | `latency`、`select-rtp-protocol`（0/4）、`rtsp-reconnect-interval-sec`、`rtsp-reconnect-attempts`、`udp-buffer-size` |
| 解碼 / 記憶體 | `cudadec-memtype`、`nvbuf-memory-type`、`intra-decode-enable`、`num-extra-surfaces`、`drop-frame-interval`、`video-format`、`gpu-id` |
| Smart Record | `smart-record`、`smart-rec-dir-path`、`smart-rec-file-prefix`、`smart-rec-cache`、`smart-rec-container`、`smart-rec-start-time`、`smart-rec-default-duration`、`smart-rec-duration`、`smart-rec-interval` |

**source type**：1 相機（V4L2）、2 URI、3 MultiURI、4 RTSP、5 相機（CSI，Jetson）

### `[source-list]` / `[source-attr-all]`
- `[source-list]`：`num-source-bins`、`list`（分號分隔 URI）、`sgie-batch-size`；`use-nvmultiurisrcbin=1`（Alpha）時另有 `sensor-id-list`、`sensor-name-list`、`max-batch-size`、`http-ip`、`http-port`
- `[source-attr-all]`：除 `uri` 外所有 source 參數

### `[streammux]`
`batch-size`、`batched-push-timeout`、`width`、`height`、`live-source`、`buffer-pool-size`、`enable-padding`、`nvbuf-memory-type`、`gpu-id`、`config-file-path`（新版 mux）、`sync-inputs`、`max-latency`、`drop-pipeline-eos`、`attach-sys-ts-as-ntp`

### `[pre-process]`
`enable`、`config-file`

### `[primary-gie]` / `[secondary-gieN]`
`enable`、`gie-unique-id`、`gpu-id`、`model-engine-file`、`config-file`、`labelfile-path`、`batch-size`、`interval`（僅 primary）、`nvbuf-memory-type`、`operate-on-gie-id`、`operate-on-class-ids`（secondary）、`bbox-border-color<class>`、`bbox-bg-color<class>`、`infer-raw-output-dir`、`plugin-type`（**0 nvinfer、1 nvinferserver**）、`input-tensor-meta`

### `[tracker]`
`enable`、`tracker-width/height`、`gpu-id`、`ll-lib-file`、`ll-config-file`、`display-tracking-id`、`tracking-id-reset-mode`（0~3）、`input-tensor-meta`、`tensor-meta-gie-id`、`sub-batches`（Alpha）、`sub-batch-err-recovery-trial-cnt`、`user-meta-pool-size`

### `[message-converter]`
`enable`、`msg-conv-config`、`msg-conv-payload-type`（0、1、256、257）、`msg-conv-msg2p-lib`、`msg-conv-comp-id`、`msg-conv-frame-interval`、`msg-conv-msg2p-new-api`、`msg-conv-dummy-payload`、`multiple-payloads`、`debug-payload-dir`

### `[message-consumerN]`
`enable`、`proto-lib`、`conn-str`、`config-file`、`subscribe-topic-list`、`sensor-list-file`

### `[osd]`
`enable`、`gpu-id`、`process-mode`（0 CPU、1 GPU）、`display-text`、`display-bbox`、`display-mask`、`border-width`、`border-color`、`text-size`、`text-color`、`text-bg-color`、`font`、`clock-text-size`、`clock-x-offset`、`clock-y-offset`、`clock-color`、`nvbuf-memory-type`

### `[sinkN]`
`enable`、`sync`（0 盡快、1 同步）、`qos`、`type`：

| type | sink |
|------|------|
| 1 | Fakesink |
| 2 | EGL 視窗（dGPU `nveglglessink` / Jetson `nv3dsink`） |
| 3 | 編碼存檔 |
| 4 | 編碼 RTSP 推流 |
| 5 | `nvdrmvideosink`（僅 Jetson） |
| 6 | 訊息轉換 + broker |

### `[tests]` / `[nvds-analytics]`
- `[tests] file-loop=1`：輸入檔無限循環
- `[nvds-analytics] enable=1 config-file=config_nvdsanalytics.txt`

## 三、效能調校

| 類別 | 建議 |
|------|------|
| 基本 | mux 與 PGIE `batch-size` = 來源數；mux `width/height` = 輸入解析度；RTSP / USB 設 `live-source=1` |
| 求最大吞吐 | 關閉 OSD、tiled-display、渲染 sink（改 `type=1`） |
| CPU/GPU 使用率低 | 調大 `num-extra-surfaces` |
| Docker console FPS 低 | `[sink0] qos=0` |
| 量延遲 | `NVDS_ENABLE_LATENCY_MEASUREMENT`、`NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT` |
| Jetson | `nvpmodel`（mode 0；NX 用 mode 2）+ `jetson_clocks`；改用 `nvdrmvideosink` |
| Triton | `tf_gpu_memory_fraction` 0.2~0.6；TF / ONNX 開 TensorRT 加速 |
| 推論吞吐 | AGX Orin / Orin NX 用 DLA；調 `interval`；FP16 / INT8（需校正檔）；以物件大小 / 類別過濾 SGIE 輸入 |
| SGIE batch | `sgie-batch-size` ≈ 來源數 × 每幀約 4 個物件 |

## 四、降低誤偵測

| 參數 | 用途 |
|------|------|
| `threshold` | 每類別偵測信心閾值 |
| `roi-top-offset` / `roi-bottom-offset` | 限制偵測區域（例：排除行車記錄器儀表板） |
| `detected-min-w/h`、`detected-max-w/h` | 依物件大小過濾（例：排除被誤認成人的樹） |

## 相關筆記

- [[DS710-GS-Ch4-Quickstart]] — 執行方式
- [[DS710-SA-07-Sample-Configs-Streams]] — 範例設定檔
- [[DS710-SM-08-Python-Migration]] — 設定檔遷移到 pyservicemaker
