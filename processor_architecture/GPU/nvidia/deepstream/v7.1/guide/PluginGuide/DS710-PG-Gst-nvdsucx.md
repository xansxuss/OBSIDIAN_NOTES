---
title: DeepStream 7.1 Gst-NvDsUcx 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdsucx.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-NvDsUcx 以 UCX + GPUDirect RDMA 跨主機傳送 DeepStream 管線資料，四個 server/client 元件、屬性、需求與 metadata 序列化搭配。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-NvDsUcx
  - RDMA
  - UCX
---

# DeepStream 7.1 Gst-NvDsUcx 插件

## 一、功能概述

- 透過 **RDMA 網路**收送管線資料，把 DeepStream 管線**拆到多台主機**以利用分散式 GPU 資源
- 基於開源 **UCX（Unified Communication X）**；可使用 **GPUDirect RDMA** 達到低延遲、高吞吐

## 二、四個元件（依啟動順序配對）

| 配對 | 先啟動 |
|------|--------|
| `nvdsucxserversink` ↔ `nvdsucxclientsrc` | sink 端（server） |
| `nvdsucxclientsink` ↔ `nvdsucxserversrc` | src 端（server） |

> **Server 一定要比 client 先啟動。**

| 方向 | 內容 |
|------|------|
| Sink 輸入 | NV12/RGBA NVMM 影像（可含 NvDsBatchMeta 與序列化 user meta）；NVMM 或 raw 音訊；raw 文字 |
| Src 輸出 | 對應的影像 / 音訊 / 文字 buffer，含還原的序列化 metadata |

## 三、GObject 屬性

| 屬性 | 適用 | 說明 | 預設 / 範圍 |
|------|------|------|-------------|
| `addr` | Server / Client | Server：client 連入的 IP；Client：server IP | 127.0.0.1 |
| `port` | Server / Client | 監聽 / 伺服器埠 | 7174 |
| `buf-type` | 全部 | 0 影像、1 音訊、2 raw 音訊、4 文字 | 0 |
| `gpu-id` | Src | GPU | 0 |
| `raw-buf-size` | 全部 | raw buffer 大小 | 8192（0~8192） |
| `nvbuf-memory-type` | Src | 0 預設、1 cuda-pinned、2 cuda-device、3 cuda-unified | 3 |
| `num-nvbuf` | Src | 配置 NvBuffer 數 | 4（0~10） |
| `nvbuf-batch-size` | 全部 | NvBuffer 最大批次 | 1 |
| `num-conns` | Server sink | 預期 client 連線數 | 1（1~4） |

解析度透過 GStreamer caps 指定。

## 四、Metadata 傳輸

NvDsUserMeta 等 metadata **不會直接傳送**，需先以 [[DS710-PG-Gst-nvdsmetautils]] 序列化：
- 傳送端：`nvdsmetainsert serialize-lib=libnvds_video_metadata_serialization.so`
- 接收端：`nvdsmetaextract deserialize-lib=libnvds_video_metadata_serialization.so`
- 音訊改用 `libnvds_audio_metadata_serialization.so`

## 五、需求

| 項目 | 需求 |
|------|------|
| 網卡 | NVIDIA **ConnectX-6 DX** 以上 |
| 驅動 | MLNX_OFED 5.5+（容器：kernel driver 裝 host、user-space lib 裝容器） |
| UCX | 1.13+，需以 CUDA 支援編譯 |
| 平台 | **僅 x86_64** |
| Docker | `--privileged --network host --ipc=host`，並掛載 `/dev/infiniband` 裝置 |

## 六、範例情境

| # | 節點 1 | 節點 2 |
|---|--------|--------|
| 1 影像傳輸 | 解碼 1080p → `nvdsucxserversink`（NV12 NVMM） | `nvdsucxclientsrc` → H.264 編碼 → MP4 |
| 2 影像 + metadata | nvinfer → `nvdsmetainsert` → `nvdsucxclientsink` | `nvdsucxserversrc` → `nvdsmetaextract` → nvdsosd → 編碼 |
| 3 音訊 | F32LE 48kHz → nvstreammux → `nvdsucxserversink` | `nvdsucxclientsrc` → 反序列化 → demux → WAV（需 `USE_NEW_NVSTREAMMUX=yes`） |

```bash
# 節點 1（server，先啟動）
gst-launch-1.0 filesrc location=sample_1080p_h264.mp4 ! qtdemux ! h264parse ! nvv4l2decoder \
  ! nvvideoconvert ! "video/x-raw(memory:NVMM), format=NV12, width=1920, height=1080" \
  ! nvdsucxserversink addr=192.168.100.1 port=7174 buf-type=0

# 節點 2（client）
gst-launch-1.0 nvdsucxclientsrc addr=192.168.100.1 port=7174 buf-type=0 \
  ! "video/x-raw(memory:NVMM), format=NV12, width=1920, height=1080, framerate=30/1" \
  ! nvv4l2h264enc ! h264parse ! qtmux ! filesink location=out.mp4
```

## 七、限制

- 僅 x86_64；需 ConnectX-6 DX + MLNX_OFED
- `num-nvbuf` ≤ 10、`num-conns` ≤ 4
- 官方文件不一致：需求寫 DS 6.3、範例寫 6.1；`buf-type` 表列為整數，但範例用 `nvdsucx-buf-video` 等名稱

## 相關筆記

- [[DS710-PG-Gst-nvdsmetautils]] — metadata 序列化
- [[DS710-PG-Gst-nvdsxfer]] — 單機多 GPU 傳輸
