---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-nmos
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-nmos/deepstream_nmos_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-nmos-app 原始碼解析：libnvds_nmos.so對接AMWA NMOS廣電IP控制平面，動態依事件建構Receiver/Sender管線，nvdsudpsrc/sink做SMPTE ST 2110非壓縮影音傳輸
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - NMOS
  - SMPTE2110
  - Broadcast
  - DynamicPipeline
---

# deepstream-nmos-app 原始碼解析

> 檔案：`deepstream_nmos_app.c`（約 76.5KB，全系列單檔最大）＋ `deepstream_nmos_app.h`（約 2.9KB）＋ `deepstream_nmos_config_parser.c`（約 16KB）。示範把 DeepStream 管線接進 **AMWA NMOS**（Networked Media Open Specifications，廣電 IP 化標準套件）控制平面：應用程式向 NMOS registry 註冊成一個「NMOS node」，由外部 NMOS controller 透過事件動態指揮它「現在要接收哪一路、要送出哪一路」，影音資料本身走 **SMPTE ST 2110**（專業廣電非壓縮 IP 影音傳輸標準）由 `nvdsudpsrc`/`nvdsudpsink` 元件收送。

## 一、三種執行模式（命令列 `-m`）

```c
typedef enum NvDsNmosAppMode {
  NVDS_NMOS_APP_MODE_RECEIVE,   // 預設：只接收
  NVDS_NMOS_APP_MODE_SEND,      // 只發送（videotestsrc/audiotestsrc 當訊源）
  NVDS_NMOS_APP_MODE_RECVSEND   // 接收→處理（物件偵測+畫框）→發送
} NvDsNmosAppMode;
```
Receiver 模式接收外部 IP 攝影機或 NMOS sender 的串流，做推論（物件偵測＋畫框疊圖）後本地播放；Sender 模式用 `videotestsrc`/`audiotestsrc` 當假訊源送到指定 NMOS 位址；RecvSend 模式把兩者串起來——接收、推論、再轉發到另一個 NMOS 位址，相當於一個「智慧型 IP 影音轉發節點」。

## 二、程式碼功能分類

### 1. `libnvds_nmos.so`——NMOS 節點生命週期完全外包給閉源函式庫

README 說明本應用程式使用 `libnvds_nmos.so` 提供的 API 建立、銷毀、內部管理 NMOS node；應用層的職責只是**把 NMOS 事件轉換成 GStreamer pipeline 的動態增減**——這與 [[DS800-SRC-22-CanOrientationApp]] 的 `ds3d` Context／[[DS800-SRC-23-UcxTest]] 的 metadata serialization lib 一樣，是「把複雜的領域協定堆疊（NMOS/IS-04/IS-05 探索與連線管理）封裝進專屬函式庫、留給應用層單純處理 GStreamer 拼接」的一貫設計哲學。

### 2. `GHashTable *sources`/`*sinks`——以雜湊表動態管理執行期增減的子管線

```c
typedef struct NvDsNmosAppCtx {
  GstElement *pipeline;
  GHashTable *sources;   // key: NMOS sender/receiver id → value: NvDsNmosSrcBin*
  GHashTable *sinks;
  ...
} NvDsNmosAppCtx;
```
與其他範例在啟動時就依設定檔「一次性」決定所有來源不同，本範例的接收/發送路數**完全由執行期收到的 NMOS 連線事件決定**（註冊成功後才開始等待事件），`sources`/`sinks` 雜湊表讓應用程式可以在 pipeline 已經 `PLAYING` 的情況下，依事件動態 `gst_bin_add`/建立新的 `NvDsNmosSrcBin`/`NvDsNmosSinkBin` 子 bin 並連結，或在連線中斷時動態移除——這是本系列除 REST API（`nvmultiurisrcbin`，[[DS800-SRC-24-DeepstreamApp]] 提及但未展開）外，另一種「執行期動態拓樸變更」的實作範例。

### 3. `nvdsudpsrc`/`nvdsudpsink` 搭配 OSS 版本——雙重實作可切換

```c
typedef enum NvDsNmosSrcType { NMOS_UDP_SRC_OSS = 1, NMOS_UDP_SRC_NV } NvDsNmosSrcType;
typedef enum NvDsNmosSinkType { NMOS_UDP_SINK_OSS = 1, NMOS_UDP_SINK_NV, NMOS_SRT_SINK, NMOS_XVIMAGE_SINK } NvDsNmosSinkType;
```
每路來源/輸出都可獨立選擇走 NVIDIA 專屬最佳化版（`NV`，通常伴隨 GPUDirect／RDMA 等加速路徑）或開源標準版（`OSS`）的 UDP 收送元件；Sink 端另外支援 `NMOS_SRT_SINK`（SRT 低延遲安全傳輸協定，含 `srtMode`：Caller/Listener/Rendezvous 三種連線角色）與 `NMOS_XVIMAGE_SINK`（本地視窗顯示，用於 Receiver 模式本地預覽）。README 註明：要用 `nvdsudpsrc`/`nvdsudpsink` 必須具備 `CAP_NET_RAW` capability 或以 root 執行（原始 socket 層級的網路存取權限需求），並且 **payload-size／packets-per-line 必須手動依照 SMPTE ST 2110-20 的切包規則計算**（README 提供 YCbCr 4:2:2/4:2:0、RGB 等常見格式在 1920x1080 下的對照表），這是標準 RTP 影像切包（每行掃描線對齊、加 20 bytes RTP+Payload header）的工業慣例。

### 4. `x-nvds-id`／`x-nvds-iface-ip`——SDP 檔案中的 NVIDIA 擴充屬性

README 指出每個 receiver/sender 必須在 SDP（Session Description Protocol）檔案中帶有唯一的 `x-nvds-id` 屬性供 NMOS controller 辨識（sender 必須以 `sink` 為前綴，如 `sink-0`），`x-nvds-iface-ip` 則指定實際收送資料要走哪張 Mellanox 網卡（多網卡主機上常見的「控制平面與資料平面分離」設計，應用程式層面的控制訊令走一張介面，大流量影音資料走另一張高速 RDMA 網卡）。

### 5. `easy-nmos`——開發測試用的 NMOS Controller/Registry 快速部署方案

README 第 6 節提供一套基於 Docker Compose 的 `easy-nmos` 專案，快速啟動 NMOS registry/controller 供本地開發測試使用，不需要真正的廣電級 NMOS 基礎設施即可驗證此範例的收送流程。

## 三、與其他範例的關係

- 領域協定封裝進閉源函式庫、應用層只處理 GStreamer 拼接的模式同 [[DS800-SRC-22-CanOrientationApp]]、[[DS800-SRC-23-UcxTest]]。
- RDMA／GPUDirect 式高速網路資料路徑的設計精神對照 [[DS800-SRC-23-UcxTest]]、[[cufile-gds]]。
- 執行期動態增減管線拓樸的另一種實作見 [[DS800-SRC-24-DeepstreamApp]] 的 `use_nvmultiurisrcbin`／REST API。

## 相關筆記

- [[DS800-SRC-23-UcxTest]]
- [[DS800-SRC-22-CanOrientationApp]]
- [[DS800-SRC-24-DeepstreamApp]]
