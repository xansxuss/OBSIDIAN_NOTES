---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-ucx-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-ucx-test/deepstream_ucx_test_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-ucx-test-app 原始碼解析：ucxserversink/ucxclientsrc透過RDMA網路（ConnectX-6+UCX函式庫）跨主機傳輸影像/音訊與序列化NvDsMeta的3種測試情境
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - NvDsUcx
  - RDMA
  - distributed-pipeline
---

# deepstream-ucx-test-app 原始碼解析

> 檔案：`deepstream_ucx_test_app.c`（約 32.6KB）＋ `deepstream_ucx_test_app.h`。示範 `nvdsgst_ucx` 外掛（`ucxserversink`/`ucxclientsrc`）如何透過 **UCX（Unified Communication-X）函式庫 + RDMA 網路**（需 NVIDIA ConnectX-6 DX 以上網卡＋MLNX_OFED 驅動）把 GStreamer buffer（視訊/音訊，含序列化的 NvDsMeta）跨主機、低延遲地從一台機器的管線搬到另一台機器的管線。這是本系列**唯一處理跨主機分散式 pipeline** 的範例，僅支援 x86（Jetson 不支援 `nvdsgst_ucx`）。

## 一、三種測試情境架構（Server／Client 兩端分屬不同可執行檔參數 `-s`/`-c`）

```
Test 1（純視訊轉送）：
  Server: uridecodebin → nvstreammux → ucxserversink  ──RDMA──▶
  Client:                              ucxclientsrc → streamdemux → videoconvert → h264enc → h264parse → qtmux → filesink

Test 2（視訊＋序列化 NvDsMeta，Client做推論、Server顯示結果）：
  Client: filesrc → streammux → nvinfer/nvinferserver → [metadata序列化lib] → ucxserversink(作為sink送出) ──RDMA──▶
  Server: ucxclientsrc(作為source收) → [metadata反序列化lib] → nvdsosd → videoconvert → encoder → qtmux → filesink

Test 3（純音訊＋序列化 NvDsMeta）：
  Server: uridecodebin(音訊) → nvstreammux → [audio序列化lib] → ucxserversink ──RDMA──▶
  Client: ucxclientsrc → [audio反序列化lib] → demux → audioconvert → filesink
```
值得注意 Test 2 的「Server／Client」語意與 Test 1/3 相反：**推論運算放在 Client 端**（讀檔、跑 nvinfer、序列化 meta），**顯示/落檔放在 Server 端**（接收、反序列化、疊字、編碼存檔）——Server/Client 這裡指的是 `nvdsgst_ucx` 連線角色（誰先 bind 監聽 port），不代表資料流向固定由 Server 發起。

## 二、程式碼功能分類

### 1. `ucxserversink`／`ucxclientsrc`——UCX 傳輸外掛的兩種角色元素

```c
g_object_set (G_OBJECT (ucxserversink), "addr", args->addr, "port", args->port, "buf-type", 1, NULL);
...
g_object_set (G_OBJECT (ucxclientsrc), "addr", args->addr, "port", args->port, NULL);
```
`ucxserversink` 作為管線末端（sink），在指定 `addr`/`port` 上監聽並等待 client 連線後開始送資料；`ucxclientsrc` 作為管線起點（source），主動連到 server 的 `addr`/`port` 拉資料。`buf-type` 參數控制緩衝區型別（例如是否走 GPU 記憶體直接 RDMA，避免 Host↔Device 複製），這是 RDMA 傳輸性能的關鍵：UCX 函式庫需以 `--with-cuda` 編譯才能支援 GPUDirect 式的裝置記憶體直接傳輸，相關概念可對照 [[cufile-gds]] 的 GPUDirect Storage 設計哲學（同樣是繞過 CPU/系統記憶體的直接資料路徑，只是對象從儲存裝置換成網路）。

### 2. 命令列引數解析樣板——以 `-t <測試編號>` 搭配 `-s`/`-c` 決定執行分支

```c
if (!g_hostname_is_ip_address (args->addr)) {
  g_printerr ("Addr specified is not a valid IP address/hostname: %s\n", args->addr);
}
args->port = g_ascii_strtoll (argv[2], &endptr0, 10);
if ((args->port == 0 && endptr0 == argv[2]) || args->port <= 0) {
  g_printerr ("Incorrect port specified\n");
}
```
三組測試（`-t 1`/`-t 2`/`-t 3`）各自有獨立的 `parse_args` 函式與參數數量（Test 1 需要 `HEIGHT WIDTH`，Test 2 需要額外的推論設定檔與 metadata 函式庫路徑，Test 3 只需音訊 metadata 函式庫路徑），`main()` 依 `-t` 數值分派到對應的 server/client 建構函式。`g_hostname_is_ip_address()` 用於提前驗證位址格式合法性，`g_ascii_strtoll` 搭配 `endptr` 檢查是標準的「安全字串轉整數」寫法（轉換失敗時 `endptr` 會停在原字串起點）。

### 3. 外接 metadata 序列化／反序列化函式庫（`-i`/`-t 2` 選項）

README 說明 Test 2／3 需要另外進到 `gst-plugins/gst-nvdsmetautils/{video,audio}_metadata_serialization` 目錄編譯出 `libnvds_video_metadata_serialization.so`／`libnvds_audio_metadata_serialization.so`，再以路徑參數傳給本應用程式載入——這與 [[DS800-SRC-22-CanOrientationApp]] 的 `nvdsvideotemplate` customlib 載入模式概念相近：**核心傳輸管線（UCX）與領域邏輯（NvDsMeta 的序列化格式）分離**，使 UCX 外掛本身保持通用，不綁定特定 Meta 結構。`-i` 旗標可切換 Client 端用 `nvinferserver`（Triton）取代 `nvinfer`（原生 TensorRT）做推論，與 [[DS800-EXT-37-NvDsTriton]] 的雙模式設計一致。

### 4. `USE_NEW_NVSTREAMMUX=yes`（Test 2/3 必要環境變數）

README 明確要求 Test 2、3 執行前必須 `export USE_NEW_NVSTREAMMUX=yes`，與 [[DS800-SRC-20-AudioApp]]、[[DS800-SRC-22-CanOrientationApp]] 一致——新版 streammux 是較新範例（audio/序列化/3D 類）的預設必要條件，舊版 streammux 在這些場景下不受支援。

## 三、與其他範例的關係

- GPUDirect／裝置記憶體直接傳輸的設計精神對照 [[cufile-gds]]（GPUDirect Storage）。
- customlib 式的領域邏輯外掛模式同 [[DS800-SRC-22-CanOrientationApp]]。
- `nvinfer`/`nvinferserver` 雙模式切換詳見 [[DS800-EXT-37-NvDsTriton]]。

## 相關筆記

- [[DS800-SRC-22-CanOrientationApp]]
- [[DS800-SRC-20-AudioApp]]
- [[DS800-EXT-37-NvDsTriton]]
