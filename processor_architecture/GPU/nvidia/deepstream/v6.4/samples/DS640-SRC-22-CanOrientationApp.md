---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-can-orientation-app
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-can-orientation-app/deepstream_can_main.cpp
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-can-orientation-app 原始碼解析：ds3d Context C API封裝GStreamer管線，YAML設定video_template自訂函式庫做罐頭旋轉角度偵測，支援多檔影像/原始GREY-RGBA資料/Basler工業相機模擬輸入。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - ds3d
  - NvDsVideoTemplate
  - IndustrialVision
---

# deepstream-can-orientation-app 原始碼解析

> 檔案：`deepstream_can_main.cpp`（約 215 行，主程式）＋ `deepstream_can_context.hpp`（約 123 行，C API 介面定義）＋ `deepstream_can_context.cpp`（約 31KB，實作，本篇僅摘要其角色，未逐行展開）。這是一支**工業視覺**範例：偵測罐頭（can）在畫面中的擺放角度（rotation），示範 DeepStream 的 `ds3d`（3D/自訂資料）C API 風格封裝，以及透過 `nvdsvideotemplate` 外掛載入自訂比對演算法函式庫。與其餘以 `main()` 直接操作 GStreamer 元素的範例不同，本範例把整個管線**封裝進一個不透明的 `DsCanContext` C API 物件**，`main()` 只呼叫 `NvDs_CanContext*` 系列函式。

相關筆記：[[DS640-SRC-20-AudioApp]]

## 一、架構——`DsCanContext` 不透明物件封裝

```cpp
class DsCanContext;   // 前置宣告，實作细節完全隱藏在 .cpp 內

ErrCode NvDs_CanContextParseConfig(NvDsCanContextConfig*, const char* str, uint32_t len, NvDsCanContextConfigType);
ErrCode NvDs_CanContextCreate(DsCanContext**, const NvDsCanContextConfig*);
ErrCode NvDs_CanContextStart(DsCanContext*, NvDsCanContextTaskQuitCb cb, void* usrData);
ErrCode NvDs_CanContextProcessFrame(DsCanContext*, const NvDsCanContextFrame*, NvDsCanContextResultMeta*);
bool    NvDs_CanContextIsRunning(DsCanContext*);
ErrCode NvDs_CanContextStop(DsCanContext*);
ErrCode NvDs_CanContextDestroy(DsCanContext*);
```
`main()` 的流程被簡化為「Parse config → Create → Start → (迴圈送 frame 或等待) → Stop → Destroy」的標準生命週期，內部真正的 GStreamer pipeline 建構全部封裝在 `deepstream_can_context.cpp`（約 31KB）裡，對外只曝露這組 C API。這種「`ds3d` Context」封裝風格也用於 DS 的光達（lidar）、感測器融合等 3D 相關範例，是為了讓同一套偵測核心可被不同語言/框架呼叫而設計的穩定 ABI 邊界。

```cpp
std::shared_ptr<DsCanContext> canCtx(ctx, [](DsCanContext* c) {
    if (c) { NvDs_CanContextStop(c); NvDs_CanContextDestroy(c); }
});
```
用 `std::shared_ptr` 自訂 deleter 包裹 C API 指標，確保物件離開作用域時自動呼叫 Stop+Destroy。

## 二、程式碼功能分類

### 1. 三種輸入來源（`NvDsCanSrcType`）

```cpp
enum class NvDsCanSrcType : int { kNone = 0, kUri, kFrame, kBaslerCamera };
```
- `kUri`：YAML 設定 `source.uri` 指向多檔 JPG 序列或單檔。
- `kFrame`：直接讀取 raw 影像資料檔（`.grey` 或 `.rgba`），由應用層的 `ProcessCtxRawFrames()` 自行讀取並送入 context，不經過 GStreamer source 元件。
- `kBaslerCamera`：透過 `gst-plugin-pylon`（`pylonsrc`）介接 Basler 工業相機，支援用 `PYLON_CAMEMU=1` 環境變數做相機模擬測試。

### 2. `ProcessCtxRawFrames`——手動像素 pitch 對齊讀檔

```cpp
#define PITCH_ALIGNED(v, align) (((v) + (align) - 1) & (~((align) - 1)))
uint32_t pixelBytes = (info.fourcc == NvDsCanFormatGREY ? 1 : 4);
uint32_t pitch = PITCH_ALIGNED(pixelBytes * info.width, 4);
```
GREY 格式測試檔的每行位元組數（pitch）必須 4-byte 對齊——單通道 GREY 影像寬度若非 4 的倍數會造成每行資料量與理論值不符，必須先補齊 pitch 再計算整張影像位元組數。

### 3. 自訂 FourCC 編碼巨集

```cpp
#define NVDS_MAKE_FOURCC(c0, c1, c2, c3) \
    ((uint32_t)(c0) | ((uint32_t)(c1)) << 8 | ((uint32_t)(c2)) << 16 | ((uint32_t)(c3)) << 24)
```
標準 FourCC 打包手法，與 GStreamer/V4L2 等多媒體框架慣用的格式識別碼寫法一致。

### 4. `video_template` 設定區塊——`nvdsvideotemplate` 外掛載入自訂比對演算法

```yaml
video_template:
  customlib_name: /opt/nvidia/deepstream/deepstream/lib/libnvds_vpicanmatch.so
  customlib_props: config-file:config_video_template_can_match.yaml
```
實際的「罐頭旋轉角度偵測」演算法完全不在本範例原始碼內，而是封裝在閉源的 `libnvds_vpicanmatch.so` 函式庫中，透過 `nvdsvideotemplate` 外掛以 `customlib_name`/`customlib_props` 參數動態載入。

### 5. 執行期信號處理與優雅關閉（C++11 `std::atomic`/`std::promise`）

```cpp
std::weak_ptr<DsCanContext> gAppCtx;
std::atomic_bool gStopped(false);
static void _intr_handler(int signum) {
    ShrdPtr<DsCanContext> canCtx = gAppCtx.lock();
    if (canCtx) { gStopped = true; } else { std::terminate(); }
}
```
與其他 C 範例慣用 `GMainLoop`/`g_timeout_add` 檢查中斷旗標不同，本範例用純 C++11 標準函式庫元件完成訊號安全關閉：`SIGINT` 處理常式只設定旗標（透過 `weak_ptr.lock()` 檢查物件是否仍存活，避免存取懸空指標），主迴圈以 `future.wait_for()` 輪詢等待。

## 三、與其他範例的關係

- `nvdsvideotemplate`／customlib 載入機制與 [[DS640-SRC-05-TestSR]] 的 Smart Record customlib 式思路相近（核心演算法封裝在外部函式庫中）。
- `USE_NEW_NVSTREAMMUX=yes` 強制新版 streammux 的寫法同 [[DS640-SRC-20-AudioApp]]。

## 相關筆記

- [[DS640-SRC-20-AudioApp]]
