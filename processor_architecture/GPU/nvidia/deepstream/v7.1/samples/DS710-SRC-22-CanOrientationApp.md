---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-can-orientation-app
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-can-orientation-app/deepstream_can_main.cpp
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-can-orientation-app 原始碼解析：ds3d Context C API封裝GStreamer管線，YAML設定video_template自訂函式庫做罐頭旋轉角度偵測，支援多檔影像/原始GREY-RGBA資料/Basler工業相機模擬輸入
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - ds3d
  - NvDsVideoTemplate
  - BaslerCamera
  - IndustrialVision
---

# deepstream-can-orientation-app 原始碼解析

> 檔案：`deepstream_can_main.cpp`（約 215 行，主程式）＋ `deepstream_can_context.hpp`（約 123 行，C API 介面定義）＋ `deepstream_can_context.cpp`（約 31KB，實作，本篇僅摘要其角色，未逐行展開）。這是一支**工業視覺**範例：偵測罐頭（can）在畫面中的擺放角度（rotation），示範 DeepStream 的 `ds3d`（3D/自訂資料）C API 風格封裝，以及透過 `nvdsvideotemplate` 外掛載入自訂比對演算法函式庫。與其餘以 `main()` 直接操作 GStreamer 元素的範例不同，本範例把整個管線**封裝進一個不透明的 `DsCanContext` C API 物件**，`main()` 只呼叫 `NvDs_CanContext*` 系列函式。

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
`main()` 的流程被簡化為「Parse config → Create → Start → (迴圈送 frame 或等待) → Stop → Destroy」的標準生命週期，內部真正的 GStreamer pipeline 建構、`nvstreammux`／`nvdsvideotemplate`／sink 組裝全部封裝在 `deepstream_can_context.cpp`（約 31KB）裡，對外只曝露這組 C API。這種「`ds3d` Context」封裝風格也用於 DS 7.1 的光達（lidar）、感測器融合等 3D 相關範例（見 [[DS710-SRC-33-3dLidarSensorFusion]]），是為了讓同一套偵測核心可被不同語言/框架（C/C++、Python）呼叫而設計的穩定 ABI 邊界。

```cpp
std::shared_ptr<DsCanContext> canCtx(ctx, [](DsCanContext* c) {
    if (c) { NvDs_CanContextStop(c); NvDs_CanContextDestroy(c); }
});
```
用 `std::shared_ptr` 自訂 deleter 包裹 C API 指標，確保物件離開作用域時自動呼叫 Stop+Destroy，是 C API／RAII 互相搭配的常見手法。

## 二、程式碼功能分類

### 1. 三種輸入來源（`NvDsCanSrcType`）

```cpp
enum class NvDsCanSrcType : int { kNone = 0, kUri, kFrame, kBaslerCamera };
```
- `kUri`：YAML 設定 `source.uri` 指向 `multifile://...%04d.jpg`（多檔 JPG 序列，GStreamer `multifilesrc` 語法）或單檔 `file://`。
- `kFrame`：直接讀取 raw 影像資料檔（`.grey` 或 `.rgba`），由應用層的 `ProcessCtxRawFrames()` 自行用 `std::ifstream` 逐張讀取並呼叫 `NvDs_CanContextProcessFrame()` 送入 context，不經過 GStreamer source 元件，等同繞過 demux/decode，直接灌 raw frame。
- `kBaslerCamera`：透過 `gst-plugin-pylon`（`pylonsrc`）介接 Basler 工業相機，支援用 `PYLON_CAMEMU=1` 環境變數做相機模擬測試（無實體硬體也能跑）。

### 2. `ProcessCtxRawFrames`——手動像素 pitch 對齊讀檔

```cpp
#define PITCH_ALIGNED(v, align) (((v) + (align) - 1) & (~((align) - 1)))
uint32_t pixelBytes = (info.fourcc == NvDsCanFormatGREY ? 1 : 4);
uint32_t pitch = PITCH_ALIGNED(pixelBytes * info.width, 4);
uint32_t frameBytes = pitch * info.height;
```
`PITCH_ALIGNED` 是標準的「無條件捨去後再補齊到對齊邊界」巨集寫法（`(v+align-1) & ~(align-1)`，要求 `align` 為 2 的次方），README 特別註明 GREY 格式測試檔的每行位元組數（pitch）必須 4-byte 對齊——這是因為 GPU 紋理／DMA 傳輸通常要求特定記憶體對齊，單通道 GREY 影像寬度若非 4 的倍數會造成每行資料量與理論值不符，必須先補齊 pitch 再計算整張影像位元組數，否則讀檔會對不準。

### 3. 自訂 FourCC 編碼巨集

```cpp
#define NVDS_MAKE_FOURCC(c0, c1, c2, c3) \
    ((uint32_t)(c0) | ((uint32_t)(c1)) << 8 | ((uint32_t)(c2)) << 16 | ((uint32_t)(c3)) << 24)
const uint32_t NvDsCanFormatRGBA = NVDS_MAKE_FOURCC('R', 'G', 'B', 'A');
const uint32_t NvDsCanFormatGREY = NVDS_MAKE_FOURCC('G', 'R', 'E', 'Y');
```
標準 FourCC（四字元代碼）打包手法：四個字元依序放入 32-bit 整數的 byte 0~3（little-endian 記憶體佈局下字串 "RGBA" 讀起來正好是 `'A'<<24 | 'B'<<16 | 'G'<<8 | 'R'`），與 GStreamer/V4L2 等多媒體框架慣用的格式識別碼寫法一致，方便用單一 `uint32_t` 比較/傳遞像素格式而不必用字串比對。

### 4. `video_template` 設定區塊——`nvdsvideotemplate` 外掛載入自訂比對演算法

```yaml
video_template:
  customlib_name: /opt/nvidia/deepstream/deepstream/lib/libnvds_vpicanmatch.so
  customlib_props: config-file:config_video_template_can_match.yaml
```
實際的「罐頭旋轉角度偵測」演算法（README 稱為 can position/rotation 偵測，底層用影像比對 matching 技術）完全不在本範例原始碼內，而是封裝在閉源的 `libnvds_vpicanmatch.so` 函式庫中，透過 `nvdsvideotemplate` 外掛（對應 [[DS800-EXT-36-NvDsTemplate]] 的 `NvDsVideoTemplate`）以 `customlib_name`/`customlib_props` 參數動態載入，再用獨立的 `config_video_template_can_match.yaml` 設定比對參數。這說明本範例的重點在於「如何串接 DS pipeline 到一個外部專屬視覺演算法」，而非演算法本身。

### 5. 執行期信號處理與優雅關閉（C++11 `std::atomic`/`std::promise`）

```cpp
std::weak_ptr<DsCanContext> gAppCtx;
std::atomic_bool gStopped(false);
static void _intr_handler(int signum) {
    ShrdPtr<DsCanContext> canCtx = gAppCtx.lock();
    if (canCtx) { gStopped = true; } else { std::terminate(); }
}
...
std::promise<void> p;
std::future<void> future = p.get_future();
std::function<void()> waitQuitF = [&p]() { p.set_value(); };
NvDs_CanContextStart(ctx, CallFunc, &waitQuitF);
while (NvDs_CanContextIsRunning(ctx) && !gStopped) {
    if (future.wait_for(oneSec) != std::future_status::timeout) break;
}
```
與其他 C 範例慣用 `GMainLoop`/`g_timeout_add` 檢查中斷旗標不同，本範例用純 C++11 標準函式庫元件（`std::weak_ptr`＋`std::atomic_bool`＋`std::promise`/`std::future`）完成訊號安全關閉：`SIGINT` 處理常式只設定旗標（`gStopped`／透過 `weak_ptr.lock()` 檢查物件是否仍存活，避免在物件已銷毀時存取懸空指標），主迴圈以 `future.wait_for()` 輪詢等待 context 內部透過 `CallFunc` 回呼觸發的 `promise::set_value()`，兩種結束條件（使用者中斷、context 自然結束）統一匯流到同一個等待迴圈。

## 三、與其他範例的關係

- `ds3d` Context C API 封裝風格與 3D/光達類範例一致，見 [[DS710-SRC-33-3dLidarSensorFusion]]、[[DS710-SRC-31-3dActionRecognition]]。
- `nvdsvideotemplate`／customlib 載入機制對照 [[DS800-EXT-36-NvDsTemplate]]。
- `USE_NEW_NVSTREAMMUX=yes` 強制新版 streammux 的寫法同 [[DS710-SRC-20-AudioApp]]。

## 相關筆記

- [[DS710-SRC-20-AudioApp]]
- [[DS800-EXT-36-NvDsTemplate]]
