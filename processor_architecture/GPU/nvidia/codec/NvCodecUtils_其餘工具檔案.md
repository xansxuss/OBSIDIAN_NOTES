---
title: Video Codec SDK 12.0.16 範例解析 - Utils 其餘工具檔案（ColorSpace + FFmpegDemuxer/Streamer + Logger + NvEncoderCLIOptions + BitDepth + crc + Resize）
source: Video_Codec_SDK_12.0.16/Samples/Utils/{ColorSpace.h/.cu, FFmpegDemuxer.h, FFmpegStreamer.h, Logger.h, NvEncoderCLIOptions.h, BitDepth.cu, crc.cu, Resize.cu}
author: NVIDIA
published:
created: 2026-12-11
description: 補充既有NvCodecUtils.md未涵蓋的Utils目錄檔案,含色彩空間轉換CUDA kernel、FFmpeg解多工/寫出封裝、簡易log系統、編碼器命令列參數解析、位元深度轉換/CRC校驗/影格縮放CUDA kernel
categorization: processor_architecture/GPU/nvidia/codec
tags:
  - NVIDIA
  - VideoCodecSDK
  - NvCodecUtils
  - CUDA
  - FFmpeg
  - utility-reference
---

# Utils 其餘工具檔案解析（補充 [[NvCodecUtils]] 未涵蓋部分）

> 既有的 [[NvCodecUtils]] 筆記已經涵蓋 `Samples/Utils/NvCodecUtils.h`（`YuvConverter`、`StopWatch` 等通用工具），本篇補齊同一個 `Utils/` 目錄下其餘未整理的檔案——這些是 AppDecode/AppEncode/AppTranscode 各範例共用的色彩轉換、容器讀寫、日誌與命令列參數輔助工具。

## 一、ColorSpace.h/.cu——YUV↔RGB 色彩空間轉換 CUDA kernel

```cpp
// ColorSpace.h: 定義色彩標準列舉與像素格式union
typedef enum ColorSpaceStandard { BT709=1, BT601=6, BT2020=9, ... } ColorSpaceStandard;
union BGRA32 { uint32_t d; uchar4 v; struct { uint8_t b,g,r,a; } c; };   // 8-bit交錯BGRA
union BGRA64 { uint64_t d; ushort4 v; struct { uint16_t b,g,r,a; } c; }; // 16-bit交錯BGRA(HDR用)

// ColorSpace.cu: 實際轉換kernel(以template處理BGRA32/RGBA32/BGRA64/RGBA64四種輸出格式共用邏輯)
__global__ static void YuvToRgbKernel(...);         // NV12(4:2:0半平面) → 交錯RGB/BGR
__global__ static void Yuv444ToRgbKernel(...);       // YUV444(4:4:4全平面) → 交錯RGB/BGR
__global__ static void YuvToRgbPlanarKernel(...);    // NV12 → 平面RGB/BGR(BGRP,R/G/B各自獨立平面)
template<class COLOR32> void Nv12ToColor32(...);     // 對外介面:依iMatrix(對應ColorSpaceStandard)選擇色彩矩陣係數做轉換
```
這是 [[VideoCodecSDK1216-AppDecode-02-顯示與影像格式輸出範例家族]] 中 AppDecImageProvider 用來把 NVDEC 原生 NV12/P016 輸出轉成 BGRA/BGRP 等格式的實際 CUDA kernel 實作。關鍵設計是用 **template** 參數化輸出的像素格式（`BGRA32`/`RGBA32`/`BGRA64`/`RGBA64`），同一套轉換數學（YUV→RGB 矩陣乘法，依 `iMatrix` 參數選擇 BT.601/BT.709/BT.2020 等不同色彩標準的係數）只需寫一次，透過 C++ template 顯式具現化（`template void Nv12ToColor32<BGRA32>(...)`）產生四種輸出格式各自的函式版本，避免程式碼重複。

## 二、FFmpegDemuxer.h——FFmpeg 解多工封裝類別

```cpp
class FFmpegDemuxer {
    AVFormatContext *fmtc = NULL;
    class DataProvider { ... };   // 抽象介面,讓資料來源可以是檔案或記憶體緩衝區(見AppDecMem的FileDataProvider實作)
    AVFormatContext *CreateFormatContext(const char *szFilePath) { avformat_open_input(&ctx, szFilePath, NULL, NULL); ... }
    bool Demux(uint8_t **ppVideo, int *pnVideoBytes, int64_t *pts = NULL) { /* av_read_frame循環,只保留視訊軌的壓縮封包 */ }
};
inline cudaVideoCodec FFmpeg2NvCodecId(AVCodecID id) { /* FFmpeg的AVCodecID枚舉 → NVDEC的cudaVideoCodec枚舉對照表 */ }
```
這是幾乎所有 AppDecode 範例共同依賴的解多工封裝，把 FFmpeg 的 `libavformat` C API（`avformat_open_input`/`av_read_frame` 等，可對照使用者 [[research/FFmpeg學習路徑]]）包裝成一個簡單的 `Demux()` 方法逐一吐出壓縮封包；`FFmpeg2NvCodecId()` 這個轉換函式是串接 FFmpeg 生態系與 NVDEC 原生 API 的關鍵橋樑——FFmpeg 用自己的 `AVCodecID` 列舉識別編碼格式，NVDEC 用自己的 `cudaVideoCodec` 列舉，兩者需要一張對照表才能互通。

## 三、FFmpegStreamer.h——FFmpeg 寫出封裝類別（編碼結果輸出）

```cpp
class FFmpegStreamer {
    avformat_alloc_output_context2(&oc, NULL, "mpegts", NULL);  // 或 "ivf" 容器格式
    bool Stream(uint8_t *pData, int nBytes, int nPts) { /* 將NVENC輸出的壓縮封包包裝成AVPacket, av_interleaved_write_frame()寫出 */ }
};
```
與 `FFmpegDemuxer` 對稱，是編碼端（NVENC）輸出壓縮封包後，要包裝成合法容器格式（MPEG-TS 串流或 IVF 裸串流檔）寫出時使用的輔助類別，用於 AppEncode 系列範例中需要產生可播放檔案的情境。

## 四、Logger.h——簡易多輸出端日誌系統

```cpp
namespace simplelogger {
enum LogLevel { TRACE, INFO, WARNING, ERROR, FATAL };
class Logger { bool ShouldLogFor(LogLevel l); char* GetLead(...); };
class LoggerFactory {
    static Logger* CreateFileLogger(...);      // 輸出到檔案
    static Logger* CreateConsoleLogger(...);   // 輸出到標準輸出(所有範例main.cpp開頭的 logger = ... 就是呼叫這個)
    static Logger* CreateUdpLogger(...);       // 輸出到UDP(方便遠端監看多台機器的log)
};
}
```
一個輕量級、不依賴第三方函式庫的自製日誌框架——所有範例原始碼開頭常見的 `simplelogger::Logger *logger = simplelogger::LoggerFactory::CreateConsoleLogger();` 這行就是來自這裡，提供了比裸 `printf`/`std::cout` 更結構化（含時間戳記、log等級過濾）但又比成熟日誌框架（如 spdlog）更輕量的折衷方案，三種輸出端（檔案/主控台/UDP）用同一個基底介面抽換，體現策略模式（Strategy Pattern）的設計。

## 五、NvEncoderCLIOptions.h——NVENC 編碼器命令列參數解析

```cpp
class NvEncoderInitParam {
    // 解析 "-codec h264" "-preset p4" "-tuninginfo hq" "-rc cbr" "-profile high" 等一系列命令列選項字串
    void SetInitParams(NV_ENC_INITIALIZE_PARAMS *pParams, NV_ENC_BUFFER_FORMAT eBufferFormat) {
        // 依解析結果填入 NV_ENC_INITIALIZE_PARAMS/NV_ENC_CONFIG 對應欄位
        // 例如 "-rc" 選項 → ParseString(...) → config.rcParams.rateControlMode
    }
    virtual bool IsCodecH264();   // 依選定的codec GUID判斷目前是否為H.264,決定後續profile等選項的解讀方式
};
```
這是所有 AppEncode 系列範例共用的命令列參數轉換層：把使用者在命令列輸入的人類可讀字串（`-codec h264 -preset p4 -rc cbr`）轉換成 [[nvEncodeAPI_h標頭檔解析]] 定義的 GUID 常數與列舉值，並直接填入 `NV_ENC_INITIALIZE_PARAMS`/`NV_ENC_CONFIG` 結構體——這一層的存在讓範例程式的 `main()` 不需要自己寫落落長的字串比對邏輯，是理解 AppEncode 範例「命令列選項如何對應到實際 NVENC 參數」的關鍵查詢點。

## 六、BitDepth.cu / crc.cu / Resize.cu——其他輔助 CUDA kernel

```cpp
// BitDepth.cu: 8-bit ↔ 16-bit 像素深度互轉(給一般8-bit內容要接上需要10-bit輸入的編碼流程、或反之使用)
void ConvertUInt8ToUInt16(uint8_t *dpUInt8, uint16_t *dpUInt16, ...);
void ConvertUInt16ToUInt8(uint16_t *dpUInt16, uint8_t *dpUInt8, ...);

// crc.cu: GPU上平行計算CRC校驗碼,用於驗證跨裝置/跨網路傳輸後的影格資料完整性
__global__ static void ComputeCRCKernel(uint8_t *pBuffer, uint32_t *crcValue);

// Resize.cu: 以CUDA Texture硬體雙線性濾波做NV12/P016影格縮放(對照CUDA125-SMP-5Domain-02-ImageProcessingFilters的bicubicTexture同類手法)
__global__ static void Resize(cudaTextureObject_t texY, cudaTextureObject_t texUv, ...);
void ResizeNv12(...); void ResizeP016(...);
```
`Resize.cu` 的實作手法與 [[CUDA125-SMP-5Domain-02-ImageProcessingFilters]] 中介紹的 bicubicTexture 範例高度相似——都是利用 CUDA Texture 硬體內建的雙線性濾波單元做影像縮放，比手寫 kernel 計算濾波權重更省算力；`crc.cu` 則提供了一個實務上容易被忽略但很重要的工具：當解碼/編碼管線橫跨多個裝置或透過網路傳輸影格資料時，用 GPU 平行計算的 CRC 校驗碼可以快速驗證資料在傳輸過程中是否損毀，而不需要把整張影格搬回 CPU 逐位元組比對。

## 相關筆記

- [[NvCodecUtils]]（同一個 Utils 目錄下的核心工具類別 `YuvConverter`/`StopWatch` 等，與本篇互補）
- [[NvEncoder類別解析]]（NvEncoderCLIOptions.h 轉換出的參數正是餵給這個類別的 `CreateEncoder()`/`Reconfigure()`）
- [[nvEncodeAPI_h標頭檔解析]]（NvEncoderCLIOptions.h 解析出的 GUID/列舉常數定義處）
- [[VideoCodecSDK1216-AppDecode-02-顯示與影像格式輸出範例家族]]（ColorSpace.h/.cu 實際被呼叫的範例）
- [[CUDA125-SMP-5Domain-02-ImageProcessingFilters]]（Resize.cu 的 Texture 硬體濾波手法與 bicubicTexture 範例相呼應）
