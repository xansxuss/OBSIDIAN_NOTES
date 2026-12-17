---
title: NPP Ch01 - What is NPP?
source: https://docs.nvidia.com/cuda/npp/introduction.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPP函式庫定位、五個標頭檔與十個子函式庫、靜態/動態連結建議、無狀態API與stream context重點
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - image-processing
  - signal-processing
  - nvidia
---

# 第 1 章 What is NPP?

## 1. 定位
NPP（NVIDIA Performance Primitives）是以 CUDA 加速 2D 影像與訊號處理的函式庫，重點在影像處理。兩種使用方式：
- 獨立函式庫：快速為應用程式加入 GPU 加速
- 協作函式庫：與自行撰寫的 CUDA kernel 搭配使用

## 2. 標頭檔(Header Files)
皆位於 CUDA Toolkit 的 `include/` 目錄：

| 檔案 | 用途 |
|------|------|
| `npp.h` | 總入口 |
| `nppdefs.h` | 資料型別/結構/列舉/常數（見 [[NPP-Ch05-DataTypesStructsEnums]]） |
| `nppcore.h` | 核心函式（見 [[NPP-Ch06-CoreNPPFunctions]]） |
| `nppi.h` | 影像處理總入口，實際分散在多個 `nppi_xxx.h` |
| `npps.h` | 訊號處理總入口，分散在多個 `npps_xxx.h` |

## 3. 函式庫檔案(Library Files)與十個子函式庫
NPP 分三大群組：

- **NPPC**：核心函式庫，所有應用程式都**必須**連結
- **NPPI**：影像處理，實際又拆成 9 個子庫
  - NPPIAL：算術與邏輯運算
  - NPPICC：色彩轉換與取樣
  - NPPIDEI：資料交換與初始化
  - NPPIF：濾波與電腦視覺
  - NPPIG：幾何轉換
  - NPPIM：形態學運算
  - NPPIST：統計與線性轉換
  - NPPISU：記憶體支援功能
  - NPPITC：閾值與比較運算
- **NPPS**：訊號處理

Windows 下對應 `nppc.lib`、`nppial.lib`…等 stub 函式庫（lib 目錄）與 DLL（bin 目錄）；Linux 下為 `libnppc.so.<major>.<minor>.<build>` 等動態函式庫。

## 4. 函式庫組織(Library Organization) — 連結建議
- **建議優先用靜態函式庫**：可減少載入與 CUDA runtime 啟動時間
- 若用動態函式庫，只連結實際用到的 NPPI 子庫可改善載入效能；但部分 NPPI 函式內部會呼叫其他 NPPI/NPPS 函式，可能需要額外連結
- NPPC 必須連結
- 編譯範例：
  ```bash
  # 動態連結
  nvcc app.cu -lnppc -lnppicc

  # 靜態連結（注意 _static 後綴）
  nvcc app.cu -lnppc_static -lnppicc_static
  # 或用 g++ 搭配：
  g++ app.o -lnppc_static -lnppicc_static -lcudart_static -lpthread -ldl
  ```

## 5. 重要版本變更紀錄
- NPP 為**無狀態（stateless）API**，預設 stream ID 為 0
- **12.5 版起**必須使用應用程式管理的 stream context（`NppStreamContext`，見 [[NPP-Ch05-DataTypesStructsEnums]]）
- `nppcore.h` 中僅剩 `nppGetVersion`（其餘查詢函式見 [[NPP-Ch06-CoreNPPFunctions]]）
- **12.4 起**部分回傳值由 `int` 改為 `size_t`，以支援超大影像
- **11.0 起**已棄用 `nppicom` JPEG 函式庫，建議改用 **NVJPEG**
- NPP 函式應為執行緒安全(thread-safe)

## 6. 支援硬體
所有支援 CUDA 的 NVIDIA 硬體皆可執行，實際效能依世代而異。

---
上一章：—｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch02-GeneralConventions]]
