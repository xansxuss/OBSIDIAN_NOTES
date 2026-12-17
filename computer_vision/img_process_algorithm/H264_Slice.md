---
title: H.264 Slice 結構
source: https://blog.csdn.net/u011487024/article/details/153402405
author: 
published: 
created: 2026-11-05
description: H.264/AVC 中的 Slice 概念、類型（I/P/B/SP/SI）、Macroblock 層級結構與 NAL 封裝
categorization: computer_vision/img_process_algorithm
tags:
  - H264
  - video-codec
  - slice
  - macroblock
  - NAL
  - video-compression
  - AVC
---

## 基本概念

在 H.264/AVC 標準裡，**Slice（片）** 是一個 Frame 的一部分，可**獨立解碼**。

層級結構：

```
Frame / Picture
  └─ Slice（1 或多個）
       └─ Macroblock（16×16 pixels）
            └─ 亮度（Luma）+ 色度（Chroma）資訊
```

Slice 是「最小可解碼單位」，每個 Slice 的編碼過程相互獨立。

---

## Slice 類型

| 類型 | 全名 | 說明 |
|---|---|---|
| I-Slice | Intra Slice | 全部 Macroblock 都是幀內編碼，不依賴其他幀，GOP 開頭 |
| P-Slice | Predictive Slice | 依賴**前一幀**進行運動補償 |
| B-Slice | Bi-directional Slice | 依賴**前後兩幀**，壓縮效率最高，但解碼延遲大 |
| SP-Slice | Switching P | 用於碼流切換、網路適應場景 |
| SI-Slice | Switching I | 用於錯誤恢復，僅含 SI Macroblock |

### IDR Frame
IDR（Instantaneous Decoding Refresh）是特殊 I-Frame：
- 後面所有 Frame 均不引用 IDR 之前的幀
- 是隨機訪問（Random Access）的進入點

---

## Slice 與 Macroblock 的關係

```
Frame
 ├─ Slice 0
 │   ├─ Macroblock 0  (16×16 px)
 │   ├─ Macroblock 1
 │   └─ …
 └─ Slice 1
     ├─ Macroblock 0
     ├─ Macroblock 1
     └─ …
```

Slice 可跨行跨列排列 Macroblock，取決於編碼器的 slice_map 設定。

---

## NAL 封裝結構

Slice 封裝於 **NALU（Network Abstraction Layer Unit）** 中：

```
[Start Code] [NAL Header] [Slice Header] [Macroblock Data]
```

| 欄位 | 內容 |
|---|---|
| Start Code | 0x00 00 00 01（起始碼） |
| NAL Header | nal_unit_type：IDR=5, P=1, B=2, SP=3, SI=4 |
| Slice Header | slice_id, frame_number, QP, motion vector info |
| Macroblock Data | 實際壓縮後的像素資訊 |

---

## 為什麼要切 Slice？

| 優點 | 說明 |
|---|---|
| 容錯（Error Resilience） | 丟失一個 Slice 不影響整張圖，限制錯誤傳播範圍 |
| 並行解碼（Parallel Decoding） | GPU/多核 CPU 可同時解碼不同 Slice |
| 位元率控制 | 可精確控制每個 Slice 的 bit 量 |

| 缺點 | 說明 |
|---|---|
| 開銷增加 | 每個 Slice 都有 Header，增加碼流大小 |
| 壓縮效率降低 | 分片減少可參考資訊 |
| 複雜度增加 | 編解碼器都需額外處理 |

---

## 實際應用場景

### 網路傳輸
- 錯誤恢復：丟包只影響單一 Slice，快速恢復
- 漸進傳輸：先傳 I-Slice，再補 B/P-Slice

### 即時編碼
- 並行編碼：多核心同時處理多個 Slice
- 延遲控制：分片可減少編碼延遲

### 嵌入式解碼最佳化
- 記憶體管理：按 Slice 分批解碼，降低 peak memory
- 硬體加速：Slice 是硬體解碼的分工單位

---

## 最佳實踐

- **分片策略**：根據網路狀況與內容複雜度調整 Slice 數量，平衡容錯與編碼效率
- **Slice 大小**：太大 → 一個壞 Slice 影響範圍大；太小 → Header 開銷高
- **H.265/HEVC 的 Tile**：H.265 引入 Tile 機制，提供更彈性的並行解碼分塊
