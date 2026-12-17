---
title: BT.601 色彩標準（Rec.601）詳解
source: 
author: 
published: 
created: 2026-12-14
description: 說明 ITU-R BT.601 的歷史、適用的 SD 制式、Y′CbCr 矩陣係數、兩組原色、傳輸特性、量化範圍，以及在 H.264/H.265、NVDEC、FFmpeg 中的標記值
categorization: streaming_media/Video_Information/Metadata_Header_Info
tags:
  - 色彩空間
  - BT.601
  - Rec.601
  - YUV
  - SDTV
  - 視訊
---

# BT.601 色彩標準（Rec.601）詳解

ITU-R BT.601（常簡稱 Rec.601）是數位標準解析度電視（SDTV）的色彩與取樣標準。它定義了 Y′CbCr 的亮度與色度矩陣，也定義了 525 行與 625 行制（NTSC 系與 PAL/SECAM 系）影像的取樣方式。

與 BT.709 的比較見 [[BT.601_vs_BT.709]]；HD 標準見 [[BT.709]]。

## 一、歷史與適用範圍

- **版本**：現行為 BT.601-7（2011 年 3 月），前一版為 BT.601-6（2007 年 1 月）。由 ITU-R 制定與維護。
- **適用制式**：
  - 525 行（60 Hz）：NTSC 系。
  - 625 行（50 Hz）：PAL / SECAM 系。
- **每行取樣**：SD 每行 720 個亮度取樣、360 個色差取樣（已核對 BT.601-7 表格）。有效掃描線數未於原文抽取結果中查到，本篇不列出。
- **取樣**：工作室標準為 4:2:2，亮度取樣頻率 13.5 MHz，色差取樣頻率 6.75 MHz（已核對 BT.601-7）。

## 二、Y′CbCr 矩陣係數

以 $R'G'B'$（gamma 後、正規化到 $[0,1]$）計算：

$$
Y' = K_r R' + K_g G' + K_b B', \qquad K_r = 0.299,\; K_g = 0.587,\; K_b = 0.114
$$

色差訊號：

$$
C_b = \frac{B' - Y'}{1.772} = 0.564\,(B' - Y'), \qquad C_r = \frac{R' - Y'}{1.402} = 0.713\,(R' - Y')
$$

反矩陣（YUV → RGB）：

$$
R' = Y' + 1.402\,C_r
$$

$$
G' = Y' - 0.344136\,C_b - 0.714136\,C_r
$$

$$
B' = Y' + 1.772\,C_b
$$

係數的意義：Kr 與 Kb 決定亮度中紅、藍的權重。BT.601 的綠色權重（0.587）低於 BT.709（0.7152），這反映了 601 的原色座標與 709 不同。

## 三、原色（Primaries）

BT.601 依制式有兩組原色。兩組的矩陣係數相同，但色域略有差別：

| 原色 | 525 行（BT.601-7 525／SMPTE 170M，NTSC 系） | 625 行（BT.601-7 625／BT.470 System B,G，PAL/SECAM 系） |
|---|---|---|
| R | x 0.630, y 0.340 | x 0.640, y 0.330 |
| G | x 0.310, y 0.595 | x 0.290, y 0.600 |
| B | x 0.155, y 0.070 | x 0.150, y 0.060 |

因此「BT.601」在程式裡常只代表矩陣，原色資訊不一定同時標記。

## 四、傳輸特性（Transfer Characteristics）

BT.601-7 §2.6.4 的 OETF 與 BT.709-6 的公式相同（已對照原文）：

$$
V = 1.099\,L^{0.45} - 0.099 \quad (L \ge 0.018), \qquad V = 4.5\,L \quad (L < 0.018)
$$

其中 $L$ 為線性光強度、$V$ 為非線性訊號。這也是為什麼 601 與 709 的差異主要在矩陣與原色，而不在 gamma。

## 五、量化範圍

8-bit 工作室格式使用 limited range：

- $Y' \to Y = 16 + 219\,Y'$，範圍 $[16, 235]$
- $C' \to C = 128 + 224\,C'$，範圍 $[16, 240]$

另有 full range $[0, 255]$ 的用法，但 BT.601-7 原文定義的是 limited range。判斷錯誤時，黑色會變灰、白色會發灰。

## 六、在標記與 API 中的對應

**H.264 / H.265 VUI**

| 欄位 | 值 | 意義 |
|---|---|---|
| `colour_primaries` | 5 | BT.601-7 625 行 |
| `colour_primaries` | 6 | BT.601 525 行（SMPTE 170M） |
| `transfer_characteristics` | 6 | BT.601（與 709 相同的 OETF） |
| `matrix_coefficients` | 5 | BT.601 625 行 |
| `matrix_coefficients` | 6 | BT.601 525 行 |

注意：`matrix_coefficients` 的 5 與 6 在矩陣上相同，差別只在原色。實際解碼時只需要矩陣即可。上表數值已對照 ITU-T H.264（06/2026）Annex E 的 Table E-3 至 E-5 原文。colour_primaries 5 的原文註記為 BT.601-7 625，6 為 BT.601-7 525；matrix_coefficients 5 與 6 同為 KR = 0.299、KB = 0.114，僅註記的行制不同。

**NVIDIA cuvid（`CUVIDEOFORMAT`）**：`color_primaries` 5 / 6、`matrix_coefficients` 5 / 6 表示 601。詳見 [[CUVIDEOFORMAT]]。NVDEC 的 `iMatrix` 參數與 DeepStream 的 `YUV420`（非 709 版）也對應 601。

**FFmpeg**

- 標記：`-colorspace smpte170m`（525 行）或 `bt470bg`（625 行）。
- 矩陣：`scale` 濾鏡使用 `in_color_matrix=bt601` / `out_color_matrix=bt601`。程式端可用 `sws_setColorspaceDetails()` 設定係數。詳見 [[sws_scale()]]。

**未指定的情況**：`matrix_coefficients` 為 2（Unspecified）時，慣例是 SD 解析度視為 601。這只是慣例，遇到時應手動指定。

## 七、實作注意事項

1. SD 影片（480 或 576 掃描線）預設視為 601，但仍應先看標記。
2. 只要矩陣對，原色差異通常可忽略；要做精確色彩管理時才需要區分 525 與 625。
3. OpenCV 的 YUV→BGR 轉換（`modules/imgproc/src/color_yuv.simd.hpp`）使用 1.773、−0.344、−0.714、1.403 等係數，是 BT.601 係數的近似值，並以 1.164(Y−16) 處理 limited range。處理 HD 影片時仍要自行確認矩陣。

## 八、重點整理

- BT.601 是 SDTV 標準，Kr = 0.299、Kb = 0.114。
- 分為 525 行與 625 行兩組原色，OETF 與 709 相同。
- 量化範圍通常是 limited（16–235、16–240）。
- 標記值：`matrix_coefficients` 5 / 6。

## 相關筆記

- [[BT.601_vs_BT.709]]：兩者比較
- [[BT.709]]：HD 標準
- [[影像取樣格式(YUV_RGB)詳解]]：YUV 取樣格式與記憶體排列
- [[CUVIDEOFORMAT]]：NVDEC 色彩欄位
- [[sws_scale()]]：FFmpeg 色彩空間轉換

```mermaid
mindmap
  root((BT.601 Rec.601))
    歷史
      ITU-R 制定與維護
      BT.601-7 2011 現行
    適用
      525 行 NTSC 系
      625 行 PAL SECAM 系
      每行 720 亮度取樣
    矩陣
      Kr 0.299
      Kg 0.587
      Kb 0.114
      Cb 除以 1.772
      Cr 除以 1.402
    原色
      525 行 SMPTE 170M
      625 行 BT.601-7 625
    傳輸
      OETF 與 709 相同
    量化
      Limited 16 到 235
      Full 0 到 255
    標記
      matrix 5 或 6
      colour_primaries 5 或 6
    工具
      FFmpeg smpte170m bt470bg
      sws in_color_matrix bt601
```
