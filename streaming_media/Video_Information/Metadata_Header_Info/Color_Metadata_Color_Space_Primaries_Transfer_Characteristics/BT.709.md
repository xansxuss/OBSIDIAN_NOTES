---
title: BT.709 色彩標準（Rec.709）詳解
source: 
author: 
published: 
created: 2026-12-14
description: 說明 ITU-R BT.709 的適用 HD 制式、Y′CbCr 矩陣係數、D65 原色與色域、傳輸特性、量化範圍，以及在 H.264/H.265、NVDEC、FFmpeg 中的標記值
categorization: streaming_media/Video_Information/Metadata_Header_Info
tags:
  - 色彩空間
  - BT.709
  - Rec.709
  - YUV
  - HDTV
  - 視訊
---

# BT.709 色彩標準（Rec.709）詳解

ITU-R BT.709（Rec.709）是高畫質電視（HDTV）的色彩標準，定義了 HD 解析度下的 Y′CbCr 矩陣、原色與傳輸特性。它的原色與白點與 sRGB 相同（H.264 Table E-3 註記 sRGB 對應 colour_primaries 1）。

與 SD 標準的比較見 [[BT.601_vs_BT.709]]；SD 標準見 [[BT.601]]。

## 一、歷史與適用範圍

- **版本**：現行為 BT.709-6（2015 年 6 月）。歷代版本包括 BT.709-1（1993）、BT.709-3（1998）、BT.709-5（2002），本篇以 BT.709-6 為準。
- **適用解析度**：BT.709-6 原文的 HD 格式為 1920 個亮度取樣、1080 行（§2.2、§2.4）。720p 等其他格式在本次原文抽取中未查到，文中不列出其取樣數。
- **與 HDR 的關係**：BT.2100-3（已核對原文）規範 HDR-TV 使用 PQ 或 HLG 傳輸函式，其色域表的原色為 R(0.708, 0.292)、G(0.170, 0.797)、B(0.131, 0.046)，即 BT.2020 原色。因此 HDR 內容不使用本篇的 BT.709 原色。

## 二、Y′CbCr 矩陣係數

以 $R'G'B'$（gamma 後、正規化到 $[0,1]$）計算：

$$
Y' = 0.2126\,R' + 0.7152\,G' + 0.0722\,B'
$$

色差訊號：

$$
C_b = \frac{B' - Y'}{1.8556} = 0.5389\,(B' - Y'), \qquad C_r = \frac{R' - Y'}{1.5748} = 0.6350\,(R' - Y')
$$

反矩陣（YUV → RGB）：

$$
R' = Y' + 1.5748\,C_r
$$

$$
G' = Y' - 0.1873\,C_b - 0.4681\,C_r
$$

$$
B' = Y' + 1.8556\,C_b
$$

係數意義：BT.709 的 Kr = 0.2126、Kb = 0.0722，綠色權重（0.7152）高於 BT.601。這讓亮度更貼近 HD 螢幕的原色特性。

## 三、原色與白點

| 原色 | x | y |
|---|---|---|
| R | 0.640 | 0.330 |
| G | 0.300 | 0.600 |
| B | 0.150 | 0.060 |
| 白點（D65） | 0.3127 | 0.3290 |

這組原色與 sRGB 相同。因此 BT.709 的色域比 BT.2020 窄，但與多數顯示器與電腦螢幕一致。

## 四、傳輸特性（Transfer Characteristics）

BT.709 的 OETF（線性光 → 非線性訊號）：

$$
V = 1.099\,L^{0.45} - 0.099 \quad (L \ge 0.018), \qquad V = 4.5\,L \quad (L < 0.018)
$$

其中 $L$ 為線性光強度、$V$ 為非線性訊號。這套 OETF 與 BT.601-7 §2.6.4 的公式相同（已對照原文）。BT.709-6 只定義攝影端的 OETF，不定義 EOTF。顯示端的 EOTF 通常參考 BT.1886，其參考指數為 γ = 2.404（已核對 ITU-R BT.1886 原文）。顯示端 EOTF 與 sRGB 的 EOTF 不完全相同，色彩管理時要注意。

## 五、量化範圍

8-bit 的 BT.709 影片通常使用 limited range：

- $Y = 16 + 219\,Y'$，範圍 $[16, 235]$
- $C = 128 + 224\,C'$，範圍 $[16, 240]$

另有 full range $[0, 255]$ 的用法，但 BT.709-6 原文定義的是 limited range。範圍錯誤時，黑色與白色的位階會偏移。

## 六、在標記與 API 中的對應

**H.264 / H.265 VUI**

| 欄位 | 值 | 意義 |
|---|---|---|
| `colour_primaries` | 1 | BT.709 |
| `transfer_characteristics` | 1 | BT.709 |
| `matrix_coefficients` | 1 | BT.709 |

三個欄位都為 1 時，表示完整的 BT.709 色彩定義。數值已對照 ITU-T H.264（06/2026）Annex E 的 Table E-3 至 E-5 原文。

**NVIDIA cuvid（`CUVIDEOFORMAT`）**：`matrix_coefficients` 為 1 即為 BT.709。詳見 [[CUVIDEOFORMAT]]。NVDEC 的 CUDA 轉換程式以 `iMatrix` 選擇 709 係數；DeepStream 的 `YUV420_709` 與 `YUV420_709_ER`（ER 表示 extended range）即為 709 的格式。

**FFmpeg**

- 標記：`-colorspace bt709 -color_primaries bt709 -color_trc bt709`。
- 矩陣：`scale` 濾鏡使用 `in_color_matrix=bt709` / `out_color_matrix=bt709`。程式端可用 `sws_setColorspaceDetails()` 設定係數。詳見 [[sws_scale()]]。

**未指定的情況**：`matrix_coefficients` 為 2（Unspecified）時，慣例是 HD 解析度視為 709。這只是慣例，遇到時應手動指定。

## 七、實作注意事項

1. 1280 以上的寬度或 720 以上的高度，通常應視為 709；但仍優先依標記判斷。
2. 若要顯示正確，需同時處理矩陣、範圍與 EOTF，只換矩陣不夠。
3. 要和 sRGB 的影像混合時，原色相同，但 EOTF 不同，需做轉換。

## 八、重點整理

- BT.709 是 HDTV 標準，Kr = 0.2126、Kb = 0.0722。
- 原色與白點（D65）與 sRGB 相同。
- OETF 與 BT.601-7 相同；BT.709-6 不定義 EOTF，顯示端參考 BT.1886。
- 標記值：`matrix_coefficients` 1，`colour_primaries` 1，`transfer_characteristics` 1。

## 相關筆記

- [[BT.601_vs_BT.709]]：兩者比較
- [[BT.601]]：SD 標準
- [[影像取樣格式(YUV_RGB)詳解]]：YUV 取樣格式與記憶體排列
- [[CUVIDEOFORMAT]]：NVDEC 色彩欄位
- [[sws_scale()]]：FFmpeg 色彩空間轉換

```mermaid
mindmap
  root((BT.709 Rec.709))
    歷史
      BT.709-1 1993
      BT.709-5 2002
      BT.709-6 2015 現行
    適用
      1080 行 每行 1920 亮度取樣
      HDR 改用 BT.2100 PQ 或 HLG
    矩陣
      Kr 0.2126
      Kg 0.7152
      Kb 0.0722
      Cb 除以 1.8556
      Cr 除以 1.5748
    原色
      與 sRGB 相同
      白點 D65
    傳輸
      OETF 與 601 相同
      EOTF 參考 BT.1886
    量化
      Limited 16 到 235
      Full 0 到 255
    標記
      matrix 1
      colour_primaries 1
      transfer 1
    工具
      FFmpeg bt709
      NVDEC iMatrix
      DeepStream YUV420_709
```
