---
title: BT.2100 HDR 色彩標準（PQ 與 HLG）詳解
source: 
author: 
published: 
created: 2026-12-15
description: 說明 ITU-R BT.2100-3 的 HDR-TV 參數，包括 BT.2020 原色、Y′CbCr 非恆定亮度矩陣、PQ（ST 2084）與 HLG 傳輸函式、窄範圍與全範圍量化，以及在 H.264 VUI 與 FFmpeg 中的標記值
categorization: streaming_media/Video_Information/Metadata_Header_Info
tags:
  - 色彩空間
  - BT.2100
  - HDR
  - PQ
  - HLG
  - BT.2020
  - YUV
  - 視訊
---

# BT.2100 HDR 色彩標準（PQ 與 HLG）詳解

ITU-R BT.2100 定義 HDR 電視（HDR-TV）的影像參數，用於製作與節目交換。它規定兩種傳輸方式：**PQ**（Perceptual Quantization，即 SMPTE ST 2084）與 **HLG**（Hybrid Log-Gamma）。色域採用 BT.2020 原色，因此不同於 [[BT.709]] 的色域。

本篇依據 ITU-R BT.2100-3（2025 年 2 月版）原文撰寫，各項數值皆已對照。SDR 標準見 [[BT.709]] 與 [[BT.601]]。

## 一、適用與目的

- **目的**：讓影像在更亮的顯示器上呈現正確亮度，提供更亮的高光與暗部細節，並擴大色域。
- **選擇**：製作與節目交換時，應使用 PQ 或 HLG 之一。原文建議 PQ 或 HLG 兩者擇一，**不應在同一流程中混用兩者的傳輸函式**。
- **HLG 的特點**：HLG 與舊有顯示器有一定相容性，PQ 則能以給定位元深度涵蓋非常大的亮度範圍。

## 二、色域與白點（Table 2）

| 原色 | x | y |
|---|---|---|
| R（630 nm） | 0.708 | 0.292 |
| G（532 nm） | 0.170 | 0.797 |
| B（467 nm） | 0.131 | 0.046 |
| 白點 D65 | 0.3127 | 0.3290 |

這組原色即 BT.2020。與 BT.709 相比，綠色與紅色的座標明顯外移，因此色域更寬。

## 三、Y′CbCr 矩陣（Table 6，非恆定亮度）

先求非線性 $R'G'B'$（PQ 或 HLG 的輸出），再計算：

$$
Y' = 0.2627\,R' + 0.6780\,G' + 0.0593\,B'
$$

$$
C_B = \frac{B' - Y'}{1.8814}, \qquad C_R = \frac{R' - Y'}{1.4746}
$$

這與 BT.2020 的非恆定亮度（NCL）係數一致，對應 H.264 VUI `matrix_coefficients` 9（KR = 0.2627、KB = 0.0593）。

## 四、PQ 傳輸函式（Table 4）

### EOTF（電子訊號 → 顯示亮度）

$$
F_D = 10000 \cdot \left( \frac{\max\left(E'^{1/m_2} - c_1,\; 0\right)}{c_2 - c_3\,E'^{1/m_2}} \right)^{1/m_1}
$$

其中 $E'$ 為 PQ 非線性值（範圍 $[0,1]$），$F_D$ 為顯示亮度（cd/m²）。

### 常數

| 常數 | 值 |
|---|---|
| $m_1$ | 2610 / 16384 = 0.1593017578125 |
| $m_2$ | 2523 / 4096 × 128 = 78.84375 |
| $c_1$ | 3424 / 4096 = 0.8359375 |
| $c_2$ | 2413 / 4096 × 32 = 18.8515625 |
| $c_3$ | 2392 / 4096 × 32 = 18.6875 |

### OETF（逆函式，顯示亮度 → 電子訊號）

$$
E' = \left( \frac{c_1 + c_2\,Y^{m_1}}{1 + c_3\,Y^{m_1}} \right)^{m_2}, \qquad Y = \frac{F_D}{10000}
$$

## 五、HLG 傳輸函式（Table 5）

HLG 的 OETF 為分段函式：

$$
E' = \begin{cases}
\sqrt{3E}, & 0 \le E \le \frac{1}{12} \\[6pt]
a\,\ln(12E - b) + c, & \frac{1}{12} < E \le 1
\end{cases}
$$

常數：

$$
a = 0.17883277,\qquad b = 1 - 4a = 0.28466892,\qquad c = 0.5 - a\ln(4a) = 0.55991073
$$

其中 $E$ 為場景線性光（範圍 $[0,1]$），$E'$ 為 HLG 非線性訊號。

### HLG 參考 OOTF（Table 5，原文）

$$
F_D = \text{OOTF}[E] = \alpha\,Y_S^{\gamma-1}\,E
$$

逐分量寫為 $R_D = \alpha Y_S^{\gamma-1} R_S$、$G_D = \alpha Y_S^{\gamma-1} G_S$、$B_D = \alpha Y_S^{\gamma-1} B_S$，其中：

- $F_D$：顯示線性分量的亮度（cd/m²）。
- $Y_S = 0.2627R_S + 0.6780G_S + 0.0593B_S$，為正規化的線性場景亮度。
- $\alpha$：使用者增益（cd/m²），代表 $L_W$，即無彩色（achromatic）像素的顯示器標稱峰值亮度。
- $\gamma$：系統 gamma，在標稱峰值 1000 cd/m² 時為 1.2。

Note 5f 規定其他峰值亮度時的 gamma：

$$
\gamma = 1.2 + 0.42\log_{10}\!\left(\frac{L_W}{1000}\right)
$$

超出 LW 400–2000 cd/m² 的延伸公式：$\gamma = 1.2\,\kappa^{\log_2(L_W/1000)}$，其中 $\kappa = 1.111$。

Note 5g 註明：較亮的背景與周圍環境下，系統 gamma 可以降低。

HLG 的 EOTF 定義為 $F_D = \text{OOTF}[\text{OETF}^{-1}(\max(0, (1-\beta)E' + \beta))]$，其中 $\beta$ 為使用者黑位階抬升。

### PQ 參考 OOTF（Table 4，原文）

$$
F_D = \text{OOTF}[E] = G_{1886}[G_{709}[E]]
$$

其中：

$$
E' = G_{709}[E] = \begin{cases}
1.099\,(59.5208\,E)^{0.45} - 0.099, & 1 \ge E > 0.0003024 \\
267.84\,E, & 0.0003024 \ge E \ge 0
\end{cases}
$$

$$
F_D = G_{1886}[E'] = 100\,E'^{\,2.4}
$$

也就是說，PQ 的參考 OOTF 先以 BT.709 的 OETF 形式（含 59.5208 的縮放）將場景光轉為非線性值，再以 BT.1886 的 2.4 次方 gamma 轉為顯示亮度（cd/m²）。

> 注意：PDF 抽取時部分上標與符號遺失（例如 Note 5i 的逆 OOTF 指數）。以上公式依抽取文字重建，若要排版精確，請對照原文 Table 4、Table 5 與 Note 5f。

## 六、量化（Table 9）

原文提供兩種範圍：

- **窄範圍（narrow）**：原文稱為預設，廣泛使用。
- **全範圍（full）**：原文註明「除非各方同意，不應用於節目交換」。

以 10-bit 為例（$n = 10$）：

| 訊號 | 窄範圍 | 全範圍 |
|---|---|---|
| Y′（R′G′B′） | $D = \text{Round}[(219E' + 16) \cdot 2^{n-8}]$，黑 64、白 940 | $D = \text{Round}[(2^n - 1)E']$，黑 0、白 1023 |
| C′B、C′R | $D = \text{Round}[(224E' + 128) \cdot 2^{n-8}]$，中性 512、正峰 960、負峰 64 | $D = \text{Round}[(2^n - 1)E' + 2^{n-1}]$，中性 512、正峰 1023、負峰 1 |

12-bit 的數值見原文 Table 9（窄範圍黑 256、白 3760；中性 2048）。

## 七、參考觀看環境（Table 3）

- 顯示器峰值亮度 ≥ 1000 cd/m²（針對小面積高光，不是全白畫面）
- 最低亮度（黑位階）≤ 0.005 cd/m²
- 周圍亮度 5 cd/m²，背景為 D65 中性灰

## 八、在標記與 API 中的對應

H.264（06/2026）Annex E：

| 欄位 | 值 | 意義 |
|---|---|---|
| `colour_primaries` | 9 | BT.2020-2 原色 |
| `matrix_coefficients` | 9 | BT.2020 non-constant luminance（BT.2100-2 Y′CbCr） |
| `transfer_characteristics` | 16 | PQ（SMPTE ST 2084） |
| `transfer_characteristics` | 18 | HLG（ARIB STD-B67） |

- **NVIDIA cuvid（`CUVIDEOFORMAT`）**：欄位與上表相同，詳見 [[CUVIDEOFORMAT]]。
- **FFmpeg**（已對照本機 `ffmpeg -h full` 列舉）：`-color_primaries bt2020`（9）、`-color_trc smpte2084`（16）或 `arib-std-b67`（18）、`-colorspace bt2020nc`（9）。

## 九、實作注意事項

1. PQ 與 HLG 的傳輸函式不同，訊號的亮度意義也不同，不可混用。
2. 矩陣為 BT.2020 NCL，不能套用 BT.709 或 BT.601 的係數。
3. 窄範圍是預設，全範圍需各方同意。
4. 色域超出 BT.709 時，顯示在 SDR 螢幕上需做色域映射，本篇不展開。

## 十、重點整理

- BT.2100 是 HDR 標準，提供 PQ 與 HLG 兩種傳輸函式。
- 色域為 BT.2020 原色，白點 D65。
- Y′CbCr 採用 BT.2020 NCL 係數：0.2627、0.6780、0.0593。
- 量化採窄範圍為預設，10-bit 黑為 64、白為 940。

## 相關筆記

- [[BT.709]]：HD 色彩標準
- [[BT.601]]：SD 色彩標準
- [[BT.601_vs_BT.709]]：SD 與 HD 比較
- [[CUVIDEOFORMAT]]：NVDEC 色彩欄位

```mermaid
mindmap
  root((BT.2100 HDR))
    色域
      BT.2020 原色
      白點 D65
    矩陣
      NCL 0.2627 0.6780 0.0593
      Cb 除以 1.8814
      Cr 除以 1.4746
    傳輸
      PQ ST 2084
        EOTF 最高 10000 cd per m2
      HLG
        分段對數 a 0.17883277
    量化
      窄範圍 預設
        10-bit 黑 64 白 940
      全範圍 需各方同意
    標記
      primaries 9
      matrix 9
      transfer 16 PQ
      transfer 18 HLG
```
