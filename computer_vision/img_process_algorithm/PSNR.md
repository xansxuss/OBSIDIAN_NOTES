---
title: PSNR 峰值訊噪比
source: 
author: 
published: 
created: 2026-12-15
description: 峰值訊噪比（Peak Signal-to-Noise Ratio）的定義、由 MSE 推導的公式、dB 數值規律、使用注意與限制
categorization: computer_vision/img_process_algorithm
tags:
  - PSNR
  - image-quality
  - video-codec
  - evaluation-metric
---

## 基本概念

**PSNR（Peak Signal-to-Noise Ratio，峰值訊噪比）** 是衡量失真影像品質的指標，單位為 dB（分貝）。數值越高，代表失真越小、與原圖越接近。

它是**全參考（Full-Reference）**指標：計算時必須同時有無失真的原圖與失真後的影像。

前置知識：PSNR 的核心是 [[MSE]]（均方誤差），先理解 MSE 會更容易理解 PSNR。

---

## 公式

PSNR 由 MSE 推導而來：

$$
\text{PSNR} = 10 \cdot \log_{10}\!\left(\frac{\text{MAX}^2}{\text{MSE}}\right)
$$

等價寫法：

$$
\text{PSNR} = 20 \cdot \log_{10}\!\left(\frac{\text{MAX}}{\sqrt{\text{MSE}}}\right)
$$

- **MAX**：像素可能的最大值。8 bit 影像為 255，10 bit 為 1023。
- **MSE**：均方誤差。
- MSE = 0（兩張影像完全相同）時，PSNR 為 ∞。

---

## 三個步驟的意義

1. **算 MSE**：得到平均平方誤差，單位不直觀。
2. **除以 MAX²**：把誤差換成相對於最大訊號的比例，讓不同位元深度的影像可以比較。
3. **取對數並乘以 10**：把比例轉成 dB。原因有二：
   - 數值範圍變得好讀，大多落在 20 到 50 左右。
   - 人對亮度變化的感受大致接近對數關係，數值變化比較符合主觀強弱。

---

## 數值範例

以 8 bit 灰階影像（MAX = 255，MAX² = 65025）為例：

| MSE | PSNR（dB） | 意義 |
|---|---|---|
| 0 | ∞ | 完全相同 |
| 1 | 48.13 | 平均每像素誤差約 1 級，幾乎看不出差異 |
| 10 | 38.13 | 輕微失真 |
| 100 | 28.13 | 明顯可見的失真 |
| 1000 | 18.13 | 嚴重失真 |

**規律**：MSE 每增加一倍，PSNR 下降約 3 dB，因為 10·log₁₀2 ≈ 3.01。

---

## 常見數值參考

有損影片或影像壓縮的 PSNR 通常落在 30 到 50 dB 之間，數值越高代表失真越小。但這只是概念上的參考，實際判斷要看內容類型、編碼條件與觀看需求。

**不同 PSNR 數值之間的比較**只在相同條件下才有意義：相同 MAX、相同資料集、相同計算方式。

---

## 計算方式的注意事項

**彩色影像**

- RGB 三通道分別計算 MSE 再平均。
- 轉到 YUV 只用亮度 Y 計算，即 Y-PSNR，影片編碼論文常用此做法。

兩種做法數值不同，報告時要註明用哪一種。

**影片**

- 逐幀計算 PSNR 後取平均。
- 或把所有幀的 MSE 合併後再算 PSNR。

兩者結果通常接近，但不完全相同。

**MAX 的選擇**：必須與影像位元深度一致。8 bit 用 255，10 bit 用 1023，設錯會讓結果整體偏移。

---

## 限制

- **與人眼感受不完全一致**：PSNR 逐像素比較，不考慮人眼的結構感知與遮蔽效應。
- **平移的懲罰過大**：整張影像平移 1 個像素，內容看起來幾乎沒變，但 PSNR 可能大幅下降。
- **同分數不同畫質**：均勻雜訊與局部模糊可能得到相同的 PSNR，但主觀差異很大。

因此 PSNR 適合用於快速、大量、客觀的數值比較，不適合單獨判斷「看起來好不好」。搭配 [[SSIM]] 或主觀評估會更可靠。

---

## 程式範例

```python
from skimage.metrics import peak_signal_noise_ratio

psnr = peak_signal_noise_ratio(ref, dist, data_range=255)
```

- `data_range` 必須與位元深度相符。
- OpenCV 也提供 `cv2.PSNR(ref, dist)`，但要留意它的輸入型別與 MAX 設定。

---

## 心智圖

```mermaid
mindmap
  root((PSNR 峰值訊噪比))
    定義
      全參考指標
      單位 dB 越高越好
    公式
      由 MSE 推導
      MAX 8bit 為 255 10bit 為 1023
      MSE 為 0 時為無限大
    dB 規律
      MSE 加倍 PSNR 降約 3 dB
      取對數 符合主觀感受
    計算注意
      彩色 RGB 或 Y 通道
      影片 逐幀平均或合併
      MAX 要與位元深度一致
    限制
      逐像素 不考慮結構
      平移懲罰過大
      同分數可能畫質不同
```
