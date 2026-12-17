---
title: WarpAffine
source: https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html
author: 
published: 
created: 2026-11-05
description: 仿射變換原理與 C++ 實作：2×3 矩陣、反向映射、雙線性插值，YOLO letterbox 前處理核心
categorization: computer_vision/img_process_algorithm
tags:
  - warpAffine
  - affine-transform
  - image-preprocessing
  - YOLO
  - letterbox
  - bilinear-interpolation
  - CUDA
  - CPP
---

## 數學原理

WarpAffine 是「線性變換 + 平移」的座標映射，以 2×3 矩陣表示：

```
| x_s |   | a b c |   | x_d |
| y_s | = | d e f | × | y_d |
                        | 1  |
```

展開：
```
x_s = a*x_d + b*y_d + c
y_s = d*x_d + e*y_d + f
```

**可處理**：旋轉、縮放、平移、剪切（Shear）  
**做不到**：透視變換（需要 warpPerspective，3×3 矩陣）

---

## 為什麼用反向映射（Backward Mapping）

| 方向 | 問題 |
|---|---|
| 正推（src → dst） | 會有空洞（Holes），某些 dst pixel 沒人填 |
| 反推（dst → src） | 每個 dst pixel 主動去 src 找值，保證填滿 |

實務上 CUDA/OpenCV/TensorRT 都使用：

```
iterate dst → compute src → bilinear sample
```

---

## 插值方法

反推後的 (x_s, y_s) 幾乎不是整數，需要插值：

| 方法 | 速度 | 品質 | 適用 |
|---|---|---|---|
| 最近鄰（Nearest） | 最快 | 低（鋸齒） | 語意分割標籤圖 |
| 雙線性（Bilinear） | 適中 | 高 | YOLO 前處理 |

雙線性取四個鄰近點加權平均，權重為小數部分 (dx, dy)。

---

## 邊界處理

| 策略 | 說明 | 使用場景 |
|---|---|---|
| Clamp | 超出邊界 → 卡在邊界像素 | - |
| Constant（補 0） | 超出邊界 → 填 0 | YOLO letterbox（預設） |
| Mirror / Wrap | 鏡像或循環 | 學術論文 |

YOLO/TensorRT pipeline 幾乎清一色用 `out-of-bound → 0`，原因：deterministic、好 debug、不污染特徵。

---

## C++ 實作（不使用 OpenCV）

### 資料結構

```cpp
struct AffineMatrix {
    float m[6]; // [a, b, c, d, e, f]  row-major
    // x_s = m[0]*x_d + m[1]*y_d + m[2]
    // y_s = m[3]*x_d + m[4]*y_d + m[5]
};
```

### 雙線性插值（核心）

```cpp
inline float bilinearSample(
    const uint8_t* src,
    int srcW, int srcH, int srcStride,
    float x, float y)
{
    int x0 = static_cast<int>(x);
    int y0 = static_cast<int>(y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    if (x0 < 0 || y0 < 0 || x1 >= srcW || y1 >= srcH)
        return 0.0f;    // out-of-bound → 0（YOLO style）

    float dx = x - x0;
    float dy = y - y0;

    float v00 = src[y0 * srcStride + x0];
    float v01 = src[y0 * srcStride + x1];
    float v10 = src[y1 * srcStride + x0];
    float v11 = src[y1 * srcStride + x1];

    float v0 = v00 + dx * (v01 - v00);  // x 方向插值
    float v1 = v10 + dx * (v11 - v10);
    return v0 + dy * (v1 - v0);          // y 方向插值
}
```

### WarpAffine 主迴圈（Backward Mapping）

```cpp
void warpAffineCPU(
    const uint8_t* src, int srcW, int srcH, int srcStride,
    uint8_t*       dst, int dstW, int dstH, int dstStride,
    const AffineMatrix& M)
{
    const float a = M.m[0], b = M.m[1], c = M.m[2];
    const float d = M.m[3], e = M.m[4], f = M.m[5];

    for (int y = 0; y < dstH; ++y) {
        for (int x = 0; x < dstW; ++x) {
            float srcX = a * x + b * y + c;
            float srcY = d * x + e * y + f;

            float val = bilinearSample(src, srcW, srcH, srcStride, srcX, srcY);
            dst[y * dstStride + x] = static_cast<uint8_t>(val + 0.5f);
        }
    }
}
```

### Letterbox Affine Matrix（YOLO 前處理）

```cpp
// 注意：這是 dst → src 的矩陣（backward mapping 用）
AffineMatrix makeLetterboxAffine(int srcW, int srcH, int dstW, int dstH)
{
    float scale = std::min(dstW / (float)srcW, dstH / (float)srcH);
    float newW = srcW * scale;
    float newH = srcH * scale;
    float tx = (dstW - newW) * 0.5f;
    float ty = (dstH - newH) * 0.5f;

    AffineMatrix M;
    M.m[0] = 1.0f / scale;  M.m[1] = 0.0f;         M.m[2] = -tx / scale;
    M.m[3] = 0.0f;           M.m[4] = 1.0f / scale; M.m[5] = -ty / scale;
    return M;
}
```

**常見 bug**：matrix 方向搞反（寫成 src → dst 而非 dst → src）。

---

## YOLO 前處理中的核心角色

WarpAffine 一次解決三件事：
1. **Resize**：縮放到目標尺寸
2. **Letterbox**：縮放 + 平移，保持長寬比
3. **幾何對齊**：只要保留 affine matrix，後處理可用逆矩陣將 bbox 映射回原圖

---

## 搬到 CUDA 的對應關係

| CPU | CUDA |
|---|---|
| `for y in range(dstH)` | `blockIdx.y * blockDim.y + threadIdx.y` |
| `for x in range(dstW)` | `blockIdx.x * blockDim.x + threadIdx.x` |
| `bilinearSample()` | `__device__ inline` function |
| `out-of-bound → 0` | 同樣策略，與 TensorRT plugin 對齊 |

---

## 工程師的現實

真正難的不是數學（只佔 5%），而是：
- memory layout（HWC / CHW 轉換）
- pitch（有 padding 的記憶體對齊）
- batch 處理
- CUDA stream safety
- 邊界條件處理
