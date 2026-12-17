---
title: "CUDA Programming Guide Ch15 - Texture Fetching"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#texture-fetching"
author: ""
published: ""
created: 2026-11-07
description: "說明紋理讀取的數學公式：最近鄰取樣與雙線性過濾的索引計算方式。"
categorization: "GPU/CUDA/紋理記憶體"
tags:
  - CUDA
  - 紋理記憶體
  - TextureFetch
  - LinearFiltering
---

## 概述

本章說明紋理讀取函式（Texture Functions）回傳值的計算公式，取決於紋理物件的各種屬性（詳見 [[CUDA-Programming-Guide-07-CppLanguageExtensions]] 的紋理記憶體章節）。

紋理陣列 `T` 的維度：
- 一維：`N` 個 texel
- 二維：`N × M` 個 texel
- 三維：`N × M × L` 個 texel

座標形式：
- **非正規化**：`x, y, z`（直接像素座標）
- **正規化**：`x/N, y/M, z/L`（範圍 [0, 1)）

---

## 15.1 最近鄰取樣（Nearest-Point Sampling）

最簡單的過濾模式，直接取最接近的 texel：

| 維度 | 公式 |
|------|------|
| 1D | `tex(x) = T[i]`，其中 `i = floor(x)` |
| 2D | `tex(x,y) = T[i,j]`，其中 `i = floor(x)`，`j = floor(y)` |
| 3D | `tex(x,y,z) = T[i,j,k]`，其中 `i = floor(x)`，`j = floor(y)`，`k = floor(z)` |

> 對整數紋理，回傳值可選擇性地映射到 `[0.0, 1.0]`。

---

## 15.2 線性過濾（Linear Filtering）

**只適用於浮點紋理**。對相鄰 texel 進行插值：

### 一維線性過濾

$$\text{tex}(x) = (1-\alpha)\,T[i] + \alpha\,T[i+1]$$

其中：
- `i = floor(x_B)`，`x_B = x - 0.5`
- `α = \text{frac}(x_B)`（小數部分）

### 二維線性過濾（雙線性插值）

$$\text{tex}(x,y) = (1-\alpha)(1-\beta)\,T[i,j] + \alpha(1-\beta)\,T[i+1,j] + (1-\alpha)\beta\,T[i,j+1] + \alpha\beta\,T[i+1,j+1]$$

其中：
- `i = floor(x_B)`，`x_B = x - 0.5`，`α = frac(x_B)`
- `j = floor(y_B)`，`y_B = y - 0.5`，`β = frac(y_B)`

### 三維線性過濾（三線性插值）

擴展至第三維：

$$\text{tex}(x,y,z) = \sum_{i\in\{0,1\}} \sum_{j\in\{0,1\}} \sum_{k\in\{0,1\}} w_{ijk}\,T[i_0+i,\,j_0+j,\,k_0+k]$$

權重 $w_{ijk}$ 由 $\alpha, \beta, \gamma$ 的組合決定（類比二維情形）。

---

## 15.3 Mip-Map 過濾

當使用 Mip-Map 紋理時，依據 `level of detail (LOD)` 值 $\lambda$ 決定使用哪個 Mip 層或在兩層之間插值：

- `λ ≤ 0`：使用基礎層（最高解析度）
- `0 < λ < \text{maxMipmapLevelClamp}`：在相鄰兩層間線性插值
- `λ ≥ \text{maxMipmapLevelClamp}`：使用最低解析度層

---

## 程式碼範例

```cpp
// 建立紋理物件（2D 線性過濾）
cudaTextureDesc texDesc = {};
texDesc.filterMode = cudaFilterModeLinear;   // 線性過濾
texDesc.addressMode[0] = cudaAddressModeClamp;
texDesc.addressMode[1] = cudaAddressModeClamp;
texDesc.normalizedCoords = 1;               // 使用正規化座標

cudaTextureObject_t texObj;
cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);

// Kernel 中取樣
__global__ void kernel(cudaTextureObject_t tex, float* out, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    // 正規化座標
    float u = (x + 0.5f) / W;
    float v = (y + 0.5f) / H;
    out[y * W + x] = tex2D<float>(tex, u, v);  // 雙線性取樣
}
```

---

## 相關章節

- [[CUDA-Programming-Guide-07-CppLanguageExtensions]]：紋理物件建立 API
- [[CUDA-Programming-Guide-05-PerformanceGuidelines]]：紋理快取效能
