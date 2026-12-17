---
title: DCT 離散餘弦轉換
source: 
author: 
published: 
created: 2026-10-15
description: 只用餘弦基底、輸入輸出皆為實數的轉換，因能量集中特性成為 JPEG 與影音壓縮的核心。
categorization: math/signal_processing
tags:
  - DCT
  - 餘弦轉換
  - 訊號處理
  - 影像壓縮
  - JPEG
  - CPP
  - Python
---

# DCT 離散餘弦轉換

> English: Discrete Cosine Transform ／ 日本語：離散コサイン変換（りさんコサインへんかん）
> 對照筆記：[[DFT]]、[[FFT]]

## 1. 原理

### 1.1 定義（最常用的 DCT-II，正交歸一化）

$$X[k]=\alpha(k)\sum_{n=0}^{N-1}x[n]\cos\!\left[\frac{\pi}{N}\left(n+\tfrac12\right)k\right]$$

$$\alpha(0)=\sqrt{\tfrac1N},\qquad \alpha(k>0)=\sqrt{\tfrac2N}$$

反轉換（DCT-III）：

$$x[n]=\sum_{k=0}^{N-1}\alpha(k)\,X[k]\cos\!\left[\frac{\pi}{N}\left(n+\tfrac12\right)k\right]$$

- 輸入、輸出都是實數，不需要處理相位。
- $k=0$ 是 DC 係數（平均值），$k$ 越大頻率越高。
- 加上 $\alpha(k)$ 後轉換矩陣為正交矩陣：$\mathbf{C}^{-1}=\mathbf{C}^{T}$，保能量（Parseval 成立）。

### 1.2 為什麼 DCT 比 DFT 適合壓縮

1. **偶對稱延拓**：DCT-II 等價於把訊號鏡像成 $2N$ 點（$x[0..N-1]$ 接上 $x[N-1..0]$）再做 DFT，並帶有半個取樣點的位移。鏡像後頭尾相接處連續，沒有 [[DFT]] 那種邊界跳變造成的頻譜洩漏。
2. **能量集中（energy compaction）**：自然影像相鄰像素高度相關，DCT 之後能量集中在少數低頻係數，高頻係數很小，量化後可以直接捨棄或粗略編碼。
3. **實數運算**：省掉複數乘法，硬體與記憶體成本較低。

> 統計上 DCT 很接近 KLT（Karhunen-Loève Transform，一階馬可夫過程的最佳轉換），這是它效果好的理論依據。

### 1.3 二維 DCT 與可分離性

二維 DCT 可以拆成「每列做 1D DCT，再每行做 1D DCT」：

$$\mathbf{X}=\mathbf{C}\,\mathbf{x}\,\mathbf{C}^{T}$$

複雜度由 $O(N^4)$ 降為 $O(N^3)$（再配合快速演算法更低）。

### 1.4 常見類型與應用

| 類型 | 用途 |
|---|---|
| DCT-II | JPEG、MPEG-1/2、H.263 的 8×8 區塊轉換 |
| DCT-III | DCT-II 的反轉換 |
| 整數近似 DCT | H.264/AVC（4×4、8×8）、HEVC（4×4 到 32×32），避免浮點誤差，詳見 [[Video_Compression_and_Streaming]] |
| MDCT（修正離散餘弦轉換） | MP3、AAC 音訊，區塊重疊以消除區塊邊界雜音 |

### 1.5 JPEG 流程中的位置

1. RGB 轉 YCbCr，色度通道降取樣。
2. 切成 8×8 區塊，像素值減 128（置中到 0 附近）。
3. 每個區塊做 2D DCT。
4. 除以量化表並四捨五入（**有損的唯一步驟**，高頻量化步階較大）。
5. Zigzag 掃描後做 RLE 與 Huffman 編碼。

## 2. 與 DFT 的差異（摘要）

| 項目 | [[DFT]] | DCT |
|---|---|---|
| 輸出 | 複數 | 實數 |
| 基底 | $e^{-j\theta}$ | $\cos\theta$ |
| 邊界假設 | 週期延拓（易洩漏） | 偶對稱延拓（較平滑） |
| 能量集中 | 較差 | 很好 |
| 典型用途 | 頻譜分析、濾波、通訊 | 影像／音訊壓縮 |
| 快速演算法 | FFT，$O(N\log N)$ | 快速 DCT，$O(N\log N)$ |

## 3. C++ 實作（不使用標準函式庫）

整份程式依功能分成三類：**數學工具**、**一維 DCT／IDCT**、**二維 8×8 DCT**。

```cpp
// ============================================================
// 第一類：數學工具（取代 <cmath>）
// ============================================================
const double PI = 3.14159265358979323846;

// 把角度縮到 [-PI, PI]
double wrap_angle(double x) {
    while (x >  PI) x -= 2.0 * PI;
    while (x < -PI) x += 2.0 * PI;
    return x;
}

// sin 泰勒展開，逐項遞推
double my_sin(double x) {
    x = wrap_angle(x);
    double term = x, sum = x;
    for (int i = 1; i < 12; ++i) {
        term *= -x * x / ((2.0 * i) * (2.0 * i + 1.0));
        sum += term;
    }
    return sum;
}

double my_cos(double x) { return my_sin(x + PI / 2.0); }

// 牛頓法開根號
double my_sqrt(double x) {
    if (x <= 0.0) return 0.0;
    double y = x > 1.0 ? x : 1.0;
    for (int i = 0; i < 30; ++i) y = 0.5 * (y + x / y);
    return y;
}

// DCT 的基底值 cos[π(2n+1)k / (2N)]
// 分子 (2n+1)*k 對 4N 取餘數：cos 週期為 2π，也就是分子週期 4N，
// 這樣角度永遠落在 [0, 2π)，誤差較小
double dct_basis(int n, int k, int N) {
    int m = ((2 * n + 1) * k) % (4 * N);
    return my_cos(PI * m / (2.0 * N));
}

// 歸一化係數 α(k)
double dct_alpha(int k, int N) {
    return (k == 0) ? my_sqrt(1.0 / N) : my_sqrt(2.0 / N);
}

// ============================================================
// 第二類：一維 DCT-II 與反轉換（與 scipy norm='ortho' 一致）
// ============================================================
void dct2(const double* x, double* X, int N) {
    for (int k = 0; k < N; ++k) {
        double sum = 0.0;
        for (int n = 0; n < N; ++n)
            sum += x[n] * dct_basis(n, k, N);
        X[k] = dct_alpha(k, N) * sum;
    }
}

// 反轉換（DCT-III）：x[n] = Σ α(k) X[k] cos(...)
void idct2(const double* X, double* x, int N) {
    for (int n = 0; n < N; ++n) {
        double sum = 0.0;
        for (int k = 0; k < N; ++k)
            sum += dct_alpha(k, N) * X[k] * dct_basis(n, k, N);
        x[n] = sum;
    }
}

// ============================================================
// 第三類：二維 8×8 DCT（可分離：先列後行，JPEG 的區塊大小）
// ============================================================
const int B = 8;

void dct2_2d(const double in[B][B], double out[B][B]) {
    double tmp[B][B];
    // 步驟 1：每一列做 1D DCT
    for (int r = 0; r < B; ++r)
        dct2(in[r], tmp[r], B);
    // 步驟 2：每一行做 1D DCT（先把行複製成連續陣列）
    for (int c = 0; c < B; ++c) {
        double col[B], res[B];
        for (int r = 0; r < B; ++r) col[r] = tmp[r][c];
        dct2(col, res, B);
        for (int r = 0; r < B; ++r) out[r][c] = res[r];
    }
}

void idct2_2d(const double in[B][B], double out[B][B]) {
    double tmp[B][B];
    // 反向順序：先每行、再每列
    for (int c = 0; c < B; ++c) {
        double col[B], res[B];
        for (int r = 0; r < B; ++r) col[r] = in[r][c];
        idct2(col, res, B);
        for (int r = 0; r < B; ++r) tmp[r][c] = res[r];
    }
    for (int r = 0; r < B; ++r)
        idct2(tmp[r], out[r], B);
}
```

**邏輯說明**

- `dct_basis` 把 $\cos[\pi(2n+1)k/(2N)]$ 的分子對 $4N$ 取餘數，因為 $\cos$ 週期是 $2\pi$，對應分子週期為 $4N$。
- `dct_alpha` 是歸一化係數，讓轉換矩陣正交，所以 `idct2` 不需要再除以 $N$。
- 二維版用兩次一維 DCT，利用可分離性，不必寫四層迴圈。
- 優化方向：預先建立 $N\times N$ 的基底表（8×8 只要 64 個值）、改用快速 DCT（AAN 演算法）、或用 [[SIMD_Intrinsic]] 平行化。

## 4. Python 驗證

```python
import numpy as np
from scipy.fft import dct, idct, dctn, idctn

x = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0])

# 1) 1D DCT-II，norm='ortho' 對應上面 C++ 的歸一化
X = dct(x, type=2, norm='ortho')
print("DCT:", X)
print("還原誤差:", np.max(np.abs(idct(X, type=2, norm='ortho') - x)))

# 2) 能量集中：只保留前 3 個係數
Xt = X.copy(); Xt[3:] = 0
print("保留前3係數還原:", idct(Xt, type=2, norm='ortho'))
print("能量保留比例:", np.sum(Xt**2) / np.sum(X**2))

# 3) 矩陣形式驗證 X = C x
N = len(x)
n = np.arange(N)
C = np.cos(np.pi / N * np.outer(n, n + 0.5))       # C[k, n]
C *= np.where(n == 0, np.sqrt(1/N), np.sqrt(2/N))[:, None]
print("矩陣法誤差:", np.max(np.abs(C @ x - X)))
print("正交性 C C^T = I:", np.allclose(C @ C.T, np.eye(N)))

# 4) 2D 8x8 區塊（JPEG 風格）
block = np.arange(64, dtype=float).reshape(8, 8) - 128
B = dctn(block, type=2, norm='ortho')
print("DC 係數:", B[0, 0])
print("2D 還原誤差:", np.max(np.abs(idctn(B, type=2, norm='ortho') - block)))
```

## 5. 重點整理

- DCT 只用餘弦基底，輸入輸出皆為實數，轉換矩陣正交。
- 偶對稱延拓避免邊界不連續，能量集中在低頻，適合壓縮。
- 2D DCT 可分離：先列後行。
- JPEG 的失真來自量化而不是 DCT 本身；DCT 本身可逆。
- 現代視訊編碼（H.264／HEVC）改用整數近似 DCT，避免浮點誤差與解碼端不一致。

## 6. 相關筆記

- [[DFT]]
- [[FFT]]
- [[Video_Compression_and_Streaming]]
- [[SIMD_Intrinsic]]
