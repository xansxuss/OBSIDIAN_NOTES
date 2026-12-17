---
title: DFT 離散傅立葉轉換
source: 
author: 
published: 
created: 2026-10-15
description: 將長度 N 的離散訊號分解為 N 個複數頻率成分的轉換，是頻譜分析、濾波與 FFT 的基礎。
categorization: math/signal_processing
tags:
  - DFT
  - 傅立葉轉換
  - 訊號處理
  - 頻譜分析
  - FFT
  - CPP
  - Python
---

# DFT 離散傅立葉轉換

> English: Discrete Fourier Transform ／ 日本語：離散フーリエ変換（りさんフーリエへんかん）
> 對照筆記：[[DCT]]、[[FFT]]

## 1. 原理

### 1.1 定義

長度 $N$ 的訊號 $x[n]$，其 DFT 為：

$$X[k]=\sum_{n=0}^{N-1}x[n]\,e^{-j2\pi kn/N},\quad k=0,1,\dots,N-1$$

反轉換（IDFT）：

$$x[n]=\frac{1}{N}\sum_{k=0}^{N-1}X[k]\,e^{+j2\pi kn/N}$$

- 輸入可為實數或複數，輸出為複數：$|X[k]|$ 是振幅，$\arg X[k]$ 是相位。
- 歐拉公式展開：$e^{-j\theta}=\cos\theta-j\sin\theta$，程式實作時分成實部與虛部。

### 1.2 直覺

- 把訊號投影到 $N$ 個「複數弦波」基底上，每個基底對應一個頻率格（frequency bin）。
- 第 $k$ 格的實際頻率：$f_k = k\cdot f_s/N$（$f_s$ 為取樣率），頻率解析度 $\Delta f=f_s/N$。
- 實數輸入時頻譜共軛對稱：$X[N-k]=X[k]^*$，所以只有前 $N/2+1$ 格有獨立資訊（奈奎斯特頻率 $f_s/2$ 以內）。

### 1.3 矩陣形式

令 $W_N=e^{-j2\pi/N}$，則 $\mathbf{X}=\mathbf{F}\mathbf{x}$，其中 $F_{kn}=W_N^{kn}$。$\mathbf{F}/\sqrt{N}$ 是酉矩陣（unitary），所以轉換可逆且保能量。

### 1.4 重要性質

| 性質 | 內容 |
|---|---|
| 線性 | $ax_1+bx_2 \leftrightarrow aX_1+bX_2$ |
| 週期性 | $X[k+N]=X[k]$，隱含訊號為週期延拓 |
| 共軛對稱 | 實數輸入 → $X[N-k]=X[k]^*$ |
| Parseval | $\sum\lvert x[n]\rvert^2=\frac1N\sum\lvert X[k]\rvert^2$ |
| 循環卷積 | 時域循環卷積 ↔ 頻域逐點相乘 |

### 1.5 頻譜洩漏（Spectral Leakage）

- DFT 假設訊號以 $N$ 點為週期重複。若擷取區間不是訊號週期的整數倍，頭尾會不連續，能量擴散到鄰近頻率格。
- 對策：加窗（Hann、Hamming 等）、補零（只提高顯示密度，不增加真實解析度）。
- 這個「邊界不連續」問題正是 [[DCT]] 改用偶對稱延拓的動機。

### 1.6 與 FFT 的關係

- 直接用定義算是 $O(N^2)$。
- FFT（Cooley-Tukey）利用 $W_N$ 的對稱與週期性，把 $N$ 點 DFT 拆成兩個 $N/2$ 點 DFT，複雜度降為 $O(N\log N)$。
- FFT 不是另一種轉換，只是 DFT 的快速演算法。

## 2. 與 DCT 的差異（摘要）

| 項目 | DFT | [[DCT]] |
|---|---|---|
| 輸出 | 複數 | 實數 |
| 基底 | $e^{-j\theta}$ | $\cos\theta$ |
| 邊界假設 | 週期延拓（易洩漏） | 偶對稱延拓（較平滑） |
| 能量集中 | 較差 | 很好 |
| 典型用途 | 頻譜分析、濾波、通訊 | 影像／音訊壓縮 |

## 3. C++ 實作（不使用標準函式庫）

整份程式依功能分成三類：**數學工具**、**DFT 正轉換**、**IDFT 與振幅**。
這裡的 `sin`、`cos`、`sqrt` 都是自己寫的，所以不需要任何 `#include`。

```cpp
// ============================================================
// 第一類：數學工具（取代 <cmath>）
// ============================================================
const double PI = 3.14159265358979323846;

// 把角度縮到 [-PI, PI]，避免泰勒展開在大角度時誤差變大
double wrap_angle(double x) {
    while (x >  PI) x -= 2.0 * PI;
    while (x < -PI) x += 2.0 * PI;
    return x;
}

// sin(x) 泰勒展開：x - x^3/3! + x^5/5! - ...
// 每一項由前一項遞推：term_{i+1} = -term_i * x^2 / ((2i)(2i+1))
double my_sin(double x) {
    x = wrap_angle(x);
    double term = x, sum = x;
    for (int i = 1; i < 12; ++i) {
        term *= -x * x / ((2.0 * i) * (2.0 * i + 1.0));
        sum += term;
    }
    return sum;
}

// cos(x) = sin(x + PI/2)
double my_cos(double x) { return my_sin(x + PI / 2.0); }

// 牛頓法開根號：y_{n+1} = (y_n + x / y_n) / 2
double my_sqrt(double x) {
    if (x <= 0.0) return 0.0;
    double y = x > 1.0 ? x : 1.0;
    for (int i = 0; i < 30; ++i) y = 0.5 * (y + x / y);
    return y;
}

// ============================================================
// 第二類：DFT 正轉換（O(N^2) 直接定義版）
// 輸入實數訊號 x[N]，輸出實部 re[N]、虛部 im[N]
// e^{-jθ} = cosθ - j·sinθ
// ============================================================
void dft(const double* x, double* re, double* im, int N) {
    for (int k = 0; k < N; ++k) {
        double sum_re = 0.0, sum_im = 0.0;
        for (int n = 0; n < N; ++n) {
            // 利用週期性：(k*n) mod N，角度永遠落在 [0, 2π)，減少誤差
            double theta = 2.0 * PI * ((k * n) % N) / N;
            sum_re += x[n] * my_cos(theta);
            sum_im -= x[n] * my_sin(theta);   // 負號來自 e^{-jθ}
        }
        re[k] = sum_re;
        im[k] = sum_im;
    }
}

// ============================================================
// 第三類：IDFT 與振幅
// ============================================================
// 反轉換：x[n] = (1/N) Σ (re·cosθ - im·sinθ)，取實部
void idft(const double* re, const double* im, double* x, int N) {
    for (int n = 0; n < N; ++n) {
        double sum = 0.0;
        for (int k = 0; k < N; ++k) {
            double theta = 2.0 * PI * ((k * n) % N) / N;
            sum += re[k] * my_cos(theta) - im[k] * my_sin(theta);
        }
        x[n] = sum / N;
    }
}

// 振幅 |X[k]| = sqrt(re^2 + im^2)
void dft_magnitude(const double* re, const double* im, double* mag, int N) {
    for (int k = 0; k < N; ++k)
        mag[k] = my_sqrt(re[k] * re[k] + im[k] * im[k]);
}
```

**邏輯說明**

- 雙層迴圈直接對應定義式，外層走頻率 $k$，內層走時間 $n$。
- `(k * n) % N` 利用 $e^{-j2\pi kn/N}$ 以 $N$ 為週期，避免角度過大造成 `wrap_angle` 迴圈次數多、誤差累積。
- 速度優化方向：預先建立 cos／sin 查表（只需 $N$ 個值），或改寫成 FFT。可參考 [[SIMD_Intrinsic]] 做向量化。

## 4. Python 驗證

```python
import numpy as np

N = 8
x = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0])

# 1) 快速版 FFT
X = np.fft.fft(x)
print("振幅:", np.abs(X))

# 2) 矩陣形式驗證：X = F x
n = np.arange(N)
F = np.exp(-2j * np.pi * np.outer(n, n) / N)
print("與矩陣法誤差:", np.max(np.abs(F @ x - X)))

# 3) 還原檢查
print("還原誤差:", np.max(np.abs(np.fft.ifft(X).real - x)))

# 4) 頻譜洩漏示範：頻率不是整數格 → 能量擴散
fs, N2 = 64, 64
t = np.arange(N2) / fs
on_bin  = np.abs(np.fft.fft(np.sin(2*np.pi*8.0*t)))   # 恰好落在格上
off_bin = np.abs(np.fft.fft(np.sin(2*np.pi*8.5*t)))   # 落在兩格之間
print("整數格非零格數:", np.sum(on_bin  > 1e-6))
print("非整數格非零格數:", np.sum(off_bin > 1e-6))
```

## 5. 重點整理

- DFT 是把時域訊號轉成頻域的離散版本，輸出複數。
- 頻率解析度由取樣長度決定：$\Delta f=f_s/N$。
- 隱含週期延拓 → 頻譜洩漏 → 需要加窗。
- 實務上都用 FFT，直接定義版只拿來學習與驗證。

## 6. 相關筆記

- [[DCT]]
- [[FFT]]
- [[Video_Compression_and_Streaming]]
