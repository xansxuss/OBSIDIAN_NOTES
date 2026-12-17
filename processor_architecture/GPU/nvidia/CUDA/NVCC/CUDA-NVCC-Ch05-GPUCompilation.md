---
title: CUDA NVCC Ch05 - GPU Compilation
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html#gpu-compilation
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: 虛擬架構 compute_XY 與真實架構 sm_XY 的兩階段編譯、PTX JIT、fatbinary，以及 -arch／-code／-gencode 寫法與 __CUDA_ARCH__ 巨集
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvcc
  - gpu-architecture
  - ptx
  - fatbinary
  - jit
  - nvidia
---

# 第 5 章 GPU Compilation

> 官方章節：5. GPU Compilation（5.1 GPU Generations、5.2 GPU Feature List、5.3 Application Compatibility、5.4 Virtual Architectures、5.5 Virtual Architecture Feature List、5.6 Further Mechanisms、5.7 NVCC Examples）
> 索引：[[NVCC/_index|NVCC 索引]]
> 相關：[[CUDA-NVCC-Ch04-CommandOptions]] §4.2.7、[[CUDA-Programming-Guide-16-ComputeCapabilities]]、[[CUDA-BestPractices-14-UnderstandingProgrammingEnvironment]]、[[CUDA-BestPractices-16-PreparingForDeployment]]

## 5.1 GPU Generations

- GPU 分「世代」，同世代內各型號只有小幅配置差異。
- **不同世代之間不保證二進位相容**（指令集與編碼不同）。例：為 Fermi 編譯的程式很可能無法在 Kepler 上跑。
- **同世代內**在特定條件下可相容：兩版本功能無差異，或其中一版功能是另一版的子集。例：`sm_50` 的功能是所有其他 Maxwell 版本的子集 → 為 `sm_50` 編的碼可在所有 Maxwell GPU 上跑。

## 5.2 GPU Feature List

命名規則 `sm_xy`：**x = 世代、y = 該世代中的版本**。命名刻意設計成：若 `x1y1 <= x2y2`，則 `sm_x1y1` 的所有「非 ISA」功能都包含於 `sm_x2y2`。

| 真實架構 | 世代 |
|----------|------|
| `sm_50`、`sm_52`、`sm_53` | Maxwell |
| `sm_60`、`sm_61`、`sm_62` | Pascal |
| `sm_70`、`sm_72` | Volta |
| `sm_75` | Turing |
| `sm_80`、`sm_86`、`sm_87` | NVIDIA Ampere |
| `sm_89` | Ada |
| `sm_90`、`sm_90a` | Hopper |

## 5.3 Application Compatibility

- CPU 靠「二進位相容 + 公開 ISA」確保舊程式能在新 CPU 跑。
- GPU 無法保證二進位相容（否則會犧牲改進空間），所以 nvcc 採 **兩階段編譯模型** 來確保對未來 GPU 的相容。

## 5.4 Virtual Architectures

- GPU 編譯經過中介表示 **PTX**——可視為「虛擬 GPU 架構的組合語言」。虛擬 GPU 完全由它提供給應用程式的**功能集**定義；PTX 是文字格式，不涉及二進位指令編碼。
- 因此每個 nvcc 編譯命令**永遠涉及兩個架構**：
  1. **虛擬中介架構**（`compute_XY`）：說明應用程式「需要」哪些 GPU 功能。
  2. **真實 GPU 架構**（`sm_XY`）：指定要在哪種處理器上執行。
- 合法條件：真實架構必須是該虛擬架構的一種實作。

選擇原則：

| 項目 | 原則 | 原因 |
|------|------|------|
| 虛擬架構 | 盡量選**低** | 較低的虛擬架構允許更多真實架構；選了用不到的高功能反而不必要地縮小可用 GPU 範圍 |
| 真實架構 | 盡量選**高** | 通常產生更好的碼，但需知道實際目標 GPU；在 JIT 情況下由 driver 以實際 GPU 決定 |

```
      階段 1                       階段 2
 x.cu ───────► PTX (compute_XY) ───────► SASS/cubin (sm_XY)
 （前處理、編譯成 PTX）          （組譯＋最佳化成真實 GPU 碼）
```

## 5.5 Virtual Architecture Feature List

| 虛擬架構 | 世代 |
|----------|------|
| `compute_50`、`_52`、`_53` | Maxwell |
| `compute_60`、`_61`、`_62` | Pascal |
| `compute_70`、`_72` | Volta |
| `compute_75` | Turing |
| `compute_80`、`_86`、`_87` | NVIDIA Ampere |
| `compute_89` | Ada |
| `compute_90`、`compute_90a` | Hopper |

命名規則與真實架構相同。

## 5.6 Further Mechanisms

僅有分階段編譯無法達成對未來 GPU 的相容，還需 **JIT** 與 **fatbinary**。

### 5.6.1 Just-in-Time Compilation

- 編到真實 GPU 會把碼綁在一個世代上；世代內需在「GPU 涵蓋範圍」與「效能」間取捨（例：編 `sm_50` 可跑所有 Maxwell，但若目標只有 GM206 以後，編 `sm_53` 可能更好）。
- 若**指定虛擬架構而非真實 GPU**，nvcc 會把 PTX 組譯延後到**執行期**，此時目標 GPU 完全已知。

```bash
nvcc x.cu --gpu-architecture=compute_50 --gpu-code=compute_50
# 在 sm_50 或更新的 GPU 上啟動時，由 driver 即時產生對應 GPU 的二進位
```

- 缺點：**程式啟動延遲增加**；可用 driver 的編譯快取（跨多次執行持久化）緩解，見 [[CUDA-Programming-Guide-03-ProgrammingInterface]] 的 Just-in-Time Compilation 與 [[CUDA-BestPractices-17-DeploymentInfrastructureTools]]。

### 5.6.2 Fatbinaries

同時嵌入多份程式碼以避開 JIT 延遲，又能在新 GPU 上執行：

```bash
nvcc x.cu --gpu-architecture=compute_50 --gpu-code=compute_50,sm_50,sm_52
```

- 產生兩個 Maxwell 版本的精確碼，外加 PTX 供未來 GPU 的 JIT 使用。
- nvcc 以 **fatbinary** 組織 device 碼（可容納同一份 GPU 原始碼的多種翻譯）；執行期 driver 在啟動時選最合適的版本。

## 5.7 NVCC Examples

### 5.7.1 Base Notation

- `--gpu-architecture` 通常只接受**一個虛擬架構**；`--gpu-code` 接受**一串真實 GPU**；nvcc 為每個 GPU 做階段 2 翻譯並嵌入結果。

```bash
nvcc x.cu --gpu-architecture=compute_50 --gpu-code=sm_50,sm_52
```

### 5.7.2 Shorthand

| 簡寫 | 規則 | 範例 |
|------|------|------|
| Shorthand 1 | `--gpu-code` 的值可以是虛擬架構：該項省略階段 2，直接嵌入階段 1 的 PTX；driver 在找不到更好替代時才對 PTX 做階段 2 | `-arch=compute_50 -code=compute_50,sm_50,sm_52` |
| Shorthand 2 | 省略 `--gpu-code`（**只有此時** `--gpu-architecture` 才可寫成非虛擬架構）。`-code` 預設為「該 GPU 所實作的最近虛擬架構」加上 `-arch` 值本身；最近虛擬架構成為有效的 `-arch`。若 `-arch` 本身是虛擬架構，它也當作有效的 `-code` | `-arch=sm_52` ≡ `-arch=compute_52 -code=sm_52,compute_52`；`-arch=compute_50` ≡ `-arch=compute_50 -code=compute_50` |
| Shorthand 3 | 兩者都省略 | `nvcc x.cu` ≡ `-arch=compute_52 -code=sm_52,compute_52` |

### 5.7.3 Extended Notation

- `-arch` + `-code`：用在「**共同虛擬架構**」下產生多個 GPU 的碼。階段 1（前處理與產生 PTX）只執行**一次**，階段 2 對每個指定 GPU 各做一次。
- 共同虛擬架構表示所有假設的 GPU 功能對整個編譯固定。例：下列命令對 `sm_50` 與 `sm_53` 都**假設沒有半精度浮點支援**。

```bash
nvcc x.cu --gpu-architecture=compute_50 --gpu-code=compute_50,sm_50,sm_53
```

- 需要「不同虛擬架構分別走不同產碼」時改用 `--generate-code`（**取代** `-arch`/`-code` 組合）。它可重複，子選項 `arch`、`code` 行為類似主選項。重複編譯時，device 碼**必須**以 `__CUDA_ARCH__` 做條件編譯。

```bash
# sm_50、sm_52 假設無半精度；sm_53 完整支援
nvcc x.cu \
 --generate-code arch=compute_50,code=sm_50 \
 --generate-code arch=compute_50,code=sm_52 \
 --generate-code arch=compute_53,code=sm_53

# 把真實 GPU 碼產生交給 driver 的 JIT
nvcc x.cu \
 --generate-code arch=compute_50,code=compute_50 \
 --generate-code arch=compute_53,code=compute_53

# code 子選項可用中括號合併
nvcc x.cu \
 --generate-code arch=compute_50,code=[sm_50,sm_52] \
 --generate-code arch=compute_53,code=sm_53
```

### 5.7.4 Virtual Architecture Macros

| 巨集 | 說明 |
|------|------|
| `__CUDA_ARCH__` | 每個為 `compute_xy` 編譯的階段 1 會被設為三位數字 `xy0`（結尾為字面 0，如 `compute_50` → `500`）。**只能用在 GPU 函式內判斷當前編譯的虛擬架構；host 碼不可依賴它** |
| `__CUDA_ARCH_LIST__` | 編譯命令中所有虛擬架構的 `__CUDA_ARCH__` 值以逗號分隔、**數值遞增**排序；C、C++、CUDA 原始檔都有定義 |

```bash
nvcc x.cu \
--generate-code arch=compute_80,code=sm_80 \
--generate-code arch=compute_50,code=sm_52 \
--generate-code arch=compute_50,code=sm_50 \
--generate-code arch=compute_53,code=sm_53
# __CUDA_ARCH_LIST__ = 500,530,800
```

用法範例（device 端依架構切換實作）：

```cpp
__device__ float fast_op(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 只在針對 compute_80 以上編譯的那一份 PTX 中出現（例如用 Ampere 專屬指令）
    return __fmaf_rn(x, x, x);
#else
    // 其他架構的後備實作
    return x * x + x;
#endif
}
```

> 在 separate compilation 中使用 `__CUDA_ARCH__` 的陷阱見 [[CUDA-NVCC-Ch06-SeparateCompilation]] §6.6.4。

上一章：[[CUDA-NVCC-Ch04-CommandOptions]]｜索引：[[NVCC/_index|NVCC 索引]]｜下一章：[[CUDA-NVCC-Ch06-SeparateCompilation]]
