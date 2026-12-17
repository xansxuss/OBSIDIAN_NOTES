---
title: CUDA NVCC Ch07 - Miscellaneous NVCC Usage
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html#miscellaneous-nvcc-usage
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: 交叉編譯、保留與清理中間檔、以 --resource-usage 印出暫存器與記憶體用量
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvcc
  - cross-compilation
  - resource-usage
  - nvidia
---

# 第 7 章 Miscellaneous NVCC Usage

> 官方章節：7. Miscellaneous NVCC Usage（7.1 Cross Compilation … 7.4 Printing Code Generation Statistics）
> 索引：[[NVCC/_index|NVCC 索引]]

## 7.1 Cross Compilation
- 以 `--compiler-bindir`（`-ccbin`）指定**能為目標平台產生目的檔**的 host compiler。
- 在 x86 系統上，若 Toolkit 同時設定支援 **Tegra** 與 **非 Tegra** ARM 目標：指定 ARM host 交叉編譯器時，nvcc **預設使用非 Tegra 設定**；要用 Tegra 設定，加 `-target-dir aarch64-linux`。

```bash
# 交叉編譯到 Jetson（Tegra）示意：ccbin 換成 aarch64 交叉編譯器
nvcc x.cu -ccbin aarch64-linux-gnu-g++ -target-dir aarch64-linux -arch=sm_87 -o x_jetson
```

> 上例的編譯器名稱與 `sm_87`（Orin）為示意；`-ccbin`、`-target-dir` 用法依官方說明。

## 7.2 Keeping Intermediate Phase Files
- nvcc 預設把中間結果放暫存檔，結束前刪除。暫存目錄：

| 平台 | 位置 |
|------|------|
| Windows | 環境變數 `TEMP`，未設定則 `C:\Windows\temp` |
| 其他 | 環境變數 `TMPDIR`，未設定則 `/tmp` |

- `--keep` 讓 nvcc 把中間檔存到**目前目錄**，或 `--keep-dir` 指定的目錄；檔名規則見 [[CUDA-NVCC-Ch02-CompilationPhases]] §2.4。

```bash
mkdir -p tmp && nvcc x.cu --keep --keep-dir tmp   # 觀察 .ptx/.cubin/.ii 等中間檔
```

## 7.3 Cleaning Up Generated Files
- 重複同一條 nvcc 命令並加 `--clean-targets`，就會刪掉該命令產生的檔案；特別適合 `--keep` 之後清理。
- 因為它「精確刪除原命令會產生的東西」，**必須完整重複原命令的所有選項**；例如少了 `--keep` 或多了 `--compile` 清理結果就不同。

```bash
nvcc acos.cu --keep
nvcc acos.cu --keep --clean-targets
```

## 7.4 Printing Code Generation Statistics
`--resource-usage` 印出每個 device 函式使用的暫存器與記憶體量：

```
$ nvcc --resource-usage acos.cu -arch sm_80
ptxas info : 1536 bytes gmem
ptxas info : Compiling entry function 'acos_main' for 'sm_80'
ptxas info : Function properties for acos_main
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info : Used 6 registers, 1536 bytes smem, 32 bytes cmem[0]
```

欄位解讀：

| 欄位 | 意義 |
|------|------|
| `gmem` | 靜態配置的 global memory；global 與部分 constant bank 是**模組層級**資源，不是每個 kernel 的 |
| `stack frame` | 該函式**每個執行緒**的 stack 用量 |
| `spill stores / loads` | 因變數放不進實體暫存器而溢出到 stack 的存取量 |
| `registers` | 每個執行緒暫存器數 |
| `smem` | Shared Memory 用量 |
| `cmem[0]` | constant bank 用量；constant 變數配置到哪個 bank 依 profile 而異 |

- 暫存器與 spill 的調校見 [[CUDA-BestPractices-19-NvccCompilerSwitches]]；同樣效果亦可用 `-Xptxas -v`（[[CUDA-NVCC-Ch04-CommandOptions]] §4.2.9.1）。

上一章：[[CUDA-NVCC-Ch06-SeparateCompilation]]｜索引：[[NVCC/_index|NVCC 索引]]｜下一章：[[CUDA-NVCC-Ch08-Notices]]
