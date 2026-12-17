---
title: CUDA NVCC Ch01 - Introduction
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html#introduction
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: nvcc 的角色：把 CUDA 原始碼拆成 device／host 兩路編譯，並把複雜流程隱藏在單一編譯器驅動程式之後
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvcc
  - compiler-driver
  - nvidia
  - toolchain
---

# 第 1 章 Introduction

> 官方章節：1. Introduction（1.1 Overview、1.2 Supported Host Compilers）
> 索引：[[NVCC/_index|NVCC 索引]]

## 1.1 Overview

### 1.1.1 CUDA Programming Model
- CUDA 假設「控制部分」跑在一般用途處理器（host）上，GPU 當作協同處理器，加速 **SPMD**（Single Program, Multiple Data）平行工作。
- 這類工作是自包含的：一批 GPU 執行緒可以不需 host 介入就跑完。
- GPU 程式碼本質上是 C++，加上標註來區分 device 函式與 GPU 上不同種類的資料記憶體；呼叫語法與一般 C 函式相似，但多了指定執行緒矩陣的 `<<<grid, block>>>`。
- 程式設計模型細節見 [[CUDA-Programming-Guide-02-ProgrammingModel]]。

### 1.1.2 CUDA Sources
CUDA 原始檔 = 一般 C++ host 程式碼 + GPU device 函式。編譯軌跡（trajectory）做的事：

1. 把 device 函式與 host 程式碼分離。
2. device 函式交給 NVIDIA 專有編譯器與組譯器編譯。
3. host 程式碼交給系統現有的 C++ host compiler 編譯。
4. 把編好的 GPU 函式以 **fatbinary** 影像形式嵌入 host 目的檔。
5. 連結階段加入 CUDA runtime 函式庫（遠端 SPMD 呼叫、GPU 記憶體配置、host↔GPU 資料傳輸）。

### 1.1.3 Purpose of NVCC
- 每個 CUDA 原始檔的編譯軌跡牽涉多個「分割、編譯、前處理、合併」步驟。
- **nvcc 的目的就是隱藏這些細節**：接受常見的編譯器選項（定義巨集、include／library 路徑、控制編譯流程）。
- 所有非 CUDA 的編譯步驟都轉交給 nvcc 支援的 C++ host compiler，nvcc 會把自己的選項翻譯成對應 host compiler 的命令列。

## 1.2 Supported Host Compilers

nvcc 需要 host compiler 的時機：

| 時機 | 原因 |
|------|------|
| 非 CUDA 階段（run 階段除外） | 這些階段由 nvcc 轉交給 host compiler |
| CUDA 階段 | 數個前處理階段與 host 程式碼編譯（見 [[CUDA-NVCC-Ch03-CompilationTrajectory]]）|

重點：
- nvcc 假設 host compiler 以供應商的標準方式安裝；非標準安裝需自行設定環境並搭配相關 nvcc 選項。
- 支援清單見官方 Installation Guide（Linux／Windows）。
- 預設使用搜尋路徑中的 `gcc`／`g++`（Linux）或 `cl.exe`（Windows），可用 `-ccbin` 覆寫（見 [[CUDA-NVCC-Ch04-CommandOptions]] §4.2.1）。
- nvcc **不支援**超過 host 系統最大路徑長度的檔案路徑。

## 相關筆記
- [[CUDA-BestPractices-14-UnderstandingProgrammingEnvironment]]：編譯環境與 Compute Capability
- [[CUDA-BestPractices-19-NvccCompilerSwitches]]：常用 nvcc 旗標速查

上一章：—｜索引：[[NVCC/_index|NVCC 索引]]｜下一章：[[CUDA-NVCC-Ch02-CompilationPhases]]
