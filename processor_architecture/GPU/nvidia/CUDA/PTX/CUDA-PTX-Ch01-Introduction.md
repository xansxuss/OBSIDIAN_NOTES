---
title: PTX ISA Ch01 - Introduction
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#introduction
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 是什麼：低階平行執行虛擬機與指令集，設計目標、PTX ISA 8.5 新增功能與文件結構。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - introduction
---

# 第 1 章 Introduction

> 官方章節：1. Introduction（1.1 Scalable Data-Parallel Computing using GPUs、1.2 Goals of PTX、1.3 PTX ISA Version 8.5、1.4 Document Structure）
> 相關：[[CUDA-NVCC-Ch05-GPUCompilation]]、[[CUDA-BinUtils-Ch04-InstructionSetReference]]（SASS 原生指令）

## 1.1 可擴充的資料平行運算
- **PTX（Parallel Thread Execution）** 是一個低階的「平行執行虛擬機」與指令集架構（ISA），把 GPU 視為**資料平行運算裝置**。
- GPU 擅長「同一支程式處理大量資料元素」且「算術密度高（運算量／記憶體存取量）」的問題：流程控制需求低、記憶體延遲可由運算遮蔽，不必靠大型快取。
- PTX 程式在**安裝（載入）時**由 PTX-to-GPU 轉譯器與 driver 轉成目標硬體的原生指令。

## 1.2 PTX 的目標
- 提供**跨多代 GPU 的穩定 ISA**與程式模型。
- 編譯後效能接近原生 GPU 效能。
- 作為 C/C++ 等編譯器的**機器無關目標 ISA**，也是應用／中介軟體的**程式碼發佈 ISA**。
- 提供最佳化程式碼產生器與轉譯器共用的來源層 ISA，並方便手寫函式庫、效能 kernel 與架構測試。
- 可擴充的程式模型，涵蓋單一單元到大量平行單元的 GPU。

## 1.3 PTX ISA 8.5（本文件版本，對應 CUDA 12.6）
- 8.5 新增：支援 `mma.sp::ordered_metadata` 指令。

## 1.4 文件結構
| 章 | 內容 | 筆記 |
|----|------|------|
| 2 | 程式模型 | [[CUDA-PTX-Ch02-ProgrammingModel]] |
| 3 | 機器模型 | [[CUDA-PTX-Ch03-PTXMachineModel]] |
| 4 | 語法 | [[CUDA-PTX-Ch04-Syntax]] |
| 5 | 狀態空間、型別、變數 | [[CUDA-PTX-Ch05-StateSpacesTypesVariables]] |
| 6 | 指令運算元 | [[CUDA-PTX-Ch06-InstructionOperands]] |
| 7 | 抽象 ABI | [[CUDA-PTX-Ch07-AbstractingTheABI]] |
| 8 | 記憶體一致性模型 | [[CUDA-PTX-Ch08-MemoryConsistencyModel]] |
| 9 | 指令集 | [[CUDA-PTX-Ch09-InstructionSet]] |
| 10 | 特殊暫存器 | [[CUDA-PTX-Ch10-SpecialRegisters]] |
| 11 | 指示詞（Directives） | [[CUDA-PTX-Ch11-Directives]] |
| 12 | 發行說明 | [[CUDA-PTX-Ch12-ReleaseNotes]] |


## 參考資料（官方列出）
IEEE 754-2008 浮點標準；OpenCL 1.1 規格；CUDA Programming Guide；CUDA Dynamic Parallelism Programming Guide；CUDA Atomicity Requirements（libcudacxx memory model）；PTX Writers Guide to Interoperability。

---
上一章：—｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch02-ProgrammingModel]]
