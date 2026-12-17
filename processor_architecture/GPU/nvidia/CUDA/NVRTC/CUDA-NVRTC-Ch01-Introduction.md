---
title: CUDA NVRTC Ch01 - Introduction
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#introduction
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: NVRTC 是把 CUDA C++ 字串於執行期編成 PTX 的函式庫，取代「執行期 spawn nvcc」的做法
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - runtime-compilation
  - ptx
  - nvidia
---

# 第 1 章 Introduction

> 官方章節：1. Introduction
> 索引：[[NVRTC/_index|NVRTC 索引]]

## NVRTC 是什麼
- **NVRTC** 是 CUDA C++ 的**執行期編譯（runtime compilation）函式庫**：輸入是「字串形式的 CUDA C++ 原始碼」，輸出是可取得 **PTX** 的 handle。
- 產出的 PTX 字串可以：
  - 用 Driver API 的 `cuModuleLoadData`／`cuModuleLoadDataEx` 載入；
  - 用 **nvJitLink** 函式庫或 Driver API 的 `cuLinkAddData` 與其他模組連結。
- 好處：能做純離線靜態編譯做不到的最佳化（例如把執行期才知道的常數、型別、模板參數編進 kernel）。

## 為何不用「執行期呼叫 nvcc」
沒有 NVRTC 時，要做執行期編譯只能另開 process 執行 `nvcc`，缺點：

| 缺點 | 說明 |
|------|------|
| 編譯負擔偏高 | spawn process、磁碟 I/O 等額外成本 |
| 部署複雜 | 終端使用者必須安裝 nvcc 與相關工具 |

NVRTC 以函式庫介面消除 process 與磁碟 I/O 負擔，同時讓部署保持簡單。

## 相關筆記
- nvcc 的離線流程：[[CUDA-NVCC-Ch03-CompilationTrajectory]]
- 載入 PTX／連結：[[CUDA-DriverAPI-03-ModuleAndExecution]]
- PTX 與相容性：[[CUDA-BestPractices-15-CUDACompatibility]]

上一章：—｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch02-GettingStarted]]
