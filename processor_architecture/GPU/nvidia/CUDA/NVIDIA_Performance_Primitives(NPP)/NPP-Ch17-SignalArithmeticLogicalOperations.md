---
title: NPP Ch17 - Signal Arithmetic And Logical Operations
source: https://docs.nvidia.com/cuda/archive/12.9.2/npp/signal_arithmetic_and_logical_operations.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPS訊號算術/邏輯運算函式族：AddC/MulC/DivC/AddProduct等算術運算、And/Or/Xor/位移等邏輯運算
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPS
  - signal-arithmetic
  - nvidia
---

# 第 17 章 Signal Arithmetic And Logical Operations

對應訊號處理函式庫 NPPS，命名與參數慣例沿用 [[NPP-Ch04-SignalProcessingConventions]]、[[NPP-Ch02-GeneralConventions]]（`Sfs` 縮放、`nLength`）。

## 1. 訊號算術函式(Signal Arithmetic Functions)
| 函式族 | 說明 |
|--------|------|
| `AddC` / `AddProductC` | 訊號+常數／訊號各元素乘上常數後累加到目的端 |
| `MulC` / `SubC` / `SubCRev` / `DivC` / `DivCRev` | 與常數的乘/減/除，`Rev` 版本為 `常數 - 訊號` 或 `常數 / 訊號`（運算元順序相反） |
| `Add` / `AddProduct` / `Mul` / `Sub` / `Div` / `DivRound` | 兩訊號逐元素運算，`DivRound` 可指定 `NppRoundMode` |
| `Sqr` / `Sqrt` / `Exp` / `Ln` / `ArcTan` | 平方、開根號、指數、對數、反正切 |

## 2. 邏輯與位移運算(Logical And Shift Operations)
`AndC` / `And` / `OrC` / `Or` / `XorC` / `Xor` / `Not` / `LShiftC` / `RShiftC`

與常數或兩訊號間的位元運算，以及向左/右位移常數位元數。

## 3. 典型應用
- 訊號正規化：`SubC`(去除直流偏移) + `DivC`(縮放到目標範圍)
- 數位濾波前處理：`Mul`(視窗函數) 搭配後續 FFT
- 定點訊號處理：`AddC`/`MulC` 系列的 `Sfs` 版本控制精度損失

---
上一章：[[NPP-Ch16-ImageMemoryManagementFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch18-SignalConversionFunctions]]
