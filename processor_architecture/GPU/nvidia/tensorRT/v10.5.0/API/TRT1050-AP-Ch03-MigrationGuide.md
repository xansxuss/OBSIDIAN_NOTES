---
title: TensorRT 10.5.0 API - 從 TensorRT 8.x 遷移至 10.x 指南
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/migration-guide.html
author:
published:
created: 2026-11-20
description: TensorRT 8.x 升級至 10.x 的遷移指南總覽：依整合類型選擇對應的子指南（Python/C++/trtexec/Safety Runtime）。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/API
tags:
  - TensorRT
  - 遷移指南
  - API升級
  - TRT8to10
---

# 從 TensorRT 8.x 遷移至 10.x 指南

## 遷移路徑選擇

依照自身整合方式選擇對應的遷移子指南：

| 整合類型 | 對應筆記 | 主要內容 |
|---------|---------|---------|
| **Python 整合** | [[TRT1050-AP-Ch04-TRT8to10PythonAPI]] | Python 推論與 Engine Build 流程遷移；已移除的 Python API 清單與替代方案 |
| **C++ 整合** | [[TRT1050-AP-Ch05-TRT8to10CAPI]] | C++ 推論與 Engine Build 流程遷移；64-bit 維度更新；已移除的 C++ API 與 Plugin 替代方案 |
| **trtexec 命令列** | [[TRT1050-AP-Ch06-TRT8to10trtexec]] | 命令列旗標遷移；已移除或棄用旗標的替代方案 |
| **Safety Runtime** | [[TRT1050-AP-Ch07-TRT8to10SafetyRuntime]] | Safety Runtime 程式碼路徑遷移；已移除的 Safety C++ API 替代方案 |

## 建議閱讀順序

1. 先閱讀 **Python 整合** 或 **C++ 整合**（僅維護單一語言的話讀對應的一份即可）
2. 若工作流程依賴 CLI 旗標或腳本，加閱 **trtexec 命令列**
3. 目標為 Safety Runtime 時，閱讀 **Safety Runtime**

## 注意事項

> TensorRT 10.x Safety proxy runtime 對 QNX Standard（不含 QNX Safety）的支援在此版本為有限的 alpha 品質。完整功能性安全 runtime（含 QNX Safety）計畫在 NVIDIA DriveOS 7.2.5 未來的 sideband drop 中提供。

## 相關參考

- [[TRT1050-AP-Ch01-CAPI]] — C++ API 完整參考
- [[TRT1050-AP-Ch02-PythonAPI]] — Python API 完整參考
