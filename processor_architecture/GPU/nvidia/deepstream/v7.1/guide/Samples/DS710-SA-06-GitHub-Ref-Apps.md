---
title: DeepStream 7.1 Reference Application on GitHub
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_ref_app_github.html
author: NVIDIA
published:
created: 2026-11-23
description: NVIDIA-AI-IOT GitHub 上的 DeepStream 參考應用：用例應用、AI 模型部署與功能範例清單。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Samples
tags:
  - DeepStream
  - deepstream-7.1
  - GitHub
  - NVIDIA-AI-IOT
---

# DeepStream 7.1 Reference Application on GitHub

官方頁面分三類列出 `github.com/NVIDIA-AI-IOT` 下的專案。

## 一、用例應用

| 專案 | 內容 |
|------|------|
| deepstream_lpr_app | 車牌偵測 + 辨識（LPD + LPR） |
| deepstream_parallel_inference_app | 平行執行多模型 |
| deepstream_tao_apps（OCD/OCR） | 文字偵測與辨識 |
| 物件 embedding | 產生物件特徵向量 |
| 姿態分類 | BodyPose3DNet + PoseClassificationNet |
| 自訂前處理 | nvdspreprocess 自訂函式庫 |
| 超解析度 + IPC | 跨 process 傳遞 buffer 的超解析度管線 |

## 二、AI 模型部署

- TAO 模型部署：[[DS710-TAO-Integration]]
- YOLO 系列、Triton 部署 TF 模型等範例專案

## 三、DeepStream 功能範例

| 範例 | 語言 |
|------|------|
| 執行期新增 / 移除來源 | C |
| NV Optical Flow 異常偵測 | C |
| 單視角 3D 追蹤（Single View 3D Tracking） | C |
| SSD 模型自訂後處理 | Python |
| 存檔影像 metadata | Python |
| RTSP 來源推論後再以 RTSP 輸出 | Python |

> 7.1 頁面僅列標題與連結，未附說明；實際內容以各 repo README 為準。

## 相關筆記

- [[DS710-SA-02-Python-Sample-Apps]]
- [[DS710-TAO-Integration]]
