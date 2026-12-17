---
title: DeepStream 7.1 Service Maker for Python Developers（Alpha）
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_service_maker_python.html
author: NVIDIA
published:
created: 2026-11-23
description: Service Maker Python 套件（Alpha）概覽：Flow API 與 Pipeline API 定位、pyservicemaker 預裝路徑（Python 3.10）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ServiceMaker
tags:
  - DeepStream
  - deepstream-7.1
  - ServiceMaker
  - pyservicemaker
  - Python
---

# DeepStream 7.1 Service Maker for Python Developers（Alpha）

## 一、概述

pyservicemaker 套件提供兩組 API：

| API | 對象 |
|-----|------|
| **Flow API** | 初學者：不需 DeepStream 知識即可快速建立常見媒體處理 / AI 推論應用 |
| **Pipeline API** | 進階開發者：進一步客製化應用（C++ API 直接綁定） |

## 二、安裝

- 只要主機已安裝 DeepStream SDK（[[DS710-GS-Ch3-Installation]]），或在 DeepStream Docker 容器內（[[DS710-GS-Ch5-Docker-Containers]]）即可使用
- 套件**預裝於全域**：

```
/usr/local/lib/python3.10/dist-packages/pyservicemaker
```

> ⚠️ 版本差異：DS 7.1（Ubuntu 22.04）為 **python3.10**；DS 8.0（Ubuntu 24.04）改為 python3.12。

```bash
python3 -c "import pyservicemaker; print(pyservicemaker.__file__)"
```

## 三、子章節

| 章節 | 筆記 |
|------|------|
| Quick Start Guide | [[DS710-SM-04-Python-QuickStart]] |
| Introduction to Flow APIs | [[DS710-SM-05-Python-FlowAPI]] |
| Introduction to Pipeline APIs | [[DS710-SM-06-Python-PipelineAPI]] |
| Advanced Features | [[DS710-SM-07-Python-AdvancedFeatures]] |
| Migrating Traditional Apps | [[DS710-SM-08-Python-Migration]] |

## 相關筆記

- [[DS710-SM-01-Intro]]
