---
title: GDS 1.20 Getting Started with GPUDirect Storage Ch1 - GDS Installation
source: https://docs.nvidia.com/gpudirect-storage/getting-started/gds-installation.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Getting Started with GPUDirect Storage」Ch1：GDS Installation。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/GettingStarted
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 1. GDS Installation

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/getting-started/gds-installation.html>（GDS v1.20）；章號與官方 PDF `getting-started.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

GDS can be enabled in two ways: using the GDS NVIDIA kernel driver (nvidia-fs.ko) and updating the NVMe driver patches, or optionally as of 12.8 (when Linux Kernel and GPU version/driver requirements are met) with P2PDMA mode that does not require patching the NVMe driver nor installing the nvidia-fs driver. Please refer to the GPUDirect Storage Installation and Troubleshooting Guide for mroe information.

---
上一篇：[[GDS120-GS-Intro]]｜索引：[[GPUDirect_Storage/v1.20/GettingStarted/_index|索引]]｜下一篇：[[GDS120-GS-Ch02-DemonstratingGDSWithGDSIO]]
