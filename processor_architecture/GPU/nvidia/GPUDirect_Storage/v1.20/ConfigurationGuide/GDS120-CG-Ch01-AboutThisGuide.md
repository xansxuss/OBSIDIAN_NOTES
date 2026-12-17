---
title: GDS 1.20 Benchmarking and Configuration Guide Ch1 - About this Guide
source: https://docs.nvidia.com/gpudirect-storage/configuration-guide/about-this-guide.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Benchmarking and Configuration Guide」Ch1：About this Guide。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/ConfigurationGuide
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 1. About this Guide

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/configuration-guide/about-this-guide.html>（GDS v1.20）；章號與官方 PDF `configuration-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile_GDS環境驗證與compat_mode]]

Configuration and benchmarking are very tightly coupled activities. Benchmarking provides the ability to determine the potential performance based on the current system configuration, and the impact of configuration changes. Configuration changes are sometimes required to achieve optimal benchmark results, which will potentially translate into increased performance of production workloads.

This guide provides information and examples of the various system configuration attributes, both hardware and software, and how they factor into the delivered performance of GPUDirect Storage. Local drive configurations (Direct Attached Storage - DAS) and Network storage (Network Attached Storage - NAS) are covered. The benchmarking tool included when GDS is installed, gdsio, is covered and its use demonstrated.

Appendix A covers benchmarking and performance in general, along with considerations when benchmarking storage systems.

---
上一篇：[[GDS120-CG-Intro]]｜索引：[[GPUDirect_Storage/v1.20/ConfigurationGuide/_index|索引]]｜下一篇：[[GDS120-CG-Ch02-BenchmarkingGPUDirectStorage]]
