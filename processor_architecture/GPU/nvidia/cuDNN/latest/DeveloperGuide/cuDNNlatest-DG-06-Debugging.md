---
title: cuDNN Latest Developer Guide 06 - Debugging
source: https://docs.nvidia.com/cudnn/developer/debugging
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Debugging」（Developer Guide）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/DeveloperGuide
tags:
  - cuDNN
  - nvidia
  - GPU
  - Developer
  - latest
---

# 6. Debugging

> 官方頁面：<https://docs.nvidia.com/cudnn/developer/debugging>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版：[[cuDNN940-DG-Ch02-CoreConcepts]]、[[cuDNN897-DG-Ch02-CoreConcepts]]。

For initial debugging, we recommend turning on the cuDNN frontend logging and checking for warnings and errors. The cuDNN frontend API logging records the execution flow through the cuDNN frontend API. This functionality is disabled by default, and can be enabled through methods described in this section.

## Debugging by Using Environment Variables

| Environment Variables                                 | `CUDNN_FRONTEND_LOG_INFO=0` | `CUDNN_FRONTEND_LOG_INFO=1` |
| ----------------------------------------------------- | --------------------------- | --------------------------- |
| `CUDNN_FRONTEND_LOG_FILE` not set                     | No Logging                  | No Logging                  |
| `CUDNN_FRONTEND_LOG_FILE` set to `stdout` or `stderr` | No Logging                  | Logging to `cout` or `cerr` |
| `CUDNN_FRONTEND_LOG_FILE` set to `filename.txt`       | No Logging                  | Logging to the filename     |

## Debugging by Using API Calls

Calling `cudnn_frontend::isLoggingEnabled() = true|false` has the same effect of setting the environment variable. Calling `cudnn_frontend::getStream() = stream_name` can be used to assign the output stream directly.

For further debugging, refer to the [Error Reporting and API Logging](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/troubleshooting.html#api-logging) to turn on the cuDNN backend logs.

---
上一篇：[[cuDNNlatest-DG-05-Misc]]｜索引：[[cuDNN/latest/DeveloperGuide/_index|索引]]｜下一篇：（最後一篇）
