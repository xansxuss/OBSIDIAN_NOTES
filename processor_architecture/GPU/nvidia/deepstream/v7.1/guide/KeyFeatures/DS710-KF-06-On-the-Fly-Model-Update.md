---
title: DeepStream 7.1 On the Fly Model Update
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_on_the_fly_model.html
author: NVIDIA
published:
created: 2026-11-23
description: 執行中不停機更換推論模型（Alpha，僅 deepstream-test5）的前提假設與使用方式。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - OTA
  - 模型更新
---

# DeepStream 7.1 On the Fly Model Update

## 一、概述

- 執行中**替換模型**，不需停止重啟應用或容器 → **零停機**部署更準確的新模型
- **Alpha**，**僅 deepstream-test5-app 支援**
- 測試步驟見 `deepstream-test5/README` 第 7 節

## 二、前提假設

| # | 假設 |
|---|------|
| 1 | 新模型的**網路參數設定必須與舊模型相同**（網路解析度、架構、類別數等） |
| 2 | 新模型的 engine 檔或 cache 檔須由開發者提供 |
| 3 | 其他 PGIE 參數（group-threshold、bbox 顏色、gpu-id、nvbuf-memory-type 等）即使寫在 override 檔，切換後也**不會生效** |

## 三、使用方式（依 test5 README 慣例）

```bash
deepstream-test5-app -c test5_config_file_src_infer.txt -o <override_config.txt>
```

- 執行中修改 override 設定檔中的 `model-engine-file` 指向新 engine → 應用偵測檔案變更後切換
- nvinfer 完成後發出 `model-updated` 訊號（Service Maker 範例插件 `sample_signal_handler` 即示範此訊號）

> `-o` 參數與觸發方式以 README 為準，官方頁面未詳述。

## 相關筆記

- [[DS710-SA-04-test5]]
- [[DS710-SM-09-Plugin]] — `sample_signal_handler`
- [[DS710-SM-07-Python-AdvancedFeatures]] — `EngineFileMonitor`
