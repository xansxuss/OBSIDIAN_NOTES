---
title: DeepStream 6.4 插件指南 - Gst-nvdewarper
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdewarper.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdewarper魚眼/360度相機去畸變插件，支援多種投影類型轉換，最多輸出4個去畸變surface。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdewarper
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdewarper

## 功能概述

`Gst-nvdewarper` 用於**校正魚眼鏡頭或 360° 相機的畫面畸變**，將輸入的畸變畫面轉換成指定的投影類型（projection type）輸出。依設定檔的 surface 配置，**最多可產生 4 個去畸變後的輸出 surface**（例如從一張 360° 畫面同時切出前後左右四個視角）。

## 支援的投影類型（部分節錄）

常見的投影類型轉換包含：

| 類型 | 說明 |
|---|---|
| Fisheye to Perspective | 魚眼轉透視投影，最常見的「拉直」效果 |
| Fisheye to Panini / Cylindrical / Equirectangular | 魚眼轉其他全景/柱面投影 |
| Perspective to Perspective | 透視投影之間的重新映射（如視角裁切） |
| Fisheye to VertRadCyl（Vertical Radial Cylindrical）/ PushBroom | 360° 應用中用於展開全景影像的兩種特殊投影，專供 **360-D 應用**使用 |
| Equirectangular ↔ Perspective/Fisheye/Cylindrical/Panini/PushBroom/Stereographic | 等矩形投影（全景圖常見格式）與其他投影之間的互轉 |

6.4 版本支援的投影類型數量與後續版本（7.1/8.0/9.x 持續擴充到 18 種）相比，當時實際支援種類視該版文件而定，但核心三種（PushBroom、VertRadCyl、Perspective to Perspective）自早期版本即已支援。

## 設定檔與 Gst 屬性

- **`config-file`**：插件主要控制參數，採 `[surface<n>]` 群組格式定義各 surface 的投影類型、視角範圍、畸變係數等（`n` 為 0~3）
- **`gpu-id`**：運算所用 GPU
- **`source-id`**：標示此 dewarper 實例對應的來源 ID（多相機場景區分用）
- **`num-batch-buffers`**：影響每個輸出 buffer 包含的 surface 數（例如設 `1` 配合設定檔 `num-batch-buffers=2` 會得到每 buffer 2 個 surface，實際行為由設定檔與屬性兩者共同決定，命令列屬性優先）
- **`nvbuf-memory-type`**：輸出記憶體類型

## 畸變係數（distortion，用於透視/魚眼來源）

- **透視來源**：三個徑向係數 `(k₀, k₁, k₂)`，公式 `r' = r(1 + k₀r² + k₁r⁴ + k₂r⁶)`，另有兩個切向係數
- 搭配 `[surface<n>]` 群組中的視角參數（top/bottom viewing angle）等共同定義去畸變映射

## 典型管線片段

```
filesrc ! qtdemux ! h264parse ! nvv4l2decoder ! nvvideoconvert ! \
nvdewarper config-file=config_dewarper.txt source-id=6 ! \
m.sink_0 nvstreammux name=m width=960 height=752 batch-size=4 num-surfaces-per-frame=4 ! \
nvmultistreamtiler ! ...
```

> 註：搭配 dewarper 的多 surface 輸出時，下游 `Gst-nvstreammux` 的 `num-surfaces-per-frame` 屬性需設為對應的 surface 數量。

## 相關筆記

- [[DS640-PG-Gst-nvvideoconvert]] — dewarper 前後常搭配的格式轉換插件
- [[DS640-PG-Gst-nvstreammux]] — `num-surfaces-per-frame` 需配合 dewarper 輸出的 surface 數設定
