---
title: DeepStream 7.1 Gst-nvdsosd 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdsosd.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdsosd 畫面疊加插件：繪製 BBox、文字、ROI 多邊形、箭頭、圓形、遮罩，CPU/GPU 模式差異與時鐘顯示設定。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdsosd
  - OSD
  - 顯示
---

# DeepStream 7.1 Gst-nvdsosd 插件

## 一、功能概述

疊加（overlay）插件，於影像幀上繪製 **BBox、文字、ROI 多邊形、箭頭、線段、圓形**；文字與多邊形參數透過 metadata 設定。

| 方向 | 內容 |
|------|------|
| 輸入 buffer | CPU 模式：RGBA；GPU 模式：RGBA / NV12 PL / NV12 BL |
| 輸入 metadata | `NvDsBatchMeta`（框、文字、線參數）、`NvDsLineMeta`（ROI 多邊形） |
| 輸出 | 同一個 buffer，**原地修改** |

## 二、繪製元素與對應結構

| 元素 | Metadata 結構 | 版本 |
|------|---------------|------|
| BBox（CPU/GPU） | `NvOSD_RectParams` | DS 2.0 |
| 文字（Pango / Cairo） | `NvOSD_TextParams` | DS 2.0 |
| 多邊形線段 | `NvOSD_LineParams` | DS 3.0 |
| 半透明填色框 | `NvOSD_RectParams.bg_color` | DS 4.0 |
| 箭頭 | `NvOSD_ArrowParams` | DS 5.0 |
| 圓形 | `NvOSD_CircleParams` | DS 5.0 |
| GPU 模式繪製箭頭 / 線 / 圓 / 文字（Alpha） | 各形狀 metadata | DS 6.2 |

## 三、GObject 屬性

| 屬性 | 說明 | 值 |
|------|------|-----|
| `gpu-id` | GPU 編號（僅 dGPU） | Int |
| `process-mode` | 繪製模式：0 CPU（預設）、1 GPU | 0~2 |
| `display-bbox` | 繪製 BBox | Bool |
| `display-text` | 顯示文字 | Bool |
| `display-mask` | 繪製實例分割遮罩 | Bool |
| `display-clock` | 顯示系統時鐘 | Bool |
| `clock-font` | 時鐘 / 文字字型（CPU：Pango；GPU：TrueType） | String |
| `clock-font-size` | 時鐘字體大小 | 0~60 |
| `x-clock-offset` / `y-clock-offset` | 時鐘位置 | Int |
| `clock-color` | 時鐘顏色（0xRGBA） | Int |

> 範圍寫 0~2 但官方頁面只定義 0（CPU）與 1（GPU）。

## 四、CPU vs GPU 模式

| 項目 | CPU（0） | GPU（1） |
|------|----------|----------|
| 輸入格式 | RGBA | RGBA / NV12 PL / NV12 BL |
| 字型 | Pango | TrueType |
| BBox 邊框透明度 | ✅ | ❌ 不支援 |
| 箭頭 / 線 / 圓 / 文字 | ✅ | Alpha（DS 6.2 起） |

## 五、程式中加入自訂繪製（C）

```c
NvDsDisplayMeta *dm = nvds_acquire_display_meta_from_pool(batch_meta);

/* 文字 */
NvOSD_TextParams *t = &dm->text_params[dm->num_labels++];
t->display_text = g_strdup("Count: 3");
t->x_offset = 10; t->y_offset = 12;
t->font_params.font_name = "Serif";
t->font_params.font_size = 12;
t->font_params.font_color = (NvOSD_ColorParams){1.0, 1.0, 1.0, 1.0};
t->set_bg_clr = 1;
t->text_bg_clr = (NvOSD_ColorParams){0.0, 0.0, 0.0, 1.0};

/* 線段 */
NvOSD_LineParams *l = &dm->line_params[dm->num_lines++];
l->x1 = 100; l->y1 = 500; l->x2 = 800; l->y2 = 500;
l->line_width = 4;
l->line_color = (NvOSD_ColorParams){1.0, 0.0, 0.0, 1.0};

nvds_add_display_meta_to_frame(frame_meta, dm);
```

> 每個 `NvDsDisplayMeta` 最多 16 個元素（`MAX_ELEMENTS_IN_DISPLAY_META`），超過需再 acquire 一個。

## 相關筆記

- [[DS710-PG-Gst-nvmultistreamtiler]] — 拼接畫面
- [[DS800-APIGuide]] — Display Meta API
- [[DS800-PG-Gst-nvdsosd]] — DS 8.0 版本（可對照）
