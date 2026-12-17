---
title: DeepStream 8.0 Gst-nvdsanalytics 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdsanalytics.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvdsanalytics影像分析插件：ROI過濾、人群過密、方向偵測、越線計數的設定檔寫法與輸出metadata；DS8.0已開源並新增REST API支援。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvdsanalytics
  - ROI
  - 越線偵測
---

# DeepStream 8.0 Gst-nvdsanalytics 插件

## 一、功能概述

- 對上游 `nvinfer`（主偵測）與 `nvtracker` 的 metadata 做分析
- 批次模式運作，**每路串流獨立 context**
- 所有計算以 BBox **底部中心點** `(x_left + width/2, y_top + height)` 為準
- ⚠️ **DS 8.0 起本插件已開源**；同時與 `nvtracker` 一併**新增 REST API 支援**，可於執行期動態調整規則（詳見 [[DS800-PG-Gst-nvmultiurisrcbin]] REST API 章節的設計模式，8.0 擴展到本插件）

| 功能 | 說明 | 需 tracker |
|------|------|:---:|
| ROI 過濾 | 標記 ROI 內物件、統計每幀 ROI 物件數；可反轉為 ROI 外 | ❌ |
| 人群過密 | ROI 物件數超過閾值時設旗標 | ❌ |
| 方向偵測 | 物件移動歷史是否符合指定方向向量 | ✅ |
| 越線計數 | 物件依指定方向穿越虛擬線；每幀與累計計數 | ✅ |

| 方向 | 內容 |
|------|------|
| 輸入 | NV12 / RGBA 批次 buffer + metadata |
| 輸出 | 原 buffer + frame / object 層級分析 metadata |

## 二、GObject 屬性

| 屬性 | 說明 |
|------|------|
| `unique-id` | 輸出 metadata 的 ID |
| `enable` | false = passthrough |
| `config-file` | 分析規則設定檔 |

## 三、設定檔（Key File）

### `[property]`（必要）

| 參數 | 說明 |
|------|------|
| `enable` | 啟用 |
| `config-width` / `config-height` | 規則繪製時的解析度，執行時自動縮放至實際解析度 |
| `osd-mode` | 0 不疊加、1 線 / ROI / 靜態文字、2 另加事件資訊 |
| `display-font-size` | 字體大小 |

### 各功能群組（`<n>` = 串流編號）

| 群組 | 參數 |
|------|------|
| `[roi-filtering-stream-<n>]` | `enable`、`roi-<標籤>=x1;y1;x2;y2;...`、`inverse-roi`、`class-id` |
| `[overcrowding-<n>]` | `enable`、`roi-<標籤>`、`object-threshold`、`class-id` |
| `[direction-detection-<n>]` | `enable`、`direction-<標籤>=x1;y1;x2;y2`、`class-id` |
| `[line-crossing-<n>]` | `enable`、`line-crossing-<標籤>=x1d;y1d;x2d;y2d;x1c;y1c;x2c;y2c`、`extended`、`mode`（strict/balanced/loose）、`class-id` |

```ini
[property]
enable=1
config-width=1920
config-height=1080
osd-mode=2
display-font-size=12

[roi-filtering-stream-0]
enable=1
roi-RF=295;643;579;634;642;913;56;828
inverse-roi=0
class-id=-1

[line-crossing-0]
enable=1
line-crossing-Entry=789;672;1084;900;851;773;1203;732
class-id=0
extended=0
mode=loose
```

## 四、輸出 Metadata

| 層級 | 結構 | 位置 | meta_type | 內容 |
|------|------|------|-----------|------|
| Frame | `NvDsAnalyticsFrameMeta` | `NvDsFrameMeta.frame_user_meta_list` | `NVDS_USER_FRAME_META_NVDSANALYTICS` | 每幀 ROI 計數、過密狀態、越線每幀 / 累計計數 |
| Object | `NvDsAnalyticsObjInfo` | `NvDsObjectMeta.obj_user_meta_list` | `NVDS_USER_OBJ_META_NVDSANALYTICS` | 所屬 ROI、方向與越線標籤 |

欄位定義見 `sources/includes/nvds_analytics_meta.h`。

## 五、範例應用

- 位置：`sources/apps/sample_apps/deepstream-nvdsanalytics-test/`
- 管線：

```
filesrc → decode → nvstreammux → nvinfer → nvtracker → nvdsanalytics
       → nvmultistreamtiler → nvvideoconvert → nvdsosd → sink
```

## 相關筆記

- [[DS800-PG-Gst-nvtracker]] — 方向 / 越線需要追蹤 ID；8.0 同樣新增 REST API
- [[DS800-APIGuide]] — `deepstream::AnalyticsFrameMeta` / `AnalyticsObjInfo` C++ 類別
