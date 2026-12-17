---
title: DeepStream 7.1 Gst-nvdewarper 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdewarper.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdewarper GPU 魚眼 / 360 度影像校正插件：18 種投影類型、設定檔 surface 參數、與 nvstreammux num-surfaces-per-frame 搭配方式。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdewarper
  - fisheye
  - 魚眼校正
---

# DeepStream 7.1 Gst-nvdewarper 插件

## 一、功能概述

- 在 **GPU** 上對相機輸入做去畸變（dewarp）
- 一張輸入幀最多產生 **4 個 dewarp surface**，縮放至指定輸出解析度後送往下游
- 360 度場景使用 `NVDS_META_SURFACE_FISH_PUSHBROOM` 與 `NVDS_META_SURFACE_FISH_VERTCYL` 投影

| 方向 | 內容 |
|------|------|
| 輸入 | RGBA 幀 buffer |
| 輸出 | RGBA dewarp surfaces + `NvDewarperSurfaceMeta`（每 surface 的 `projection_type`、`surface_index`、`source_id`，以及 `num_filled_surfaces`） |

## 二、支援投影類型（`projection-type` 1~18）

| 來源 | 目標投影 |
|------|----------|
| Fisheye | PushBroom、Vertical Radial Cylindrical、Perspective、Fisheye、Cylindrical、Equirectangular、Panini |
| Perspective | Perspective、Equirectangular、Panini |
| Equirectangular | Cylindrical、Equirectangular、Fisheye、Panini、Perspective、PushBroom、Stereographic、Vertical Radial Cylindrical |

（編號順序：1 Fisheye→PushBroom、2 Fisheye→VertRadCyl、3 Persp→Persp、4 Fisheye→Persp、5 Fisheye→Fisheye、6 Fisheye→Cyl、7 Fisheye→Equirect、8 Fisheye→Panini、9 Persp→Equirect、10 Persp→Panini、11~18 Equirect→Cyl / Equirect / Fisheye / Panini / Persp / PushBroom / Stereographic / VertRadCyl）

## 三、功能演進

| 功能 | 版本 |
|------|------|
| 每 buffer 最多 4 surface、Aisle/Spot CSV 校正檔 | DS 3.0 |
| metadata 加入 source ID、可設定輸出 buffer 數 | DS 4.0 |
| 可設定每 buffer surface 數 | DS 5.0 |
| 進階參數：魚眼畸變係數、目標焦距與主點、旋轉軸順序、旋轉矩陣 | DS 6.2 |

## 四、GObject 屬性

| 屬性 | 說明 |
|------|------|
| `config-file` | 設定檔絕對路徑 |
| `gpu-id` | GPU 編號（僅 dGPU） |
| `source-id` | 來源 ID（例如相機 ID） |
| `num-batch-buffers` | 每 buffer dewarp surface 數（0~4） |
| `nvbuf-memory-type` | dGPU：0/1/2/3；Jetson：0/4 |

> 屬性依序套用；`num-batch-buffers` 同時出現在命令列與設定檔時，**最後解析者生效**。

## 五、設定檔

### 全域鍵

| 參數 | 說明 |
|------|------|
| `output-width` / `output-height` | 輸出縮放解析度 |
| `dewarp-dump-frames` | 傾印的 dewarp 幀數 |
| `num-batch-buffers` | 每 buffer surface 數（0~4） |
| `aisle-calibration-file` / `spot-calibration-file` | 360 度用 CSV 校正檔；設定後 `[surface<n>]` 被忽略 |

### `[surface<n>]`（n = 0~3）

| 參數 | 說明 | 範圍 |
|------|------|------|
| `projection-type` | 投影類型 | 1~18 |
| `surface-index` | 同投影類型時區分 surface | ≥ 0 |
| `width` / `height` | surface 尺寸 | > 0 |
| `top-angle` / `bottom-angle` | 垂直視角（度） | -180 ~ 180 |
| `pitch` / `yaw` / `roll` | 觀看旋轉角（度） | 0 ~ 360 |
| `focal-length` | 鏡頭焦距（pixel/radian），單值或 `fx;fy` | > 0 |
| `src-fov` | 來源垂直 FOV（未給焦距時用來推算） | > 0 |
| `distortion` | 畸變係數：透視 5 個、魚眼 4 個徑向值；預設 0 | — |
| `src-x0` / `src-y0` | 來源投影中心（預設 `(w-1)/2`、`(h-1)/2`） | — |
| `cuda-address-mode` | 0 clamp（取邊緣像素，預設）、1 border（透明黑） | — |
| `rot-axes` | 旋轉順序 XYZ/XZY/**YXZ（預設）**/YZX/ZXY/ZYX（X=pitch、Y=yaw、Z=roll） | — |
| `control` | Panini / Stereographic / PushBroom 的扭曲強度；0 等同透視 | — |
| `rot-matrix` | 3×3 旋轉矩陣（9 個 float），覆蓋 yaw/pitch/roll | — |
| `dst-focal-length` / `dst-principal-point` | 目標焦距與主點，覆蓋 top/bottom angle | — |

> 未設定 top/bottom angle 與目標焦距/主點時，目標中心與焦距與來源相同。

## 六、搭配 nvstreammux

dewarper 固定輸出 `num-batch-buffers` 個 surface，下游 streammux 必須配合：
- `batch-size` 必須是 surface 數的**倍數**
- `num-surfaces-per-frame` 設為 surface 數

| 情境 | streammux 設定 |
|------|----------------|
| 4 surface 魚眼 | `batch-size=4 num-surfaces-per-frame=4` |
| 單一透視 surface | `batch-size=1 num-surfaces-per-frame=1` |

## 七、範例

設定檔位置：`sources/apps/sample_apps/deepstream-dewarper-test/`
- `config_dewarper.txt`：4 surface 魚眼（搭配 `sample_cam6.mp4`）
- `config_dewarper_perspective.txt`：單一透視（搭配 `yoga.mp4` / `yoga.jpg`）

```bash
# dGPU（Jetson 將 nveglglessink 換成 nv3dsink）
gst-launch-1.0 filesrc location=sample_cam6.mp4 ! qtdemux ! h264parse ! nvv4l2decoder \
  ! nvvideoconvert ! nvdewarper config-file=config_dewarper.txt source-id=6 ! m.sink_0 \
  nvstreammux name=m width=960 height=752 batch-size=4 num-surfaces-per-frame=4 \
  ! nvmultistreamtiler ! nveglglessink
```

透視範例：streammux `width=3680 height=2428 batch-size=1 num-surfaces-per-frame=1`。
圖片範例：`nvjpegdec` → `nvdewarper`（透視設定）→ `jpegenc` 輸出 `output.jpg`。

## 相關筆記

- [[DS710-PG-Gst-nvstreammux]] / [[DS710-PG-Gst-nvstreammux-New]]
- [[DS800-PG-Gst-nvdewarper]] — DS 8.0 版本（可對照）
