---
title: DeepStream 7.1 DeepStream-3D Custom Apps and Libs Tutorials
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_3D_Custom_Manual.html
author: NVIDIA
published:
created: 2026-11-23
description: DS3D 框架教學：ds3d/datamap 資料格式與 API、dataloader/datafilter/datarender/databridge/datamixer 元件、內建函式庫表與撰寫自訂函式庫。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide
tags:
  - DeepStream
  - deepstream-7.1
  - DS3D
  - LiDAR
  - 教學
---

# DeepStream 7.1 DS3D Custom Apps and Libs Tutorials

## 一、範例應用

| 應用 | 內容 |
|------|------|
| `deepstream-3d-lidar-sensor-fusion` | BEVFusion（6 相機 + 1 LiDAR）、V2XFusion（batch 4） |
| `deepstream-lidar-inference-app` | 點雲推論與渲染 |
| `deepstream-3d-depth-camera` | 深度轉 3D 點並處理 |

## 二、`ds3d/datamap` 資料格式

- GStreamer 插件間傳遞的 buffer 類型，**key-value 集合**（值可為純量、結構、指標、tensor 幀）
- 一律透過 `GuardDataMap` 存取

| 操作 | 用途 |
|------|------|
| `setData(key, value)` | 存結構 / 純量**複本** |
| `setPtrData(key, shared_ptr)` | 存參考計數指標 |
| `setGuardData(key, frame)` | 存幀 / tensor 參照（不深拷貝） |
| `getData(key, out)` | 取複本 |
| `getPtrData(key, out)` | 取 `shared_ptr` 或 `GuardDataT<T>` |
| `getGuardData(key, out)` | 取 `FrameGuard` / `Frame2DGuard` 安全參照 |
| `hasData(key)` | 是否存在 |

```cpp
std::string timeKey = "DS3D::Timestamp";
if (datamap.hasData(timeKey)) {
    TimeStamp t0;
    DS_ASSERT(isGood(datamap.getData(timeKey, t0)));        // 取複本
    std::shared_ptr<TimeStamp> tPtr;
    DS_ASSERT(isGood(datamap.getPtrData(timeKey, tPtr)));   // 取共享指標
}
```

- 自訂型別需 `typeid`（uint64）避免執行期不安全轉型：
  - 自己的型別：結構內用 `REGISTER_TYPE_ID`
  - 第三方型別：特化 `ds3d::TpId<T>`
- 幀型別：LiDAR XYZI tensor、RGBA 2D 影像、自訂 tensor；以 `Wrap2DFrame` / `WrapFrame` 包裝，自訂 deleter 控制生命週期
- GstBuffer 互通：`NvDs3D_Find1stDataMap`、`NvDs3D_CreateGstBuf`、`NvDs3D_UpdateDataMap`

## 三、元件

| 元件 | 作用 | 載入方式 |
|------|------|---------|
| dataloader | 擷取 / 讀取（深度相機、LiDAR 感測器或檔案） | `GstAppSrc`（`NvDs3D_CreateDataLoaderSrc`） |
| datafilter | 處理（深度轉點雲、對齊、前處理、推論） | `nvds3dfilter`（`config-content` / `config-file`，READY 時載入） |
| datarender | 視覺化 / 傾印 | `GstAppSink`（`NvDs3D_CreateDataRenderSink`） |
| databridge | 2D batch meta / surface → datamap | `nvds3dbridge` |
| datamixer | 2D 影像 + 3D LiDAR/radar 合併 | `nvds3dmixer` |

### YAML 共通欄位

```yaml
name: lidarfilter
type: ds3d::datafilter          # dataloader / datafilter / datarender
in_caps: ds3d/datamap
out_caps: ds3d/datamap
custom_lib_path: libnvds_tritoninferfilter.so
custom_create_function: createLidarInferenceFilter
config_body:
  # 元件專屬設定
# datarender 另可設 gst_properties: { sync, async, drop }
```

## 四、內建函式庫

| 類型 | 功能 | 函式庫 | 建立函式 |
|------|------|--------|---------|
| dataloader | LiDAR 讀檔 | `libnvds_lidarfileread.so` | `createLidarFileLoader` |
| dataloader | RealSense | `libnvds_3d_dataloader_realsense.so` | `createRealsenseDataloader` |
| datafilter | 多感測 Triton 推論 | `libnvds_tritoninferfilter.so` | `createLidarInferenceFilter` |
| datafilter | 感測器對齊 | `libnvds_3d_alignment_datafilter.so` | `createLidarAlignmentFilter` |
| datafilter | LiDAR voxel 前處理 | `libnvds_3d_lidar_preprocess_datafilter.so` | `createLidarPreprocessFilter` |
| datafilter | 深度 → 點雲 | `libnvds_3d_depth2point_datafilter.so` | `createDepth2PointFilter` |
| databridge | 2D → DS3D | `libnvds_3d_video_databridge.so` | `createVideoBridge2d3d` |
| datamixer | 影像 + LiDAR | `libnvds_3d_multisensor_mixer.so` | `createMultiSensorMixer` |
| datarender | 多視角 3D 場景（GLES） | `libnvds_3d_gles_ensemble_render.so` | `NvDs3D_CreateGlesEnsembleRender` |
| datarender | 彩色點雲 / LiDAR / 2D 深度 | `libnvds_3d_gl_datarender.so` | `createPointCloudDataRender` / `createLidarDataRender` / `createDepthStreamDataRender` |

### 主要設定

| 函式庫 | 重點參數 |
|--------|---------|
| tritoninferfilter | `config_file`（nvinferserver 設定）、`mem_pool_size`、`model_inputs`（name、datatype、shape、`from` key、`is_2d_frame`）、`input_tensor_mem_type`、自訂前後處理、`postprocess`、`labels` |
| lidarfileread | `data_config_file`、`points_num`、`fixed_points_num`、`mem_type`、`mem_pool_size`、`element_size`、`file_loop`、`output_datamap_key` |
| lidar_preprocess | `mem_pool_size`、`filter_input_datamap_key`、`model_inputs`、`gpu_id`、`lidar_data_from`、輸出 tensor key |
| gles_ensemble_render | 視窗大小 / 標題、`color_clear`、`render_graph`（`texture3d_render`、`lidar3d_render`，各含 `layout: [x0,y0,x1,y1]`） |
| gl_datarender | `streams`、`title`、`width`、`height`、`block`、相機（`view_*`、`near`、`far`、`fov`）、`lidar_color`、`lidar_data_key` |

## 五、撰寫自訂函式庫

| 元件 | 繼承 | 實作 |
|------|------|------|
| dataloader | `ds3d::impl::SyncImplDataLoader` | `startImpl`、`readDataImpl`（填 datamap）、`stopImpl`、`flushImpl` |
| datafilter | `ds3d::impl::BaseImplDataFilter` | `startImpl`、`processImpl`（收 datamap，呼叫 input-consumed 與 output callback）、`stopImpl`、`flushImpl` |
| datarender | `ds3d::impl::BaseImplDataRender` | `startImpl`、`prerollImpl`、`renderImpl`、`stopImpl`、`flushImpl` |

```cpp
#include <ds3d/common/impl/impl_datafilter.h>
using namespace ds3d;

class MyFilter : public impl::BaseImplDataFilter {
protected:
    ErrCode startImpl(const std::string &content, const std::string &path) override {
        return ErrCode::kGood;                      // 解析 config_body
    }
    ErrCode processImpl(GuardDataMap datamap, OnGuardDataCBImpl outputDataCb,
                        OnGuardDataCBImpl inputConsumedCb) override {
        /* 讀取 / 加入 datamap 資料 */
        inputConsumedCb(ErrCode::kGood, datamap);
        outputDataCb(ErrCode::kGood, datamap);
        return ErrCode::kGood;
    }
    ErrCode stopImpl() override  { return ErrCode::kGood; }
    ErrCode flushImpl() override { return ErrCode::kGood; }
};

DS3D_EXTERN_C_BEGIN
DS3D_EXPORT_API abiRefDataFilter *createMyFilter() {     // 名稱 = custom_create_function
    return NewAbiRef<abiDataFilter>(new MyFilter);
}
DS3D_EXTERN_C_END
```

> 標頭路徑與回傳型別依 SDK `sources/includes/ds3d` 慣例整理，請對照實際標頭。

Triton 後處理：實作 `IInferCustomProcessor` 並匯出 factory，於 nvinferserver 設定 `custom_lib` 與處理函式名稱。

## 相關筆記

- [[DS710-PG-Gst-nvds3dfilter]] / [[DS710-PG-Gst-nvds3dbridge]] / [[DS710-PG-Gst-nvds3dmixer]]
- [[DS710-KF-01-3D-Sensor-Fusion]]
