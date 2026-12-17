---
title: DeepStream 7.1 Gst-nvdsvideotemplate 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdsvideotemplate.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdsvideotemplate 開源影像樣板插件：以 custom library 處理單幀或批次幀，GObject 屬性、customlib_impl 介面與 BufferResult。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdsvideotemplate
  - custom-plugin
---

# DeepStream 7.1 Gst-nvdsvideotemplate 插件

## 一、功能概述

- **開源**樣板插件，提供 custom library hook 處理單幀或批次影像
- 自訂演算法（轉換、處理）只需寫函式庫，**不必新寫 GStreamer 插件**
- 支援 NV12、RGBA

| 方向 | 內容 |
|------|------|
| 輸入 | NVMM（硬體）或 RAW（軟體）GstBuffer，NV12 / RGBA，含批次 |
| 輸出 | 轉換後的批次 NVMM buffer |

## 二、GObject 屬性

| 屬性 | 說明 | 預設 |
|------|------|------|
| `customlib-name` | 自訂函式庫名稱 | null |
| `customlib-props` | 函式庫屬性 `key:value`，可設多次（內部以 vector 保存） | null |
| `gpu-id` | GPU 編號（僅 dGPU） | — |
| `dummy-meta-insert` | 插入假 metadata | false |
| `fill-dummy-batch-meta` | 填入 nvstreammux 送來的假批次 metadata | false |

## 三、Custom Library 介面（`customlib_impl`）

| 方法 | 作用 |
|------|------|
| `SetInitParams` | 依協商好的 caps / 解析度建立輸出 buffer pool |
| `GetCompatibleCaps` | 回傳 SINK 或 SRC pad 的固定 caps |
| `HandleEvent` | 處理標準 GStreamer 事件與自訂事件（PAD_ADDED、PAD_DELETED） |
| `ProcessBuffer` | 將 GstBuffer 交給函式庫處理 |
| `SetProperty` | 設定處理用的自訂屬性 |

### BufferResult

| 值 | 意義 |
|----|------|
| `Buffer_Ok` | 由插件負責把 buffer 推往下游 |
| `Buffer_Async` | 由自訂函式庫負責推往下游 |
| `Buffer_Error` / `Buffer_Drop` | 尚未實作 |

### 骨架（C++）

```cpp
class MyCustomLib : public DSCustomLibraryBase {
public:
    bool SetInitParams(DSCustom_CreateParams *params) override {
        DSCustomLibraryBase::SetInitParams(params);   // 建立 buffer pool 等
        return true;
    }
    bool SetProperty(Property &prop) override {
        if (prop.key == "scale-factor") m_scale = std::stof(prop.value);
        return true;
    }
    char *QueryProperties() override { return strdup("scale-factor: float"); }
    BufferResult ProcessBuffer(GstBuffer *inbuf) override {
        /* 取得 NvBufSurface 與 NvDsBatchMeta 後自行處理 */
        return BufferResult::Buffer_Ok;
    }
private:
    float m_scale = 1.0f;
};

extern "C" IDSCustomLibrary *CreateCustomAlgoCtx(DSCustom_CreateParams *params) {
    return new MyCustomLib();
}
```

> 上述骨架依 `sources/gst-plugins/gst-nvdsvideotemplate/customlib_impl/` 參考實作整理；`QueryProperties` 等方法官方頁面未說明，以原始碼為準。

## 四、參考實作

- 提供 transform、transform-in-place、metadata 處理的參考函式庫，可依需求修改
- customlib base class 提供 buffer pool 建立與 caps 處理的抽象 API

## 五、範例管線

```bash
# 單路
gst-launch-1.0 filesrc location=sample_720p.mp4 ! decodebin ! nvvideoconvert \
  ! nvdsvideotemplate customlib-name="libcustom_impl.so" customlib-props="scale-factor:2.0" \
  ! nveglglessink

# 多路
gst-launch-1.0 filesrc location=sample_720p.mp4 ! decodebin ! m.sink_0 \
  nvstreammux name=m width=640 height=480 batch-size=4 \
  ! nvinfer config-file-path=config_infer_primary.txt \
  ! nvdsvideotemplate customlib-name="libcustom_impl.so" customlib-props="scale-factor:2.0" \
  ! nvmultistreamtiler ! nvvideoconvert ! "video/x-raw(memory:NVMM),width=320,height=240" \
  ! nvdsosd ! nveglglessink \
  filesrc location=sample_720p.mp4 ! decodebin ! m.sink_1
```

## 相關筆記

- [[DS710-PG-Gst-nvdsaudiotemplate]] — 音訊版樣板
- [[DS800-PG-Gst-nvdsvideotemplate]] — DS 8.0 版本（可對照）
