---
title: DeepStream 7.1 Using a Custom Model with DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_using_custom_model.html
author: NVIDIA
published:
created: 2026-11-23
description: nvinfer 自訂模型整合：必要設定參數、自訂輸出解析、IPlugin、非影像輸入層初始化、自訂 CUDA engine 建立與 IModelParser 介面。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide
tags:
  - DeepStream
  - deepstream-7.1
  - CustomModel
  - nvinfer
  - TensorRT
---

# DeepStream 7.1 Using a Custom Model

## 一、nvinfer 設定（`[property]`）

| 參數 | 用途 |
|------|------|
| `onnx-file` | ONNX 模型 |
| `model-file` / `proto-file` | Caffe（**TRT 10 已移除 Caffe / UFF 支援**） |
| `model-engine-file` | 已產生的 engine |
| `int8-calib-file` | INT8 校正 |
| `mean-file` / `offsets` / `maintain-aspect-ratio` | 視需要 |
| `parse-bbox-func-name` | 偵測器自訂解析 |
| `parse-classifier-func-name` | 分類器自訂解析 |
| `custom-lib-path` | 自訂函式庫 |
| `network-type` / `model-color-format` / `process-mode` | 網路類型 / 色彩 / 模式 |
| `engine-create-func-name` | 自訂 engine 建立函式 |

## 二、自訂介面總覽

- 支援：自訂 BBox 解析、IPlugin、非影像輸入層初始化、以 TensorRT Layer API 建 engine、IModelParser
- **所有介面實作放在同一個 `.so`**；nvinfer 以 `dlopen()` 載入、`dlsym()` 尋找函式名稱（定義見 `nvdsinfer_custom_impl.h`）

## 三、自訂輸出解析

- 偵測：BBox + 類別；分類：屬性；分割：另含遮罩
- 範例與 Makefile：`sources/libs/nvdsinfer_customparser`（MaskRCNN、SSD、YOLOv3/v3-tiny/v2/v2-tiny、DetectNet）

```cpp
#include "nvdsinfer_custom_impl.h"

extern "C" bool NvDsInferParseCustomMyDet(
    std::vector<NvDsInferLayerInfo> const &outputLayersInfo,   // 輸出層資訊
    NvDsInferNetworkInfo const &networkInfo,                   // 網路輸入尺寸
    NvDsInferParseDetectionParams const &detectionParams,      // 類別數、各類閾值
    std::vector<NvDsInferObjectDetectionInfo> &objectList)     // 輸出物件
{
    const float *boxes  = (const float *) outputLayersInfo[0].buffer;
    const float *scores = (const float *) outputLayersInfo[1].buffer;
    int num = outputLayersInfo[1].inferDims.d[0];
    for (int i = 0; i < num; i++) {
        int cls = 0;  /* 依模型取類別 */
        if (scores[i] < detectionParams.perClassPreclusterThreshold[cls]) continue;
        NvDsInferObjectDetectionInfo o;
        o.classId = cls;
        o.detectionConfidence = scores[i];
        o.left   = boxes[i*4+0];
        o.top    = boxes[i*4+1];
        o.width  = boxes[i*4+2] - o.left;
        o.height = boxes[i*4+3] - o.top;
        objectList.push_back(o);
    }
    return true;
}
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseCustomMyDet);   // 編譯期檢查簽章
```

```ini
parse-bbox-func-name=NvDsInferParseCustomMyDet
custom-lib-path=/path/libnvdsinfer_custom_mydet.so
```

> 函式簽章依 `nvdsinfer_custom_impl.h` 整理（官方頁面未列出）。

## 四、IPlugin

- 新程式用 **IPluginV2 / IPluginCreator**（TensorRT 5.0+）：以 `custom-lib-path` 載入，`dlopen()` 時透過 `REGISTER_TENSORRT_PLUGIN` 向 TRT 註冊
- 舊版相容 factory：
  - Caffe：`NvDsInferPluginFactoryCaffeGet` / `...Destroy`
  - UFF：`NvDsInferPluginFactoryUffGet` / `...Destroy`
  - Runtime：`NvDsInferPluginFactoryRuntimeGet` / `...Destroy`
- 範例：SSD（IPluginV2）、FasterRCNN（舊介面）

## 五、輸入層初始化

- 多輸入層網路中，**非影像輸入層**在第一次推論前初始化一次
- 範例：`objectDetector_FasterRCNN`（`NvDsInferInitializeInputLayers`）

## 六、自訂 CUDA Engine 建立

- 用於非 Caffe / UFF / ONNX 的模型，或需以 TensorRT Layer API 自建網路
- 每個 nvinfer 實例可指定各自 `engine-create-func-name` → 一個函式庫服務多個實例（例：背對背 YOLO）
- 範例：`objectDetector_YoloV3`

```cpp
extern "C" bool NvDsInferYoloCudaEngineGet(
    nvinfer1::IBuilder * const builder, nvinfer1::IBuilderConfig * const builderConfig,
    const NvDsInferContextInitParams * const initParams,
    nvinfer1::DataType dataType, nvinfer1::ICudaEngine *& cudaEngine);
```

## 七、IModelParser

- 「CUDA engine 建立」的替代：解析模型並填入 TensorRT `INetworkDefinition`
- 範例：`objectDetector_YoloV3`

## 相關筆記

- [[DS710-PG-Gst-nvinfer]]
- [[DS710-KF-14-Postprocess-Usage]] — 解析交給 nvdspostprocess 的作法
