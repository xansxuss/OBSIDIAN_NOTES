---
title: DeepStream 7.1 Gst-nvdspostprocess in DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_postprocessing_plugin.html
author: NVIDIA
published:
created: 2026-11-23
description: nvdspostprocess 實際用法：YOLOv3、FasterRCNN 偵測、nvinferserver 主分類、MaskRCNN（PeopleSegNet）設定與管線，以及內建解析函式對照表。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdspostprocess
  - YOLO
  - MaskRCNN
---

# DeepStream 7.1 Gst-nvdspostprocess 使用指南

DS 6.1 釋出的插件，解析 nvinfer / nvinferserver 輸出 tensor。插件規格見 [[DS710-PG-Gst-nvdspostprocess]]；本篇為各模型的實際設定。

## 共通步驟

1. 推論設定：`network-type=100`（關閉 nvinfer 內建後處理）+ `output-tensor-meta=1`
2. 建立 nvdspostprocess YAML
3. 管線：`nvinfer → nvdspostprocess → nvvideoconvert → nvdsosd → sink`

## 一、YOLOv3

前置：完成 `objectDetector_Yolo` README，另存 `config_infer_primary_yoloV3_modified.txt`

```yaml
# config_detector.yml
property:
  num-detected-classes: 80
  cluster-mode: 2                     # NMS
  network-type: 0
  parse-bbox-func-name: NvDsPostProcessParseCustomYoloV3
class-attrs-all:
  nms-iou-threshold: 0.5
  pre-cluster-threshold: 0.7
```

```bash
gst-launch-1.0 filesrc location=sample_1080p_h264.mp4 ! decodebin ! m.sink_0 \
  nvstreammux name=m batch-size=1 width=1920 height=1080 \
  ! nvinfer config-file-path=config_infer_primary_yoloV3_modified.txt \
  ! nvdspostprocess postprocesslib-config-file=config_detector.yml \
      postprocesslib-name=/opt/nvidia/deepstream/deepstream/lib/libpostprocess_impl.so \
  ! nvvideoconvert ! nvdsosd ! nveglglessink sync=0     # Jetson: nv3dsink
```

## 二、Faster R-CNN

```yaml
property:
  num-detected-classes: 21
  parse-bbox-func-name: NvDsPostProcessParseCustomFasterRCNN
class-attrs-all:
  topk: 20
  nms-iou-threshold: 0.4
  pre-cluster-threshold: 0.5
class-attrs-0:
  pre-cluster-threshold: 1.1          # 濾掉 background
```

## 三、主分類（nvinferserver，dGPU Triton 容器）

1. `/opt/nvidia/deepstream/deepstream/samples` 執行 `prepare_ds_triton_model_repo.sh`；重裝 ffmpeg 後執行 `prepare_classification_test_video.sh`
2. 以 `config_infer_primary_classifier_densenet_onnx.txt` 先驗證
3. 修改 nvinferserver 設定另存 `..._modified.txt`：

```protobuf
infer_config { postprocess { other {} } }
output_control { output_tensor_meta: true }
```

```yaml
# config_classifier.yml
property:
  network-type: 1
  process-mode: 1
  classifier-threshold: 0.2
  gie-unique-id: 5
  classifier-type: ObjectClassifier
  labelfile-path: densenet_labels.txt
```

```bash
... ! nvinferserver config-file-path=config_infer_primary_classifier_densenet_onnx_modified.txt \
    ! nvdspostprocess postprocesslib-config-file=config_classifier.yml ... ! nveglglessink sync=1
```

## 四、Mask R-CNN（PeopleSegNet）

1. 依 TAO 預訓練模型 README 取得模型；**需編譯替換 TensorRT OSS plugin**
2. 用 `config_infer_primary_peopleSegNet.txt` + `nvdsosd display-mask=1 process-mode=0` 驗證
3. 設 `network-type=100`、`output-tensor-meta=1` 另存 `..._modified.txt`

```yaml
# config_mrcnn.yml
property:
  num-detected-classes: 2
  cluster-mode: 4                     # 不分群
  network-type: 3                     # 實例分割
  labelfile-path: peopleSegNet_labels.txt
  parse-bbox-instance-mask-func-name: NvDsInferParseCustomMrcnnTLTV2
class-attrs-all:
  pre-cluster-threshold: 0.8
```

## 五、內建解析函式（`/opt/nvidia/deepstream/deepstream/lib/libpostprocess_impl.so`）

| 函式 | 模型 |
|------|------|
| `NvDsPostProcessParseCustomResnet` | DeepStream 內附 ResNet-10 |
| `NvDsPostProcessParseCustomTfSSD` | TF / ONNX SSD |
| `NvDsPostProcessParseCustomNMSTLT` | TAO SSD、FRCNN、DSSD、RetinaNet |
| `NvDsPostProcessParseCustomBatchedNMSTLT` | TAO YOLOv3、YOLOv4 |
| `NvDsPostProcessParseCustomMrcnnTLTV2` | TAO Mask R-CNN |
| `NvDsPostProcessParseCustomFasterRCNN` | Faster R-CNN |
| `NvDsPostProcessClassiferParseCustomSoftmax` | 內附 ResNet-18 車型分類 |
| `NvDsPostProcessParseCustomSSD` | SSD |
| `NvDsPostProcessParseCustomYoloV3` / `YoloV3Tiny` | YOLOv3 / Tiny |
| `NvDsPostProcessParseCustomYoloV2` / `YoloV2Tiny` | YOLOv2 / Tiny |

## 相關筆記

- [[DS710-PG-Gst-nvdspostprocess]]
- [[DS710-CustomModel]]
