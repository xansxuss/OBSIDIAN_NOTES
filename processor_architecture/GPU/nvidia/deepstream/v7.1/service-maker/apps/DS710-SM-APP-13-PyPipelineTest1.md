---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/pipeline_api/deepstream_test1_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/pipeline_api/deepstream_test1_app/deepstream_test1.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Pipeline API旗艦範例，示範YAML設定檔與程式化建構雙模式切換，及純Python+PyTorch實作ResNet張量輸出轉換器(NMS後處理)
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - Python
  - PyTorch
  - TensorOutput
---

# python/pipeline_api/deepstream_test1_app 原始碼解析

> 檔案：`deepstream_test1.py`。本篇是 Service Maker 全系列範例中內容最豐富的一篇：不只對應 C++ Pipeline API 版本 [[DS710-SM-APP-02-CppTest1]]，更額外示範了用**純 Python＋PyTorch** 手刻一個 ResNet 偵測模型的張量輸出轉換器（取代 C++ 版 [[DS710-SM-MOD-05-ResnetTensorParser]] 呼叫的 `NvDsInferParseCustomResnet()`/`NvDsInferDBScanCluster()` C 函式），是理解「如何在 Python 端自行處理 `output-tensor-meta` 原始張量輸出」最完整的範例。

## 一、YAML 設定檔 vs 程式化建構——執行期依副檔名切換

```python
def main(file_path):
    file_ext = os.path.splitext(file_path)[1]
    if file_ext in [".yaml", ".yml"]:
        pipeline = Pipeline(PIPELINE_NAME, file_path)
        output_tensor_meta = pipeline["infer"].get("output-tensor-meta")
        if output_tensor_meta:
            pipeline["infer"].set({"filter-out-class-ids": "0;1;2;3"})
        pipeline.attach("infer", Probe("counter", ObjectCounterMarker(output_tensor_meta))).start().wait()
    else:
        (Pipeline(PIPELINE_NAME).add("filesrc", "src", {"location": file_path})...
            .attach("infer", Probe("counter", ObjectCounterMarker(output_tensor_meta=False)))
            .attach("infer", "measure_fps_probe", "my probe")
            .start().wait())
```
`main()` 依傳入檔案的副檔名二選一：`.yaml`/`.yml` 走 YAML 宣告式路徑（`Pipeline(名稱, yaml檔)` 直接從設定檔建構整條管線，對應 C++ 版 [[DS710-SM-APP-02-CppTest1]] 展示的同一種雙模式），其餘（H264 檔案）走與 C++ 版相同的程式化 `.add()`/`.link()` 鏈式建構。`pipeline["infer"].get("output-tensor-meta")`/`.set({...})`——`pipeline[元件名]` 回傳一個元件控制代理物件（對應 C++ 的 `Element`），`.get()`/`.set()` 讀寫屬性——用來判斷 YAML 設定檔是否啟用了 `output-tensor-meta`（讓 `nvinfer` 輸出原始張量而非已解析好的物件框），若啟用則額外呼叫 `.set({"filter-out-class-ids": "0;1;2;3"})` 關閉 `nvinfer` 內建的物件框產生功能（因為接下來要用自己的 Python 轉換器處理原始張量，不需要 `nvinfer` 內建解析器重複工作）。

## 二、`ResnetDetectorConverter`——純 Python＋PyTorch 的 ResNet 輸出後處理

```python
class ResnetDetectorConverter(postprocessing.ObjectDetectorOutputConverter):
    NETWORK_WIDTH = 960
    NETWORK_HEIGHT = 544
    def __call__(self, output_layers: Dict) -> List:
        bbox_data = output_layers.pop('output_bbox/BiasAdd', None)
        conv_data = output_layers.pop('output_cov/Sigmoid', None)
        ...
```
這個類別繼承 `postprocessing.ObjectDetectorOutputConverter`（`pyservicemaker` 套件提供的張量輸出轉換器基底類別），實作 `__call__(output_layers)` 把模型原始輸出層（一個 `{層名稱: 張量}` 字典）轉換成物件偵測結果清單——這是 C++ 版 [[DS710-SM-MOD-05-ResnetTensorParser]] 呼叫的 `NvDsInferParseCustomResnet()` C 函式的**完整 Python 重新實作**：
- `output_layers.pop('output_bbox/BiasAdd', ...)`/`'output_cov/Sigmoid'`——取出 ResNet 偵測模型的兩個輸出層（邊界框回歸輸出與信心度輸出，名稱對應 TensorRT/TAO 格式模型的標準輸出層名）。
- `torch.utils.dlpack.from_dlpack(...)`——再次用 DLPack 把 DeepStream 張量橋接成 PyTorch 張量（與 appsrc_test 系列範例相同的互通機制，見 [[DS710-SM-APP-07-PyFlowAppsrcTest]]）。
- 手動依網格座標計算每個候選框的中心座標與邊界（`center_x`/`center_y`/`strides`/`bbox_norm` 等變數對應 ResNet 偵測模型特有的錨點網格解碼公式，與 C++ 版 `NvDsInferParseCustomResnet()` 的解碼邏輯等價）。
- `mask = conv_tensor > self._threshold`——用信心度閾值過濾候選框（PyTorch 張量布林遮罩，取代 C 版本的逐元素迴圈判斷）。
- **`ops.nms(bboxes, scores, 0.2)`**——呼叫 `torchvision.ops.nms`（Non-Maximum Suppression，非極大值抑制：對重疊的候選框依信心度排序，剔除與已選框重疊度超過閾值的其餘框，是物件偵測後處理的標準步驟），**取代 C++ 版 `NvDsInferDBScanCluster()` 的 DBSCAN 分群演算法**——這是本篇與 C++ 版本在演算法選擇上唯一的實質差異：NMS 與 DBSCAN 是兩種不同但目的相近（去除重複偵測框）的聚類策略，說明 Service Maker 的張量後處理介面是完全開放的，使用者可以自由選用任何演算法（甚至整個 PyTorch 生態系的函式庫）取代官方預設的 C 實作。

## 三、`ObjectCounterMarker` 的雙模式——`output_tensor_meta` 旗標決定資料來源

```python
class ObjectCounterMarker(BatchMetadataOperator):
    def __init__(self, output_tensor_meta):
        self._use_tensor = output_tensor_meta
        self._postprocessing = ResnetDetectorConverter() if output_tensor_meta else None

    def handle_metadata(self, batch_meta):
        for frame_meta in batch_meta.frame_items:
            if self._use_tensor:
                for user_meta in frame_meta.tensor_items:
                    objects = self._postprocessing(user_meta.as_tensor_output().get_layers())
                    ...
                    object_meta = batch_meta.acquire_object_meta()
                    object_meta.class_id = o[0]
                    ...
                    frame_meta.append(object_meta)
            else:
                for object_meta in frame_meta.object_items:
                    ...
```
同一個 `ObjectCounterMarker` 類別依建構子參數 `output_tensor_meta` 決定資料來源：`True` 時走 `frame_meta.tensor_items`（原始張量清單）→ 呼叫 `ResnetDetectorConverter` 轉換 → 手動 `batch_meta.acquire_object_meta()` 建立物件 metadata 並 `frame_meta.append()` 掛回（讓轉換結果可以被下游疊字顯示與其他 probe 使用）；`False` 時走一般的 `frame_meta.object_items`（`nvinfer` 已內建解析好的物件框，與 [[DS710-SM-APP-08-PyFlowTest1]] 的做法相同）。兩種模式共用同一套統計與疊字顯示邏輯（計算 `vehicle_count`/`person_count`、建立 `osd.Text()`），展示 Service Maker 的 metadata 介面讓「資料從哪裡來」與「資料怎麼用」可以乾淨地分離。

## 四、`.attach("infer", "measure_fps_probe", "my probe")`——字串具名掛載

```python
.attach("infer", "measure_fps_probe", "my probe")
```
與 [[DS710-SM-APP-11-PyFlowTest4]] 的 `attach(what="add_message_meta_probe", ...)` 相同模式，這裡用字串 `"measure_fps_probe"` 直接掛載 C++ 模組 [[DS710-SM-MOD-03-MeasureFpsProbe]]（背景執行緒每 5 秒印出 FPS），再次證實**具名外掛模組可以在 C++、Python Flow API、Python Pipeline API 三種介面之間無差別重用**，不需要針對 Python 另外撰寫繫結程式碼。

## 五、與其他模組/範例的關係

- C++ 對應版本（含 `nvinfer`→`resnet_tensor_parser` 模組完整說明）見 [[DS710-SM-APP-02-CppTest1]]。
- C 原生張量解析實作見 [[DS710-SM-MOD-05-ResnetTensorParser]]（本篇是其 Python+PyTorch 版重新實作，NMS 取代 DBSCAN）。
- FPS 量測模組見 [[DS710-SM-MOD-03-MeasureFpsProbe]]。
- PyTorch/DLPack 互通機制完整說明見 [[DS710-SM-APP-07-PyFlowAppsrcTest]]。

## 相關筆記

- [[DS710-SM-APP-02-CppTest1]]
- [[DS710-SM-MOD-05-ResnetTensorParser]]
- [[DS710-SM-MOD-03-MeasureFpsProbe]]
- [[DS710-SM-APP-07-PyFlowAppsrcTest]]
