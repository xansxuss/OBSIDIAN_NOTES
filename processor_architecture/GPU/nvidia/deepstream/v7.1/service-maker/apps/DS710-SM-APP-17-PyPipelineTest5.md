---
title: DeepStream 7.1 Service Maker 應用範例解析 - python/pipeline_api/deepstream_test5_app
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/apps/python/pipeline_api/deepstream_test5_app/deepstream_test5.py
author: NVIDIA
published:
created: 2026-12-11
description: Service Maker Python Pipeline API旗艦範例，多管線多來源模式(nvmultiurisrcbin/CSI/V4L2/一般URI)、智慧錄影CommonFactory、PerfMonitor/EngineFileMonitor、OSD滑鼠事件
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/apps
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - PipelineAPI
  - Python
  - SmartRecording
  - MultiSource
  - 旗艦範例
---

# python/pipeline_api/deepstream_test5_app 原始碼解析

> 檔案：`deepstream_test5.py`（14KB，Python 系列範例中最大/最完整者）。對應 C++ 旗艦範例 [[DS710-SM-APP-06-CppTest5]]，兩者涵蓋的功能範疇幾乎完全對應（多管線、多來源模式、智慧錄影、效能監控、引擎檔監控、滑鼠事件處理），是學習 Service Maker Python Pipeline API **生產等級應用**最完整的參考。

## 一、命令列參數——多管線批次啟動

```python
parser.add_argument('-c', '--pipeline-config', nargs='+', required=True, help='YAML configuration file for a pipeline')
parser.add_argument('-s', '--source-config', nargs='+', required=True, help='YAML configuration file for sources of a pipeline')
```
`-c`/`-s` 兩個參數都接受**多個值**（`nargs='+'`），且數量必須相等（`len(args.pipeline_config) != len(args.source_config)` 檢查）——每一對 `(pipeline_config, source_config)` 對應**一條獨立的 `Pipeline`**，`main()` 用 `zip()` 迴圈逐一建立，對應 C++ 版 [[DS710-SM-APP-06-CppTest5]] 的 `std::vector<std::unique_ptr<Pipeline>>` 多管線陣列設計——Python 版本因為是直譯語言不需要手動管理物件生命週期，改用一般的 Python 清單（`pipelines = []`）累積多個 `Pipeline` 物件即可。

## 二、`Pipeline(name=..., config_file=...)`——具名參數建構

```python
pipeline = Pipeline(name=pipeline_name, config_file=pipeline_config_file)
```
每條管線一律從 YAML 設定檔建構（與前面範例的「YAML 或程式化二選一」不同，本篇固定走 YAML 路徑，因為管線拓撲本身是固定的，差異只在**來源配置**，所以設定檔之外還需要額外的來源建構邏輯，由程式碼依 `source_config.source_type` 動態決定）。

## 三、三種來源建構模式——與 C++ 版 `CameraBin`/`nvmultiurisrcbin`/`nvurisrcbin` 三分支一致

```python
use_multisrcbin = True if source_config.source_type == "nvmultiurisrcbin" else False
use_camerabin = True if source_config.source_type == "camerabin" else False
```
- **`nvmultiurisrcbin` 分支**：把所有來源的 URI/sensor-id/sensor-name 合併成逗號分隔字串（`','.join(...)`），一次設定到單一 `nvmultiurisrcbin` 元件的屬性上（`source_properties["uri-list"]` 等），該元件內部自行管理多路來源——對應 C++ 版本相同名稱分支，是 NVIDIA 官方建議的新式多路來源管理元件（取代逐一手動建立 `nvurisrcbin`）。
- **`camerabin` 分支**（本機攝影機，CSI 或 V4L2）：這是本篇篇幅最長、邏輯最複雜的分支——針對每一台攝影機（`source_config.camera_list`），先驗證必要欄位（`camera_type`/`camera_width`/`camera_height`/`camera_fps_n`/`camera_fps_d` 缺一則印錯誤並 `sys.exit()`），再依 `camera_type`：
  - **`"CSI"`**：（Jetson 平台專用的 CSI 攝影機介面）用 `nvarguscamerasrc`（aarch64 平台）或 `videotestsrc`（非 Jetson 平台的替代測試來源，供 x86 開發環境模擬），`sensor-id` 屬性指定實體攝影機編號（`camera_csi_sensor_id`）。
  - **`"V4L2"`**：（Video4Linux2，Linux 標準視訊裝置介面，用於 USB 攝影機等）用 `v4l2src` 搭配 `device` 屬性（`/dev/video{N}`），再經過 `capsfilter`（宣告原始擷取格式）→（非 aarch64 平台才需要的）`videoconvert`（CPU 端色彩格式轉換，因為 `v4l2src` 輸出通常不是 GPU 可直接使用的 NVMM 記憶體格式）→ `nvvideoconvert`（轉成 GPU 的 NVMM 格式）才能接上 `nvstreammux`——這條分支明確示範了「非 NVIDIA 原生視訊來源如何橋接進 DeepStream GPU 管線」的標準轉換鏈。
  - 每台攝影機各自的來源元件（`src_name`）、承接 queue（`src_queue_mux`）依序連到共用的 `nvstreammux`（`"mux"`），並記錄到 `sensor_map[i] = SensorInfo(...)` 供後續事件訊息產生器使用。
- **一般 `source_type`（如 `nvurisrcbin`）分支**：與 [[DS710-SM-APP-15-PyPipelineTest3]] 相同的手動迴圈模式，但額外多了**智慧錄影控制器**的建構（見下）。

## 四、`CommonFactory.create("smart_recording_action", ...)`與`signal.Emitter`——智慧錄影的 Python 綁定

```python
sr_controller = CommonFactory.create("smart_recording_action", "sr_controller")
if isinstance(sr_controller, signal.Emitter):
    sr_controller.set({"proto-lib": ..., "conn-str": ..., "msgconv-config-file": ..., "proto-config-file": ..., "topic-list": "test5-sr"})
    for i, _ in enumerate(source_config.sensor_list):
        source_name = f"src_{i}"
        sr_controller.attach("start-sr", pipeline[source_name])
        sr_controller.attach("stop-sr", pipeline[source_name])
        pipeline.attach(source_name, "smart_recording_signal", "sr", "sr-done")
```
`CommonFactory.create(模組名, 實例名)` 是 C++ `CustomFactory`/`CommonFactory::getInstance().createObject()`（見 [[DS710-SM-MOD-12-SmartRecordingAction]]）的 Python 對應——全域工廠註冊表，依名稱動態建立 `CustomObject` 實例，不綁定在任何特定管線上。`isinstance(sr_controller, signal.Emitter)` 檢查建立出來的物件是否實作訊號發射介面（對應 C++ `dynamic_cast<SignalEmitter*>`），確認後透過 `.set()` 設定 Kafka 連線資訊（連線字串、協定函式庫、訊息轉換設定檔皆直接從既有的 `msgbroker`/`msgconv` 元件屬性讀出再轉傳給 `sr_controller`，確保兩者設定一致），再對每個來源呼叫 `sr_controller.attach("start-sr"/"stop-sr", pipeline[source_name])`（把智慧錄影動作與對應來源元件綁定）與 `pipeline.attach(source_name, "smart_recording_signal", "sr", "sr-done")`（來源元件接收 `smart_recording_signal` 模組的 `sr-done` 回報訊號）——這整組 Python 呼叫與 C++ 版 [[DS710-SM-APP-06-CppTest5]] 的 `emitter_->attach()`/`pipeline[src_name].connectSignal()` 邏輯一一對應。

## 五、`EventMessageGenerator`——感測器感知版的事件訊息產生器

```python
class EventMessageGenerator(BatchMetadataOperator):
    def handle_metadata(self, batch_meta, frame_interval=1):
        for frame_meta in batch_meta.frame_items:
            for object_meta in frame_meta.object_items:
                if not (frame_num % frame_interval):
                    event_msg = batch_meta.acquire_event_message_meta()
                    if event_msg:
                        sensor_info = self._sensor_map[source_id] if source_id in self._sensor_map else None
                        event_msg.generate(object_meta, frame_meta, sensor_id, uri, self._labels)
                        frame_meta.append(event_msg)
```
這是 C++ 版本行內 `MsgMetaGenerator`（感測器感知版，見 [[DS710-SM-APP-06-CppTest5]]）的 Python 對應，差異在於 Python 版把 `generate()` 的細節（填寫哪些事件欄位）封裝進 `event_msg.generate(object_meta, frame_meta, sensor_id, uri, labels)` 單一方法呼叫（`pyservicemaker` 套件的 `EventMessageMeta` 提供的高階輔助方法），比 C++ 版手動填寫 `NvDsEventMsgMeta` 每個欄位更精簡；`self._sensor_map`（來源 ID→`SensorInfo` 映射）與 `self._labels`（自訂模型類別標籤清單）作為建構子參數傳入，讓同一個處理器類別可以服務任何感測器配置與標籤集合。

## 六、`on_message`——`StateTransitionMessage`/`DynamicSourceMessage` 的 Python 處理

```python
def on_message(message, osd_event_handler, sensor_map, perf_monitor, model_engine_monitor):
    if isinstance(message, StateTransitionMessage):
        if message.new_state == PipelineState.PLAYING and message.origin == "sink":
            osd_event_handler.start(); model_engine_monitor.start()
    elif isinstance(message, DynamicSourceMessage):
        if message.source_added:
            sensor_map[source_id] = SensorInfo(...)
            perf_monitor.add_stream(...)
        else:
            del sensor_map[source_id]
            perf_monitor.remove_stream(source_id)
```
對應 C++ 版 `dynamic_cast<StateTransitionMessage*>`/`dynamic_cast<DynamicSourceMessage*>`，Python 版改用 `isinstance()` 型別判斷（取代 C++ 的 `dynamic_cast`，語意相同：判斷訊息物件的實際子類別）。`pipeline.start(lambda m, o=..., s=..., ...: on_message(m, o, s, p, mem))`——用 `lambda` 搭配預設參數值（`o=osd_event_handler` 等）把多個額外的上下文物件「綁定」進回呼函式簽名中（Python 常見的閉包變數綁定手法，避免迴圈變數延遲繫結陷阱），讓 `pipeline.start()` 只需要傳一個單參數的訊息回呼函式。`message.new_state == PipelineState.PLAYING and message.origin == "sink"`——只在管線進入播放狀態**且**狀態轉換訊息源頭是 `sink` 元件時才啟動 OSD 事件處理與引擎檔監控（避免在管線尚未完全就緒時就啟動這些依賴 sink 已建立的輔助功能）。

## 七、`osd.EventHandler`——OSD 滑鼠事件處理器

```python
osd_event_handler = osd.EventHandler(osd=pipeline[OSD], tiler=pipeline[TILER], renderer=pipeline[SINK])
```
`pyservicemaker` 套件提供的高階輔助類別，把 OSD／Tiler／顯示 sink 三個元件綁在一起，提供滑鼠互動功能（例如點擊 tiler 網格中的某一路畫面可以放大顯示）——這是 C++ 版本對應邏輯（可能分散在多處元件屬性設定與訊號連接）在 Python 端的一次性封裝範例，需要在 `on_message` 偵測到管線進入播放狀態後才呼叫 `.start()`，因為此時 `sink` 的視窗才真正建立，滑鼠事件才掛得上去。

## 八、`utils.PerfMonitor`/`utils.EngineFileMonitor`——效能與引擎檔案監控輔助類別

```python
perf_monitor = utils.PerfMonitor(batch_size=..., interval=args.perf_measurement_interval_sec, source_type=source_config.source_type, show_name=not args.hide_stream_name)
perf_monitor.apply(pipeline[TILER], "sink")

model_engine_monitor = utils.EngineFileMonitor(pipeline[PGIE], pipeline[PGIE].get("model-engine-file"))
```
`PerfMonitor` 封裝了 FPS 統計邏輯（對應 C++ 模組 [[DS710-SM-MOD-03-MeasureFpsProbe]] 的功能，但做成通用輔助類別而非 probe），`.apply(tiler, "sink")` 把監控掛接到指定元件；`EngineFileMonitor` 監看 `nvinfer` 的 `model-engine-file` 路徑（偵測模型引擎檔是否被動態替換，對應 C++ 版 `NvDsModelEngineWatchOTFTrigger` 輔助類別），兩者都需要在 `reference_holders` 清單中保留一份參照（Python 沒有 C++ 的物件生命週期自動延續機制，若不保留參照，物件可能在 `main()` 迴圈進入下一輪時被垃圾回收，導致監控提前失效）。

## 九、`reference_holders`——Python 版的物件生命週期管理模式

```python
reference_holders = []
...
reference_holders.append(sr_controller)
...
reference_holders.append(osd_event_handler)
...
reference_holders.append(perf_monitor)
...
reference_holders.append(model_engine_monitor)
```
這是本篇獨有、但對所有 Python Service Maker 應用都適用的重要模式：Python 是垃圾回收語言，任何在迴圈區域變數中建立、但管線運行期間仍需持續存在（持續接收事件、持續監控）的輔助物件（智慧錄影控制器、事件處理器、監控器），都必須額外保留一份長生命週期的參照（本篇用簡單的清單累積），否則該物件可能在失去區域變數參照後被回收，導致其背後掛載的訊號處理或背景執行緒提前失效——這點在 C++（手動管理生命週期，物件只要不被刪除就會存在）與 Python（自動垃圾回收）之間是需要額外注意的語言特性差異。

## 十、與其他模組/範例的關係

- C++ 對應旗艦範例見 [[DS710-SM-APP-06-CppTest5]]（涵蓋相同的多管線/多來源/智慧錄影/效能監控功能範疇）。
- 智慧錄影動作/訊號模組見 [[DS710-SM-MOD-12-SmartRecordingAction]]／[[DS710-SM-MOD-13-SmartRecordingSignal]]。
- `add_message_meta_probe` 的事件訊息產生概念見 [[DS710-SM-MOD-01-AddMessageMetaProbe]]（本篇 `EventMessageGenerator` 是其感測器感知擴充版）。
- FPS 監控對照 [[DS710-SM-MOD-03-MeasureFpsProbe]]。

## 相關筆記

- [[DS710-SM-APP-06-CppTest5]]
- [[DS710-SM-MOD-12-SmartRecordingAction]]
- [[DS710-SM-MOD-13-SmartRecordingSignal]]
- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
- [[DS710-SM-MOD-03-MeasureFpsProbe]]
