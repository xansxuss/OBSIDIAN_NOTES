---
title: "DeepStream 8.0 開發 DeepStream Extension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Zero_Coding_Developing_Extension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: 以範例程式說明 DeepStream 元件（INvDsComponent）、probe（INvDsInPlaceDataHandler）、PropertyController、Action、Signal 與設定提供者的實作
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - Extension
  - Cpp
  - NVIDIA
---

本節以範例程式碼說明如何開發 extension，重點是以 DeepStream 為基礎的元件。為簡化，範例把元件定義與方法實作寫在一起，實務上可拆成標頭檔與 `.cpp`。

> **注意**：
> - `NvDsInterfaceExt` 提供的 `interfaces.hpp` 含 DeepStream 基本介面定義。
> - I/O、`NvDsProbeConnector` 等具體元件型別定義在 `NvDsBaseExt` 的標頭檔。
> - 各元件專屬的 Action、Signal、PropertyController、Configuration 型別，定義在該元件所屬 extension 的標頭檔。
> - 所有 DeepStream 型別都在命名空間 `nvidia::deepstream` 下；若自己用別的命名空間要留意。

## Extension 與元件工廠登錄樣板

```cpp
#include "gxf/std/extension_factory_helper.hpp"
#include "sample_runtime_source_manipulator.hpp"

GXF_EXT_FACTORY_BEGIN()
// 設定 extension 資訊：UUID（高 64 位元、低 64 位元）、名稱、描述、作者、版本、授權
GXF_EXT_FACTORY_SET_INFO(0x44a711e485194a68, 0x81e8be7ee4af3ff0, "NvDsSampleExt",
    "Sample components for demonstrating usage of various DeepStream interfaces and components",
    "NVIDIA", "0.0.1", "Proprietary");
// 每個要登錄的元件各呼叫一次：UUID、元件型別、基底型別、描述
GXF_EXT_FACTORY_ADD(0x717b2c432f104fe8, 0xb96165e408ece299,
    nvidia::deepstream::NvDsSimpleComponent, nvidia::deepstream::INvDsComponent,
    "Description of a simple component");
GXF_EXT_FACTORY_END()
```

- 引入含輔助巨集的 `gxf/std/extension_factory_helper.hpp`，以及要登錄元件的標頭檔。
- `GXF_EXT_FACTORY_BEGIN()` / `END()` 包住登錄區塊。
- UUID 為 128 位元唯一識別碼，必須在所有已登錄的 extension 與元件間唯一；程式中以兩個 64 位元無號整數表示高、低位。

## 簡單的 DeepStream 元件

繼承 `INvDsComponent`，生命週期方法皆回傳 `gxf_result_t`（失敗回 `GXF_FAILURE`）：

| 方法 | 用途 |
|---|---|
| `registerInterface()` | 登錄參數（key、標題、描述、預設值、旗標），key 用於在圖中設定值 |
| `initialize()` / `deinitialize()` | 初始化／反初始化元件；可用 `try_get()` 檢查參數是否有設定 |
| `start()` | 啟動；此時底層 DeepStream pipeline 與其他元件已初始化，可安全透過 handle 呼叫其他元件的方法 |
| `stop()` | pipeline 已停止，之後所有元件會被反初始化；在此放停止邏輯 |

```cpp
class NvDsSimpleComponent : INvDsComponent {
 public:
  void simpleComponentMethod() {}   // 公開方法：其他元件可透過 handle 呼叫
 private:
  gxf_result_t registerInterface(nvidia::gxf::Registrar *registrar) override {
    nvidia::gxf::Expected<void> result;
    result &= registrar->parameter(simple_param_, "simple-param-key",
        "Simple Parameter", "Description of the simple parameter",
        100UL,                        // 預設值
        GXF_PARAMETER_FLAGS_OPTIONAL);
    // handle 參數：可在圖中連接到另一個元件
    result &= registrar->parameter(handle_param_, "handle-parameter", "Handle Parameter",
        "Description of the handle parameter", std::nullopt, GXF_PARAMETER_FLAGS_OPTIONAL);
    return nvidia::gxf::ToResultCode(result);
  }
  gxf_result_t start() override {
    if (handle_param_.try_get() != std::nullopt) {            // 有連接元件才使用
      SampleOtherComponent *other = handle_param_.try_get().value();
      other->otherComponentMethod();
    }
    return GXF_SUCCESS;
  }
  nvidia::gxf::Parameter<uint64_t> simple_param_;
  nvidia::gxf::Parameter<nvidia::gxf::Handle<SampleOtherComponent>> handle_param_;
};
```

## 實作 `INvDsInPlaceDataHandler`（原地處理 buffer／event）

用途：在 pipeline 的 pad probe 上讀取或修改 buffer 與 event。

- 必須登錄一個 `NvDsProbeConnector` 型別的 handle 參數（`probe-connector`）。
- 在 `initialize()` 中呼叫 `set_handler(this)` 與 `set_flags(BUFFER | EVENT)`，告知 probe 此元件要處理哪類資料。
- `handle_buffer(pad, entity)`：用 `buffer_data.get<NvDsBatchMetaHandle>(BUF_DATA_KEY_VIDEO_BATCH_META)`、`get<NvBufSurfaceHandle>(BUF_DATA_KEY_NVBUFSURFACE)` 取得 `NvDsBatchMeta` 與 `NvBufSurface`（缺少則直接放行）；回傳 `true` 放行，`false` 丟棄。
- `handle_event(pad, event)`：處理 GstEvent，回傳規則同上。

```cpp
bool handle_buffer(GstPad *pad, nvidia::gxf::Entity buffer_data) override {
  if (!buffer_data.get<NvDsBatchMetaHandle>(BUF_DATA_KEY_VIDEO_BATCH_META)) return true;
  if (!buffer_data.get<NvBufSurfaceHandle>(BUF_DATA_KEY_NVBUFSURFACE)) return true;
  // ...使用 batch_meta 與 surf...
  return true;   // true 放行；false 丟棄
}
```

> 範例 extension 的 `NvDsSampleProbeMessageMetaCreation` 是此介面的完整實作。

## 控制屬性（`INvDsPropertyController`）

自訂元件可透過 PropertyController 控制以 `INvDsElement` 為基礎之元件的屬性。範例：用 `NvDsOSDPropertyController`（來自 `NvDsVisualizationExt`，標頭 `nvdsvisualization_prop_controllers.hpp`）控制 `NvDsOSD`。

- 登錄 `NvDsOSDPropertyController` 型別的 handle 參數。
- `start()` 內取得 handle，呼叫 `set_display_text(true)`，並啟動執行緒每秒用 `get_display_text()` / `set_display_text(!v)` 切換屬性；`stop()` 通知執行緒結束。

## 觸發動作（`INvDsAction`）

範例：用 `NvDsSourceManipulationAction`（來自 `NvDsSourceExt`，標頭 `nvdsinputsrc_signals.hpp`）對 `NvDsMultiSrcInput` 執行動態新增／移除來源。

```cpp
// 每 10 秒切換：新增或移除一個來源（第二個參數為 source id）
if (add) { if (!action->add_source("file:///some/file/path.mp4", 2)) GXF_LOG_WARNING("Failed to add source"); }
else     { if (!action->remove_source("file:///some/file/path.mp4", 2)) GXF_LOG_WARNING("Failed to remove source"); }
```

完整實作見範例 extension 的 `NvDsSampleSourceManipulator`。

## 處理 signal callback（`INvDsSignal`）

範例：處理 `NvDsInferVideo` 發出的 `NvDsModelUpdatedSignal`（標頭 `nvdsinference_signals.hpp`）。

- 元件同時繼承 `INvDsComponent` 與 `NvDsModelUpdatedSignal::Handler`。
- 登錄 signal handle 參數；`start()` 內 `set_handler(this)`。
- 實作 `on_model_updated(int errorCode, gchar *configFilePath)` 處理即時（on-the-fly）模型更新結果。

## 實作設定提供者（Configuration Provider）

範例：以 `INvDsInferModelConfigComponent`（標頭 `nvdsinference_config.hpp`）為 `NvDsInferVideo` 提供推論設定。

```cpp
gxf_result_t fill_config(NvDsInferModelConfig *config) override {
  // 設定檔與模型隨 extension 一起封裝；get_absolute_path() 把相對於 extension 二進位的路徑轉成執行時的絕對路徑
  config->config_file_path = get_absolute_path("config_infer_primary.txt");
  if (engine_file_.try_get() != std::nullopt)    // 提供者本身也可有參數，用來填寫設定
    config->model_engine_path = get_absolute_path(engine_file_.try_get().value());
  return GXF_SUCCESS;
}
```

`NvDsSampleAudioTemplateLib` 與 `NvDsSampleVideoTemplateLib` 是範例 extension 中其他設定提供者的例子。

相關：[[DS800-GC-06-Ext-Dev-Workflow]]、[[DS800-GC-08-DS-Components]]。
