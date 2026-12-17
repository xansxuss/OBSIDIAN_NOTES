---
title: DeepStream 7.1 Developing Extensions for DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Zero_Coding_Developing_Extension.html
author: NVIDIA
published:
created: 2026-11-28
description: 開發 DeepStream 專用 extension：命名空間與標頭、註冊樣板、簡單 component、INvDsInPlaceDataHandler probe、屬性控制、觸發 action、處理 signal 與設定提供者。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GXF
  - Extension
---

# DeepStream 7.1 開發 DeepStream Extension

> ⚠️ 7.1 / 7.0 本頁拒絕自動擷取，依 6.1 原始檔摘要與搜尋片段整理。下方程式碼為**依官方描述重建的骨架**，類別與方法名稱出自官方，細節請對照 `interfaces.hpp` 與 `NvDsSampleExt` 原始碼。
>
> NVIDIA 論壇說明：目前**正式支援的只有一般 GXF extension 客製**，DeepStream extension 函式庫與部分標頭不提供下載，自建 DeepStream extension 不在支援範圍。

## 一、命名空間與標頭

| 項目 | 說明 |
|------|------|
| 命名空間 | 所有 DeepStream 型別在 `nvidia::deepstream` |
| `extensions/nvdsinterface/interfaces.hpp` | 基本介面（NvDsInterfaceExt） |
| `NvDsBaseExt` | 具體 I/O、`NvDsProbeConnector` 等 |
| Action / Signal / PropertyController / Config | 來自擁有該元件的 extension 標頭 |

## 二、註冊樣板

```cpp
#include "gxf/std/extension_factory_helper.hpp"
#include "sample_runtime_source_manipulator.hpp"

GXF_EXT_FACTORY_BEGIN()
GXF_EXT_FACTORY_SET_INFO(0x44a711e485194a68, 0x81e8be7ee4af3ff0, "NvDsSampleExt",
                         "Sample components for demonstrating usage of various "
                         "DeepStream interfaces and components",
                         "NVIDIA", "0.0.1", "Proprietary");
GXF_EXT_FACTORY_ADD(/*UUID hi*/0x..., /*UUID lo*/0x...,
                    nvidia::deepstream::NvDsSampleSourceManipulator,
                    nvidia::deepstream::INvDsComponent,
                    "Sample component for runtime source add/remove");
GXF_EXT_FACTORY_END()
```

## 三、簡單 component

```cpp
#include "extensions/nvdsinterface/interfaces.hpp"
namespace nvidia { namespace deepstream {

class NvDsSimpleComponent : public INvDsComponent {
 public:
  gxf_result_t registerInterface(nvidia::gxf::Registrar *registrar) override {
    nvidia::gxf::Expected<void> result;
    // key、headline、說明、預設值、旗標
    result &= registrar->parameter(simple_param_, "simple-param", "Simple Parameter",
                                   "Example parameter", 100UL);
    result &= registrar->parameter(handle_param_, "handle-param", "Handle Parameter",
                                   "Handle to another component", std::nullopt,
                                   GXF_PARAMETER_FLAGS_OPTIONAL);
    return nvidia::gxf::ToResultCode(result);
  }
  gxf_result_t initialize() override { return GXF_SUCCESS; }
  gxf_result_t start() override {
    // 此時管線與其他元件都已初始化，可安全透過 handle 呼叫
    auto h = handle_param_.try_get();              // 選用參數回傳 optional
    if (h) { /* (*h)->some_method(); */ }
    return GXF_SUCCESS;
  }
  gxf_result_t stop() override { return GXF_SUCCESS; }
  gxf_result_t deinitialize() override { return GXF_SUCCESS; }

  void some_method() {}                            // 公開方法供其他元件呼叫

 private:
  nvidia::gxf::Parameter<uint64_t> simple_param_;
  nvidia::gxf::Parameter<nvidia::gxf::Handle<SampleOtherComponent>> handle_param_;
};

}}  // namespace nvidia::deepstream
```

## 四、INvDsInPlaceDataHandler（probe）

```cpp
#include "extensions/nvdsbase/nvds_probe_connector.hpp"
#include "extensions/nvdsinterface/interfaces.hpp"
#include "nvds_batch_meta.h"

class NvDsSampleInPlaceDataHandler : public INvDsInPlaceDataHandler {
 public:
  gxf_result_t registerInterface(nvidia::gxf::Registrar *registrar) override {
    nvidia::gxf::Expected<void> result;
    result &= registrar->parameter(probe_connector_, "probe-connector", "Probe Connector",
                                   "Handle to a NvDsProbeConnector", std::nullopt,
                                   GXF_PARAMETER_FLAGS_OPTIONAL);
    return nvidia::gxf::ToResultCode(result);
  }
  gxf_result_t initialize() override {
    if (auto pc = probe_connector_.try_get()) {
      (*pc)->set_handler(this);                    // 註冊自己為 callback 對象
      (*pc)->set_flags(NvDsProbeFlags::BUFFER | NvDsProbeFlags::EVENT);
    }
    return GXF_SUCCESS;
  }
  bool handle_buffer(GstPad *pad, nvidia::gxf::Entity buffer) override {
    auto batch_meta = buffer.get<NvDsBatchMetaHandle>(BUF_DATA_KEY_VIDEO_BATCH_META);
    auto surface    = buffer.get<NvBufSurfaceHandle>(BUF_DATA_KEY_NVBUFSURFACE);
    if (!batch_meta || !surface) return true;      // 沒資料就放行
    /* 處理 metadata / surface */
    return true;                                   // false = 丟棄此 buffer
  }
  bool handle_event(GstPad *pad, GstEvent *event) override { return true; }

 private:
  nvidia::gxf::Parameter<nvidia::gxf::Handle<NvDsProbeConnector>> probe_connector_;
};
```

完整範例：`NvDsSampleProbeMessageMetaCreation`（產生 `NvDsEventMsgMeta` 送雲端，封裝 test5 的 `generate_event_msg_meta()`）。

## 五、控制屬性（PropertyController）

- 持有選用 handle 指向 **`NvDsOSDPropertyController`**（控制 `NvDsOSD`）
- `start()` 設定屬性（如 display-text），並起執行緒週期讀取 / 切換
- `stop()` 通知執行緒結束

```cpp
void sample_thread_func() {
  while (running_) {
    bool display_text;
    osd_ctrl_->get_display_text(&display_text);   // 型別化 get / set
    osd_ctrl_->set_display_text(!display_text);
    sleep(1);
  }
}
```

## 六、觸發 Action

- 持有 handle 指向 **`NvDsSourceManipulationAction`**（控制 `NvDsMultiSrcInput`）
- 執行緒週期呼叫 `add_source()` / `remove_source()`，失敗時記 warning
- 完整範例：`NvDsSampleSourceManipulator`

## 七、處理 Signal

```cpp
class NvDsSampleModelUpdateHandler : public INvDsComponent,
                                     public NvDsModelUpdatedSignal::Handler {
  gxf_result_t start() override {
    if (auto s = model_updated_signal_.try_get()) (*s)->set_handler(this);
    return GXF_SUCCESS;
  }
  void on_model_updated(int errorCode, char *configFilePath) override {
    /* 處理 OTA 模型更新結果 */
  }
  nvidia::gxf::Parameter<nvidia::gxf::Handle<NvDsModelUpdatedSignal>> model_updated_signal_;
};
```

## 八、設定提供者

```cpp
class MyModelConfig : public INvDsInferModelConfigComponent {
  gxf_result_t fill_config(NvDsInferModelConfig *config) override {
    config->config_file_path  = get_absolute_path("config_infer.txt");  // 相對 extension .so
    config->model_engine_path = engine_path_.try_get().value_or("");    // 選用
    return GXF_SUCCESS;
  }
  nvidia::gxf::Parameter<std::string> engine_path_;
};
```

- 以 `get_absolute_path()` 解析相對 extension 二進位的路徑，避免 YAML 寫死路徑
- 其他範例：`NvDsSampleAudioTemplateLib`、`NvDsSampleVideoTemplateLib`

## 相關筆記

- [[DS710-GC-08-DS-Components]]
- [[DS710-GC-06-Ext-Dev-Workflow]]
