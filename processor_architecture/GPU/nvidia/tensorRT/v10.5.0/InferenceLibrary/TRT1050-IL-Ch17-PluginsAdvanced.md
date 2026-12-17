---
title: TensorRT 10.5.0 – Plugin Advanced Topics
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/plugins-advanced.html
author: 
published: 
created: 2026-11-20
description: TensorRT Plugin 進階主題：Timing Cache 啟用、Custom Tactics 多策略計時、IPluginResource 跨 Plugin 共享資源，以及 ONNX Parser 自動匯入 Plugin 的機制。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - plugin
  - custom-layer
  - timing-cache
  - tactics
  - IPluginResource
  - ONNX
  - nvidia
---

# Plugin Advanced Topics

## Timing Cache 與 Custom Tactics

### 啟用 Timing Cache（opt-in）

若網路中有多個相同配置的 Plugin 實例（相同屬性、形狀、型別），可啟用 Timing Cache 避免重複計時，大幅縮短建構時間：

```cpp
// C++：返回非 null 字串則啟用；返回 nullptr 則停用（預設）
char const* FooPlugin::getTimingCacheID() noexcept override {
    // 通常由 plugin 屬性值組成的字串
    return "my_plugin_v1_epsilon=1e-8";
}
```

**注意事項：**
- 用戶提供的 ID 為後綴，TensorRT 自動加上輸入/輸出形狀與格式資訊作為前綴
- Cache ID 必須反映 Plugin 建立時的狀態，建立後不可改變

### Custom Tactics（自訂計時策略）

讓 TensorRT 對每種格式組合分別計時多個 kernel 實作，自動選最快：

```cpp
// 1. 宣告 tactic 數量
int32_t FooPlugin::getNbTactics() noexcept override { return 2; }

// 2. 提供 tactic ID（嚴格正整數；0 為 TensorRT 保留的預設 tactic）
int32_t FooPlugin::getValidTactics(int32_t* tactics, int32_t nbTactics) noexcept override {
    tactics[0] = 1;
    tactics[1] = 2;
    return 0;
}
```

**計時流程：**
1. `configurePlugin()` 先以當前輸入/輸出格式組合呼叫
2. `getValidTactics()` 被呼叫（可針對不同格式返回不同 tactic 集）
3. TensorRT 為每個 tactic × 格式組合計時
4. 透過 `IPluginV3OneRuntime::setTactic()` 通知最快的 tactic（即使無 custom tactics，也會以 tactic 0 呼叫）

> `getFormatCombinationLimit()`：覆寫此方法可調整每個 tactic 計時的格式組合數上限。

---

## IPluginResource：跨 Plugin 共享資源

TRT 10.0 新增功能：Plugin Registry 附帶一個 key-value store，可儲存 `IPluginResource` 物件實現跨 Plugin 共享狀態。

**使用場景範例：** 多個 Plugin 共享同一組從網路下載的大型權重（W）

### 實作 IPluginResource

```cpp
class SharedWeights : public IPluginResource {
public:
    SharedWeights(bool init = false) {
        if (init) {
            cudaMalloc((void**)&mWeights, ...);
        }
    }

    // clone() 在第一次 acquirePluginResource 時呼叫，負責初始化（下載權重）
    IPluginResource* clone() noexcept override {
        auto cloned = std::make_unique<SharedWeights>(/* init= */ true);
        // 下載權重並複製到 device 記憶體
        cudaMemcpy(cloned->mWeights, ...);
        return cloned.release();
    }

    // 引用計數歸零時呼叫
    int32_t release() noexcept override {
        cudaFree(mWeights);
        mWeights = nullptr;
        return 0;
    }

    ~SharedWeights() override { release(); }
    float* mWeights{nullptr};
};
```

### Plugin 中使用共享資源

```cpp
// onShapeChange：每次 enqueue 前呼叫，用於取得共享資源
int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
    PluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
    SharedWeights w{};
    // 第一次呼叫 acquirePluginResource 時，TensorRT 自動 clone 並初始化
    mW = static_cast<SharedWeights*>(
        getPluginRegistry()->acquirePluginResource("W", &w))->mWeights;
    return 0;
}

// 析構時釋放（TRT 10.0 無 terminate() 方法）
~FooPlugin() override {
    getPluginRegistry()->releasePluginResource("W");
}
```

**引用計數機制：** 多個 Plugin 以相同 key 呼叫 `acquirePluginResource()` 和 `releasePluginResource()`，TRT 自動管理引用計數，計數歸零時呼叫 `IPluginResource::release()`。

---

## ONNX Parser 自動匯入 Plugin

ONNX Parser 對未識別的 op 自動嘗試從 Plugin Registry 匹配：
- 以 `op_type` 為 plugin 名稱查找
- 將 node attributes 以 `PluginFieldCollection` 傳遞給 Creator
- 預設：version=`"1"`、namespace=`""`（可在 ONNX node 設定 `plugin_version`/`plugin_namespace` 屬性覆寫）

### Plugin 與 ONNX 標準算子同名的處理（TRT 10.15.1+）

| 情境 | 行為 |
|------|------|
| 有 `plugin_namespace` 屬性 | 優先匹配 Plugin |
| 無 `plugin_namespace` 屬性 | 優先匹配標準 ONNX 算子/函式 |
| `kENABLE_PLUGIN_OVERRIDE` flag 開啟 | Plugin 優先，找不到才用標準算子 |

```cpp
// C++：啟用 Plugin 優先
config->setFlag(OnnxParserFlag::kENABLE_PLUGIN_OVERRIDE);

# Python
config.set_flag(trt.OnnxParserFlag.ENABLE_PLUGIN_OVERRIDE)
```

> ⚠️ `kENABLE_PLUGIN_OVERRIDE` 使用需謹慎，若 Plugin 名稱與 ONNX 算子衝突可能造成非預期行為。

### 修改 ONNX 圖：替換子圖為 Plugin
使用 **ONNX GraphSurgeon** 工具，可在匯入前將特定子圖替換為 Plugin 節點，詳見 `onnx_packnet` 範例。

---

## 相關參考

- [[TRT1050-IL-Ch15-PluginsCpp]] — IPluginV3 C++ 實作基礎
- [[TRT1050-IL-Ch16-PluginsPython]] — Python Plugin 實作
- [[TRT1050-IL-Ch18-PluginsAPIMigration]] — V2 Plugin 遷移至 IPluginV3
