---
title: TensorRT 10.5.0 – Plugin API Description & Migration
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/plugins-api-migration.html
author: 
published: 
created: 2026-11-20
description: TensorRT Plugin API 完整說明：IPluginV3/IPluginCreatorV3One 方法清單、V2→V3 遷移要點、Plugin 程式碼準則，以及 Plugin Shared Library 打包機制。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - plugin
  - IPluginV3
  - API-migration
  - shared-library
  - nvidia
---

# Plugin API Description & Migration

## IPluginV3 方法完整清單

### 建構期方法（僅 Builder 呼叫）

| 方法 | 說明 |
|------|------|
| `IPluginV3OneBuild::getNbOutputs` | 指定輸出 tensor 數量 |
| `IPluginV3OneBuild::getOutputShapes` | 指定輸出形狀（以輸入形狀或常數表示） |
| `IPluginV3OneBuild::supportsFormatCombination` | 是否支援特定資料型別＋格式組合 |
| `IPluginV3OneBuild::getOutputDataType` | 輸出 tensor 的資料型別 |
| `IPluginV3OneBuild::getWorkspaceSize` | 額外 scratch space 需求（非輸入/輸出緩衝區） |
| `IPluginV3OneBuild::getTimingCacheId` | 返回非 null → 啟用 Timing Cache |
| `IPluginV3OneBuild::getNbTactics` | Custom tactic 數量（0 表示不使用）|
| `IPluginV3OneBuild::getValidTactics` | 自訂 tactic ID 清單 |
| `IPluginV3OneBuild::getFormatCombinationLimit` | 每個 tactic 的格式組合計時上限 |
| `IPluginV3OneBuild::getMetadataString` | plugin 中繼資料字串（如屬性值）|
| `IPluginV3OneBuild::configurePlugin` | 傳遞輸入/輸出的形狀/型別/格式（含 min/opt/max）|

### 建構期＋執行期方法（標 `*` 者也在推論時呼叫）

| 方法 | 說明 |
|------|------|
| `IPluginV3OneBuild::attachToContext *` | 附加至 ExecutionContext，取得 context-specific 資源 |
| `IPluginV3OneRuntime::setTactic *` | 告知本次 enqueue 使用的 tactic（無自訂 tactic 則為 0）|
| `IPluginV3OneRuntime::onShapeChange *` | 傳遞具體形狀（資料相依維度仍為 wildcard）|
| `IPluginV3OneRuntime::enqueue *` | 實際執行 CUDA kernel |
| `IPluginV3::clone` | 建立新 builder/network/engine 時呼叫，返回新 plugin 物件 |

### 序列化

`IPluginV3OneRuntime::getFieldsToSerialize()`：Builder 完成 profiling 後、序列化前呼叫，回傳需寫入 Engine 的 plugin 欄位。

> ⚠️ 只序列化推論期需要的欄位，建構期參數可省略。

### IPluginV3OneBuildV2（I/O Aliasing）

若需 input-output buffer aliasing（共享記憶體），使用 `IPluginV3OneBuildV2` 取代 `IPluginV3OneBuild`，並啟用 `PreviewFeature::kALIASED_PLUGIN_IO_10_03`。

---

## Plugin 支援的格式

| 格式 | 支援型別 |
|------|---------|
| LINEAR | FP32、FP16、BF16、FP8(E4M3)、INT8、INT32 |
| CHW32 | FP32、INT8 |
| CHW2、HWC8、HWC16、DHWC8 | FP16 |
| CHW4 | FP16、INT8 |
| HWC8、HWC4、NDHWC8、NC2HW | BF16 |

---

## IPluginCreatorV3One 方法清單

| 方法 | 說明 |
|------|------|
| `getPluginName` | 返回 plugin 名稱（須與 `IPluginV3OneCore::getPluginName` 一致）|
| `getPluginVersion` | 版本（TensorRT 內建 plugin 預設為 `"1"`）|
| `getPluginNamespace` | 命名空間（預設 `""`）|
| `getFieldNames` | 返回 PluginFieldCollection，列出所有欄位名稱與型別（data 指向 nullptr）|
| `createPlugin(name, fc, phase)` | 建立 plugin 實例 |

**反序列化時：** phase=`kRUNTIME`，fc 由 `getFieldsToSerialize()` 返回的欄位填充；TensorRT 擁有返回物件的所有權。  
**網路建構時：** phase=`kBUILD`；呼叫方擁有所有權，必須自行釋放。

---

## V2 Plugin 遷移至 IPluginV3

**棄用時間表：**
- `IPluginV2`、`IPluginV2Ext`：TRT 8.5 起棄用
- `IPluginV2IOExt`、`IPluginV2DynamicExt`：TRT 10.0 起棄用

**主要遷移點（IPluginV2DynamicExt → IPluginV3）：**
1. **初始化/終止**：`initialize()`/`terminate()` 移至建構函式/析構函式或 `onShapeChange`
2. **Context-Specific 資源**：改用 `attachToContext()`
3. **序列化/反序列化**：`serialize()`/`deserialize()` → `getFieldsToSerialize()` + `createPlugin(kRUNTIME)`

---

## Plugin 程式碼準則

| 準則 | 說明 |
|------|------|
| 記憶體管理 | 建構函式或 `onShapeChange` 取得的資源須在析構函式釋放；或透過 `getWorkspaceSize` 請求 scratch space |
| 輸入驗證 | `createPlugin`（屬性檢查）、`configurePlugin`/`onShapeChange`（維度檢查）、`enqueue`（值檢查）加入 assertion |
| 錯誤返回 | `createPlugin`、`clone`、`attachToContext` 錯誤時返回 `nullptr` |
| `clone()` 效能 | 避免在 `clone()` 中進行 device 記憶體配置（builder 多次呼叫）；改在建構函式預配置，`configurePlugin` 時複製到 device |
| 自訂型別序列化 | 使用 `PluginFieldType::kUNKNOWN`，length 設為 byte 數 |

---

## Plugin Shared Library

TensorRT 支援將 Plugin 打包為 Shared Library（`.so`），並序列化進 Engine plan 檔，使引擎反序列化時自動載入。

**適用場景：** Version-Compatible Engine + Plugin 打包（無需手動管理 Plugin 載入）

**建立 Shared Library 的入口函式要求：**
```cpp
// 必須實作此函式（相當於 initLibNvInferPlugins()）
extern "C" bool initLibNvInferPlugins(void* logger, const char* libNamespace);
```

---

## 相關參考

- [[TRT1050-IL-Ch15-PluginsCpp]] — IPluginV3 C++ 實作基礎
- [[TRT1050-IL-Ch17-PluginsAdvanced]] — Timing Cache、Shared Resource
- [[TRT1050-IL-Ch04-VersionCompatibility]] — Version-Compatible Engine
