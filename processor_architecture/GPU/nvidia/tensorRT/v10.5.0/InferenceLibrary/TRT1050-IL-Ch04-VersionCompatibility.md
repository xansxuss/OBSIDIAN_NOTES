---
title: TensorRT Version Compatibility（版本相容性）
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/version-compatibility.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT Engine 跨版本與跨硬體相容性設定：VersionCompatible flag、Lean Runtime 打包、Hardware Compatibility Level。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - VersionCompatibility
  - LeanRuntime
  - HardwareCompatibility
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT Version Compatibility（版本相容性）

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/version-compatibility.html>
- 預設：engine 只相容於**建構當時**的 TRT 版本
- 相容性支援從 TRT **8.6** 起，plan 與 runtime 均需 ≥ 8.6

## 版本相容方向

| 情境 | 支援？ |
|------|--------|
| TRT 8 built engine + TRT 9/10 runtime | ✅ |
| TRT 9/10 built engine + TRT 8 runtime | ❌ |
| 版本相容 engine 效能 vs 非版本相容 | 略低 |

## 建立版本相容 Engine

```cpp
// C++
builderConfig.setFlag(BuilderFlag::kVERSION_COMPATIBLE);
IHostMemory* plan = builder->buildSerializedNetwork(network, config);
```

> 此 flag 會將 **lean runtime 副本**嵌入 plan 中。  
> 反序列化時 TRT 會自動載入內嵌的 runtime。

**信任 plan（必要步驟）**：

```cpp
runtime->setEngineHostCodeAllowed(true);
```

> 因為 plan 內含可執行程式碼，需明確宣告信任才能載入。

## 手動管理 Runtime（多模型情境優化）

若應用程式有大量模型，每個 plan 都嵌一份 runtime 太浪費空間，可排除：

```cpp
builderConfig.setFlag(BuilderFlag::kVERSION_COMPATIBLE);
builderConfig.setFlag(BuilderFlag::kEXCLUDE_LEAN_RUNTIME);  // 不嵌入 lean runtime
```

執行時手動載入指定版本的 lean runtime：

```cpp
IRuntime* v10Runtime = createInferRuntime(logger);
IRuntime* v8ShimRuntime = v10Runtime->loadRuntime(v8RuntimePath);
ICudaEngine* engine = v8ShimRuntime->deserializeCudaEngine(v8plan);
```

## 搭配 ONNX Parser 使用

需額外設定 flag，使用原生 InstanceNormalization（不用 plugin）：

```cpp
auto* parser = nvonnxparser::createParser(network, logger);
parser->setFlag(nvonnxparser::OnnxParserFlag::kNATIVE_INSTANCENORM);
```

查詢所需 VC plugin 函式庫清單：

```cpp
int64_t nbPluginLibs;
char const* const* pluginLibs = parser->getUsedVCPluginLibraries(nbPluginLibs);
```

## 硬體相容性（Hardware Compatibility）

> ⚠️ 不支援 NVIDIA DRIVE OS 或 JetPack

| Level | 適用範圍 |
|-------|---------|
| `kAMPERE_PLUS` | Ampere（SM 8.0）及更新架構 |
| `kSAME_COMPUTE_CAPABILITY` | 相同 Compute Capability 的 GPU |

```cpp
// Ampere+（SM ≥ 8.0 均可執行）
config->setHardwareCompatibilityLevel(HardwareCompatibilityLevel::kAMPERE_PLUS);

// 相同 Compute Capability（效能較 kAMPERE_PLUS 好，支援 FP8/FP4）
config->setHardwareCompatibilityLevel(HardwareCompatibilityLevel::kSAME_COMPUTE_CAPABILITY);
```

## Plan 相容性檢查機制

TRT 在 plan 中記錄：
1. **版本號**（major.minor.patch.build）：反序列化時必須完全相符；版本相容模式由嵌入的 lean runtime 核對
2. **Compute Capability**：必須與執行 GPU 相符；`kAMPERE_PLUS` 模式放寬為 ≥ 8.0
3. **硬體規格警告項目**（不匹配時警告非失敗）：
   - Global memory bus width
   - L2 cache size
   - Shared memory per block/multiprocessor
   - Texture alignment
   - Multiprocessor 數量
   - Integrated / Discrete GPU 類型

> GPU 時脈不同會導致最佳化策略（tactics）次優化，產生輕微效能下降。

## 相關參考

- [[TRT1050-AR-Ch01-ArchitectureOverview]] — 三種 Runtime（standard/lean/dispatch）說明
- [[TRT1050-IL-Ch05-RefittingEngines]] — Engine Refitting
