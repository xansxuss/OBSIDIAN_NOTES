---
title: DeepStream 7.1 GXF Core C++ APIs
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GXF_Core_C%2B%2B_APIs.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 核心 C++ API：Expected 錯誤處理、Component 基底、Registrar::parameter 多載、Parameter<T>、Entity、UntypedHandle / Handle<T>。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GXF
  - API
  - Cpp
---

# DeepStream 7.1 GXF Core C++ APIs

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節整理。

## 一、Expected（無例外錯誤處理）

```cpp
template<typename T>
using nvidia::gxf::Expected = nvidia::Expected<T, gxf_result_t>;
```

| 函式 | 說明 |
|------|------|
| `has_value()` | 是否有值 |
| `value()` | 取值（為錯誤時 assert） |
| `error()` | 取錯誤碼（有值時 assert） |
| `ToResultCode(const Expected<T>&)` | 轉成 `GXF_SUCCESS` 或錯誤碼 |
| `ExpectedOrCode(gxf_result_t)` / `ExpectedOrCode(code, T&&)` | 由錯誤碼建 Expected |
| `ForwardError(Expected<T>)` | 取出錯誤為 `Unexpected<gxf_result_t>` |
| `AccumulateError(...)` | 合併兩個錯誤，保留第一個 |

```cpp
Expected<void> result;
result &= registrar->parameter(a_, "a");     // &= 累積錯誤
result &= registrar->parameter(b_, "b");
return ToResultCode(result);
```

## 二、Component（抽象基底）

| 方法 | 說明 |
|------|------|
| `virtual gxf_result_t initialize() = 0` | 生命週期開始（取代建構子） |
| `virtual gxf_result_t deinitialize() = 0` | 生命週期結束（取代解構子） |
| `virtual gxf_result_t registerInterface(Registrar*) = 0` | **只用來註冊參數**，runtime 可能隨時呼叫 |
| `context()`、`eid()`、`cid()`、`tid()`、`type_name()`、`name()` | 身分資訊 |
| `getParameter<T>(key)` / `setParameter<T>(key, value)` | 依 key 讀寫參數 |
| `parseParameter(key, YAML::Node, prefix)` / `wrapParameter(key)` | YAML 互轉 |
| `getParametersOfType<T>()` / `getParameterInfo(key)` | 參數中繼資料 |
| `internalSetup(context, eid, cid, registrar)` | 僅供 GXF 內部 |

```cpp
class Foo : public Component {
 public:
  gxf_result_t registerInterface(Registrar* registrar) override {
    return ToResultCode(registrar->parameter(count_, "count", 1));
  }
  Parameter<int> count_;
};
```

## 三、Registrar::parameter 多載

```cpp
parameter(Parameter<T>&, const char* key);
parameter(Parameter<T>&, key, headline);
parameter(Parameter<T>&, key, headline, description);
parameter(Parameter<T>&, key, headline, description, const T& default_value);
parameter(Parameter<T>&, key, headline, description, default_value, gxf_parameter_flags_t flags);
parameter(Parameter<T>&, key, headline, description, Unexpected, gxf_parameter_flags_t flags); // 選用、無預設
parameter(Parameter<T>&, const ParameterInfo<T>&);
template<T> registerParameterlessComponent();
static NoDefaultParameter();   // 回 Unexpected(GXF_PARAMETER_NOT_INITIALIZED)
```

## 四、Parameter<T>

| 方法 | 說明 |
|------|------|
| `get()` / `operator const T&()` | 取值（**僅必填參數**） |
| `try_get()` | 回 `Expected<T>`，選用參數用這個 |
| `set(T)` | 設值並通知 backend |
| `set_without_propagate(T)` | 只改本地值 |
| `connect(ParameterBackend<T>*)` | 綁定 backend |
| `key()` | 參數 key |

自訂型別：特化 `ParameterParser<T>::Parse(...)`（YAML → T）與 `ParameterWrapper<T>::Wrap(...)`（T → YAML）。

## 五、Entity

| 方法 | 說明 |
|------|------|
| `static Expected<Entity> New(context, name=nullptr)` | 新建，ref count = 1 |
| `static Expected<Entity> Own(context, eid)` | 包裝既有 ID 並接管所有權（不加 ref count） |
| `clone()` | 共享所有權（ref count +1） |
| `add(tid, name)` / `add<T>(name)` | 加 component |
| `get(tid, name)` / `get<T>(name)` | 取 component |
| `findAll<N>()` | 所有 component handle |
| `context()`、`eid()`、`is_null()`、`name()` | 資訊 |

## 六、Handle

| 類別 | 方法 |
|------|------|
| `UntypedHandle` | `Create(context, cid)`、`Null()`、`context()`、`cid()`、`tid()`、`name()`、`is_null()`、`operator bool` |
| `Handle<T>` | `Create(context, cid)` / `Create(UntypedHandle)`、`Unspecified()`（佔位，用於必填參數時 activate 失敗）、`get()` / `operator->` / `operator T*`、`try_get()`、比較運算子 |

## 相關筆記

- [[DS710-GC-12-Component-Interfaces]]
- [[DS710-GC-16-Core-C-APIs]]
