---
title: DeepStream 6.4 GXF Core C++ APIs
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GXF_Core_C%2B%2B_APIs.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF核心C++ API：Expected錯誤處理、Component基底、Registrar::parameter多載、Parameter<T>、Entity、UntypedHandle/Handle<T>。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GXF
  - API
  - Cpp
---

# DeepStream 6.4 GXF Core C++ APIs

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
| `ExpectedOrCode(gxf_result_t)` | 由錯誤碼建 Expected |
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
static NoDefaultParameter();   // 回 Unexpected(GXF_PARAMETER_NOT_INITIALIZED)
```

## 四、Parameter<T>

| 方法 | 說明 |
|------|------|
| `get()` / `operator const T&()` | 取值（**僅必填參數**） |
| `try_get()` | 回 `Expected<T>`，選用參數用這個 |
| `set(T)` | 設值並通知 backend |
| `key()` | 參數 key |

自訂型別：特化 `ParameterParser<T>::Parse(...)`（YAML → T）與 `ParameterWrapper<T>::Wrap(...)`（T → YAML）。

## 五、Entity

| 方法 | 說明 |
|------|------|
| `static Expected<Entity> New(context, name=nullptr)` | 新建，ref count = 1 |
| `static Expected<Entity> Own(context, eid)` | 包裝既有 ID 並接管所有權 |
| `clone()` | 共享所有權（ref count +1） |
| `add(tid, name)` / `add<T>(name)` | 加 component |
| `get(tid, name)` / `get<T>(name)` | 取 component |
| `findAll<N>()` | 所有 component handle |

## 六、Handle

| 類別 | 方法 |
|------|------|
| `UntypedHandle` | `Create(context, cid)`、`Null()`、`context()`、`cid()`、`tid()`、`is_null()` |
| `Handle<T>` | `Create(context, cid)`、`Unspecified()`（佔位）、`get()` / `operator->`、`try_get()` |

## 相關筆記

- [[DS640-GC-12-Component-Interfaces]]
- [[DS640-GC-16-Core-C-APIs]]
