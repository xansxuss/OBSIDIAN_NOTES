---
title: "DeepStream 8.0 GXF 核心 C++ API"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GXF_Core_C%2B%2B_APIs.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 核心 C++ API：Expected 錯誤處理、Component/Entity/Handle/Parameter 以及 Registrar 參數登錄
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - GXF
  - Cpp
  - NVIDIA
---

GXF 核心 C++ API（命名空間 `nvidia::gxf`）：`Expected`、`Component`、`Entity`、`Handle`、`Parameter` 與參數登錄。

## Expected：錯誤處理

`Expected<T>` ＝ `nvidia::Expected<T, gxf_result_t>`：要嘛含型別 T 的值，要嘛含 `gxf_result_t` 錯誤碼（類似 C++23 `std::expected`）。

| 函式 | 說明 |
|---|---|
| `Expected(T value)` | 以值建構（也有 move 版） |
| `has_value()` | 是否含值 |
| `value()` | 取值；若是以 `Unexpected` 建構，會觸發 assert |
| `error()` | 取錯誤碼；若含值則觸發 assert |
| `ForwardError(expected)` | 取出錯誤碼並轉成 `Unexpected`（用於把錯誤往上傳） |
| `ToResultCode(result)` | 含值回 `GXF_SUCCESS`，否則回錯誤碼 |
| `ExpectedOrCode(code[, value])` | 碼為 `GXF_SUCCESS` 回成功（或值），否則回含該錯誤碼的 `Unexpected` |
| `ExpectedOrError(expected, value)` | expected 有效就回傳給定的值，否則轉傳錯誤 |
| `AccumulateError(previous, current)` | 累積兩個錯誤碼／Expected：先回傳不是 `GXF_SUCCESS` 的那個 |

```cpp
Expected<int> ok{42};                              // 以值建立
Expected<int> bad = Unexpected{GXF_OUT_OF_MEMORY}; // 以錯誤碼建立

int v = ok.value();                  // 42
gxf_result_t e = bad.error();        // GXF_OUT_OF_MEMORY
// ok.error() 或 bad.value() 會觸發 GXF_ASSERT

gxf_result_t code = ToResultCode(ok);    // GXF_SUCCESS
Expected<int> r = ExpectedOrCode(GXF_SUCCESS, 42);

Expected<int> Divide(int a, int b) {     // 以 Expected 簡化錯誤處理
  if (b == 0) return Unexpected{GXF_INVALID_ARGUMENT};
  return a / b;
}
Expected<int> res = Divide(42, 0);
if (res.has_value()) { int v2 = res.value(); } else { gxf_result_t err = res.error(); }
```

## Component

所有 GXF 元件的基底類別；元件是 entity 的一部分，提供 entity 的功能。**複製／移動建構與賦值皆被刪除。**

| 成員 | 說明 |
|---|---|
| `virtual initialize() = 0` | 元件生命週期開始，**取代建構子**；在 entity 的所有元件建立後呼叫 |
| `virtual deinitialize() = 0` | 生命週期結束，**取代解構子**；同一 entity 內各元件的反初始化順序不保證 |
| `virtual registerInterface(Registrar*) = 0` | 登錄元件所有參數；只用於此目的，因為 runtime 可能隨時呼叫 |
| `context()` / `eid()` / `cid()` / `tid()` | GXF context、所屬 entity ID、元件 ID、型別 ID |
| `type_name()` / `name()` / `entity()` | 型別名稱、元件名稱、擁有它的 entity |
| `internalSetup(...)` | 只供 GXF 內部呼叫 |
| `getParameter<T>(key)` | 以登錄時的 key 查詢參數值 |
| `setParameter<T>(key, value)`（含 `Handle<T>` 版） | 設定參數 |
| `parseParameter(key, YAML::Node, prefix)` | 以 YAML node 設定參數 |
| `wrapParameter(key)` | 把參數目前值包成 YAML node |
| `getParametersOfType<T>()` / `getParameterInfo(key)` | 查詢某型別所有參數／單一參數的 `ComponentParameterInfo` |

```cpp
class Foo : public Component {
 public:
  gxf_result_t registerInterface(Registrar* registrar) override {
    registrar->parameter(count_, "count", 1);     // 登錄 count 參數
    return GXF_SUCCESS;
  }
  Parameter<int> count_;
};
```

## Entity

Entity 擁有多個元件，這些元件決定其功能；entity 本身只是唯一識別碼，靠引用計數管理。

| 成員 | 說明 |
|---|---|
| `New(context, name = nullptr)`（static） | 建立新 entity，呼叫者擁有它 |
| `Own(context, eid, item_ptr)` / `Shared(context, eid, item_ptr)`（static） | 以既有 ID 建立 handle：`Own` 接管所有權（不增加引用計數），`Shared` 共享（引用計數 +1） |
| `Entity()` | 預設建構：沒有有效 context／ID 的 null entity；另有複製與 move 建構 |
| `~Entity()` | 引用計數 −1 |
| `context()` / `eid()` / `is_null()` / `name()` | context、ID、是否為空、名稱 |
| `activate()` / `deactivate()` | 啟用／停用（對應 `GxfEntityActivate`／`GxfEntityDeactivate`） |
| `clone()` | 複製出共享所有權的 entity |
| `add(tid, name)` / `add<T>(name)` | 加入指定型別 ID／已登錄型別 T 的元件 |
| `get(tid, name)` / `get<T>(name)` | 依型別與名稱取得元件；找不到會 assert |
| `findAll<N>()` / `findAll<T, N>()` | 找出所有（或某型別的）元件，回傳配置在堆疊上的 `FixedVector`（容量 N） |
| `findAllHeap<…>()` | 同上，但配置在堆積（heap） |
| `remove(tid, name)` / `remove<T>(name)` / `remove(cid)` | 依型別 ID、型別、元件 ID 移除元件 |
| `entity_item_ptr()` | 回傳 entity item 指標 |

## Handle

### UntypedHandle

Handle 的基底類別，不指定型別即可存取元件。`Null()`、`Create(context, cid)`、`context()`、`cid()`、`tid()`、`is_null()`、`explicit operator bool`（非 null 為真）、`name()`，皆有預設的複製／移動。

### `Handle<T>`

繼承 `UntypedHandle`，提供特定型別的元件存取。

| 成員 | 說明 |
|---|---|
| `Null()` | null handle |
| `Unspecified()` | 未指定 handle：用來表示「將來會建立」的元件，是一個獨特的 handle |
| `Create(context, cid)` / `Create(untyped_handle)` | 由元件 ID／untyped handle 建立 |
| `==`、`!=`、`<` | 比較：指向同一元件、不同元件、以元件 ID 比大小 |
| `operator T*()`、`operator->()`、`get()` | 取得元件指標 |
| `try_get()` | 取得 `Expected<T*>`；handle 無效時回傳錯誤 |

## Parameter

`Parameter<T>` 是可被元件設定與存取的值，提供型別安全且方便的管理方式。

| 成員 | 說明 |
|---|---|
| `Parameter()` | 預設建構：未初始化 |
| `get()` / `operator const T&()` | 取目前值；**僅在參數於介面中標為 mandatory 時有效** |
| `try_get()` | 嘗試取值；未設定或有錯誤時回傳 `Unexpected` |
| `set(value)` | 設定值；值無效時回傳錯誤 |
| `connect(ParameterBackend<T>*)` | 連接 backend（管理值並提供存取） |
| `key()` | 取得 key（用於在參數表查找） |
| `set_without_propagate(value)` | 設定值但不通知 backend（僅供 backend 使用） |

### 參數型別與自訂 Parser／Wrapper

GXF 原生支援多種參數型別（見 `gxf_parameter_type_t`），所有標準 C++ 資料型別都支援。自訂型別（如列舉）要特化 `ParameterParser<T>::Parse`（YAML → 值）與 `ParameterWrapper<T>::Wrap`（值 → YAML）：

```cpp
enum struct MyEnum { kValue0 = 0, kValue1 = 1 };

template <> struct ParameterParser<MyEnum> {            // YAML 字串 → 列舉
  static Expected<MyEnum> Parse(gxf_context_t context, gxf_uid_t component_uid,
                                const char* key, const YAML::Node& node, const std::string& prefix) {
    const std::string value = node.as<std::string>();
    if (strcmp(value.c_str(), "Value0") == 0) return MyEnum::kValue0;
    if (strcmp(value.c_str(), "Value1") == 0) return MyEnum::kValue1;
    return Unexpected{GXF_ARGUMENT_OUT_OF_RANGE};       // 不認得的字串
  }
};
template<> struct ParameterWrapper<MyEnum> {            // 列舉 → YAML 字串
  static Expected<YAML::Node> Wrap(gxf_context_t context, const MyEnum& value) {
    YAML::Node node(YAML::NodeType::Scalar);
    switch (value) {
      case MyEnum::kValue0: node = std::string("Value0"); break;
      case MyEnum::kValue1: node = std::string("Value1"); break;
      default: return Unexpected{GXF_PARAMETER_OUT_OF_RANGE};
    }
    return node;
  }
};
```

## 參數登錄（Registrar）

`Registrar` 用於登錄元件的參數與資源，只能在 `registerInterface()` 內使用。`parameter()` 有多個多載，依需要提供更多中繼資訊：

| 多載 | 提供的資訊 |
|---|---|
| `parameter(p, key)` | 只有 key |
| `parameter(p, key, headline)` | key＋標題 |
| `parameter(p, key, headline, description)` | key＋標題＋描述 |
| `parameter(p, key, headline, description, default_value)` | 再加預設值 |
| `parameter(p, key, headline, description, default_value, flags)` | 再加旗標（如 `GXF_PARAMETER_FLAGS_OPTIONAL`） |
| `parameter(p, key, headline, description, flags)` | 含旗標，無預設值 |
| `parameter(p, ParameterInfo<T>)` | 以 `ParameterInfo` 一次給所有中繼資料 |

其他：`registerParameterlessComponent<T>()`（登錄無參數元件；若未覆寫 `registerInterface()`，GXF 內部會呼叫）、`NoDefaultParameter()`（登錄沒有預設值的選用參數時使用，回傳 code 為 `GXF_PARAMETER_NOT_INITIALIZED` 的 `Unexpected`）、`resource(Resource<Handle<T>>&, description)`（登錄資源）。

相關：[[DS800-GC-12-Component-Interfaces]]、[[DS800-GC-16-Core-C-APIs]]、[[DS800-GC-13-App-Cpp-APIs]]。
