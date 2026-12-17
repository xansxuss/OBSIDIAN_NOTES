---
title: CUDA NVRTC Ch12 - Example Using nvrtcGetTypeName
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#example-using-nvrtcgettypename
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: host-type-name.cpp：以 host 型別（int、double、N1::S1_t）實例化 f3 模板 kernel，並需定義 NVRTC_GET_TYPE_NAME 建置
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - example
  - nvrtcGetTypeName
  - nvidia
---

# 第 12 章 Example: Using nvrtcGetTypeName

> 官方章節：12. Example: Using nvrtcGetTypeName（12.1 Code (host-type-name.cpp)、12.2 nvrtcGetTypeName Build Instructions）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 概念見 [[CUDA-NVRTC-Ch07-TemplateHostCode]]。

## 12.1 Code (host-type-name.cpp) — 程式邏輯

與 [[CUDA-NVRTC-Ch11-ExampleLoweredName]] 的流程相同，差別在 kernel 名稱的來源：

| 階段 | 做的事 |
|------|--------|
| ① GPU 碼 | `namespace N1 { struct S1_t { int i; double d; }; }` 與模板 `f3<T>`（結果 = `sizeof(T)`）|
| ② Host 端型別 | 同樣的 `N1::S1_t` 也在 host 碼中定義一次（官方註解：理想上應放在兩邊共用的標頭）|
| ③ 組名稱 | `getKernelNameForType<T>()`：`nvrtcGetTypeName<T>(&type_name)` → `"f3<" + type_name + ">"` |
| ④ 註冊 | 對 `int`、`double`、`N1::S1_t` 各取名稱，`nvrtcAddNameExpression` |
| ⑤ 編譯、載入 | 同 Ch11 |
| ⑥ 執行與驗證 | 逐一取 lowered name → `cuModuleGetFunction` → 啟動；預期值為 `sizeof(int)`、`sizeof(double)`、`sizeof(N1::S1_t)` |

```cpp
template <typename T>
std::string getKernelNameForType(void)
{
    std::string type_name;
    NVRTC_SAFE_CALL(nvrtcGetTypeName<T>(&type_name));   // 需要 -DNVRTC_GET_TYPE_NAME=1
    return std::string("f3<") + type_name + ">";
}
```

## 12.2 Build Instructions
關鍵：編譯時必須加 **`-DNVRTC_GET_TYPE_NAME=1`**；Windows 另需連 `DbgHelp.lib`（`UnDecorateSymbolName` 所在）。

```bash
# Linux — 共享庫
g++ -DNVRTC_GET_TYPE_NAME=1 host-type-name.cpp -o host-type-name \
    -I $CUDA_PATH/include -L $CUDA_PATH/lib64 \
    -lnvrtc -lcuda -Wl,-rpath,$CUDA_PATH/lib64

# Linux — 靜態庫
g++ -DNVRTC_GET_TYPE_NAME=1 host-type-name.cpp -o host-type-name \
    -I $CUDA_PATH/include -L $CUDA_PATH/lib64 \
    -lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static \
    -lcuda -lpthread
```

```bat
:: Windows — 共享庫
cl.exe -DNVRTC_GET_TYPE_NAME=1 host-type-name.cpp /Fehost-type-name ^
   /I "%CUDA_PATH%"\include ^
   "%CUDA_PATH%"\lib\x64\nvrtc.lib "%CUDA_PATH%"\lib\x64\cuda.lib DbgHelp.lib

:: Windows — 靜態庫
cl.exe -DNVRTC_GET_TYPE_NAME=1 host-type-name.cpp /Fehost-type-name ^
   /I "%CUDA_PATH%"\include ^
   "%CUDA_PATH%"\lib\x64\nvrtc_static.lib ^
   "%CUDA_PATH%"\lib\x64\nvrtc-builtins_static.lib ^
   "%CUDA_PATH%"\lib\x64\nvptxcompiler_static.lib ^
   "%CUDA_PATH%"\lib\x64\cuda.lib DbgHelp.lib user32.lib Ws2_32.lib
```

上一章：[[CUDA-NVRTC-Ch11-ExampleLoweredName]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch13-ExampleDynamicParallelism]]
