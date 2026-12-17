---
title: CUDA Binary Utilities Ch05 - cu++filt
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-binary-utilities/index.html#cu-filt
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: cu++filt 還原 C++ mangled 名稱的用法，以及 libcufilt 的 __cu_demangle API 與狀態碼。
categorization: processor_architecture/GPU/nvidia/CUDA/BinaryUtilities
tags:
  - CUDA
  - cu++filt
  - demangle
  - libcufilt
  - toolchain
---

# 第 5 章 cu++filt

> 官方章節：5. cu++filt（5.1 Usage、5.2 Command-line Options、5.3 Library Availability）
> 相關：[[CUDA-BinUtils-Ch02-cuobjdump]]、[[CUDA-NVRTC-Ch06-AccessingLoweredNames]]

## 5.1 Usage
```
cu++filt [options] [mangled_name ...]
```
- 把 CUDA／C++ 的 mangled 符號還原成可讀名稱。
- 可搭配管線：`nm file | cu++filt`、`cuobjdump -symbols a.out | cu++filt`。

```bash
cu++filt _Z6kernelPfi
```

## 5.2 Command-line Options
| 選項 | 說明 |
|------|------|
| `-_` / `--strip-underscore` | 去掉開頭底線（部分平台的符號慣例） |
| `-p` / `--no-params` | 不輸出函式參數型別 |
| `-h` | 說明 |
| `-v` | 版本 |

## 5.3 Library Availability：libcufilt
- 以函式庫形式提供，標頭為 `nv_decode.h`，可在自己的程式內還原名稱：

```c
char* __cu_demangle(const char *id, char *output_buffer, size_t *length, int *status);
```

| 參數 | 說明 |
|------|------|
| `id` | mangled 名稱 |
| `output_buffer` | 輸出緩衝區；可為 NULL，此時內部以 `malloc` 配置（呼叫端負責 `free`） |
| `length` | 緩衝區長度（輸入）／結果長度（輸出） |
| `status` | 狀態碼 |

狀態碼：`0` 成功；`-1` 記憶體配置失敗；`-2` `id` 不是合法的 mangled 名稱；`-3` 參數不合法。
- 函式為 **thread-safe**。

---
上一章：[[CUDA-BinUtils-Ch04-InstructionSetReference]]｜索引：[[BinaryUtilities/_index|BinaryUtilities 索引]]｜下一章：[[CUDA-BinUtils-Ch06-nvprune]]
