---
title: TensorRT 8.5.3 Sample Support Guide Ch3 - Building Samples Using Static Libraries
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/sample-support-guide/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 Sample Support Guide 第三章：使用靜態函式庫編譯範例，降低部署時的動態函式庫依賴。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - 靜態函式庫
  - 編譯
  - Sample-Guide
  - v8.5.3
---

# Ch3 Building Samples Using Static Libraries

## 3.1 靜態函式庫 vs 動態函式庫

| 項目 | 靜態（.a） | 動態（.so） |
|------|-----------|-----------|
| 部署依賴 | 無需額外 .so | 需要正確版本 .so |
| 二進位大小 | 較大 | 較小 |
| 更新彈性 | 需重新編譯 | 替換 .so 即可 |
| 適用場景 | 嵌入式、隔離部署 | 伺服器、頻繁更新 |

## 3.2 CMake 設定靜態連結

```cmake
# CMakeLists.txt 中指定靜態函式庫
set(TRT_STATIC_LIBS
    nvinfer_static
    nvparsers_static
    nvinfer_plugin_static
    nvonnxparser_static
)
target_link_libraries(my_app PRIVATE ${TRT_STATIC_LIBS})
```

## 3.3 編譯指令

```bash
cmake .. \
  -DTRT_LIB_DIR=/path/to/TensorRT/lib \
  -DBUILD_STATIC=ON
make -j$(nproc)
```

## 注意事項

- 靜態連結仍需動態連結 CUDA / cuDNN（NVIDIA 未提供靜態版本）
- TRT 靜態函式庫在某些 Linux 發行版可能不包含於標準套件，需從 tar 包取得

## 相關筆記

- [[TensorRT 8.5.3 Sample Support Guide Ch1 - Introduction]]
