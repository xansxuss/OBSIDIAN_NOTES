---
title: TensorRT 10.5.0 Sample Support Guide Ch03 - Building Samples Using Static Libraries
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#building-samples
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Sample Support Guide 第 3 章：以 TensorRT 靜態函式庫建置 sample 與其限制。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/SampleSupportGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - sample-support-guide
---

# 3. Building Samples Using Static Libraries

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#building-samples>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Sample-Support-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[trtexec_help]]

## 重點

說明如何以 TensorRT 靜態函式庫（含靜態連結的其他 CUDA 函式庫）建置 sample；這些 sample 也可作為「自己的應用程式如何使用 TensorRT 靜態函式庫」的參考。

- **必須使用 tar 套件**：Debian / RPM 套件缺少部分必要的靜態相依函式庫與 linker script；且靜態建置 sample 只支援 Linux x86，不支援 AArch64、Windows 等平台。
- 建置時加上 `TRT_STATIC=1`，其他 Make 參數（如 `TARGET` 指定 CPU 架構、`CUDA_INSTALL_DIR` 指定 CUDA 位置）照常附加；產出的執行檔檔名會加上 `_static` 後綴：

```bash
make TRT_STATIC=1
```

## 3.1 限制

- **CUDA 版本須一致**：建置你的應用程式時，必須使用與建置 TensorRT 相同的 CUDA Toolkit（major.minor.patch）版本。靜態二進位無法像動態函式庫那樣隱藏或避免符號重複，使用相同版本可降低符號衝突與不相容的風險。
- 若 linker 命令列包含 `libnvinfer_static.a` 與 `libnvinfer_plugin_static.a`，建議用 whole-archive 旗標，確保所有 CUDA kernel 與 TensorRT plugin 都被納入最終程式：

```text
-Wl,-whole-archive -lnvinfer_static -Wl,-no-whole-archive
-Wl,-whole-archive -lnvinfer_plugin_static -Wl,-no-whole-archive
```

- 若用 **GCC < 8.x** 建置，可能需要 RedHat Developer Toolset 8 的非共享 `libstdc++`（`libstdc++_nonshared.a`），以免連結時缺少 C++ 標準函式庫符號；官方提供以 `curl` 抓 devtoolset-8 的 RPM、用 `rpm2cpio` 與 `bsdtar` 取出該檔的單行命令（細節見官方頁面）。
- 同樣在 GCC < 8.x 下，可能還需要下列連結選項：應用程式的 object 檔必須放在 TensorRT 靜態函式庫之後，並對所有 TensorRT 靜態函式庫使用 whole-archive：

```text
-Wl,--start-group -Wl,-whole-archive -lnvinfer_static -lnvinfer_plugin_static -lnvparsers_static -lnvonnxparser_static -Wl,-no-whole-archive <object_files> -Wl,--end-group
```

  > 注意：選項中出現的 `-lnvparsers_static`，因 `libnvparsers` 已在 TensorRT 9.0 移除（見 [[TRT1050-RN-Ch02-TensorRTRelease9XX]]），在 10.x 套件中應已不存在，實務上需移除該項（官方文字未更新）。

- 若最終二進位超過 2 GB（把 TensorRT 與所有相依全部靜態連結時可能發生），連結時可能出現 relocation 問題；解法是把 GPU 程式碼移到二進位尾端，需要搭配下列 linker script 與對應的連結選項：

```text
SECTIONS
{
  .nvFatBinSegment : { *(.nvFatBinSegment) }
  .nv_fatbin : { *(.nv_fatbin) }
}
```

---
上一篇：[[TRT1050-SS-Ch02-CrossCompilingSamples]]｜索引：[[tensorRT/v10.5.0/SampleSupportGuide/_index|索引]]｜下一篇：[[TRT1050-SS-Ch04-MachineComprehension]]
