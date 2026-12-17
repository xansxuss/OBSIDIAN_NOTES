---
title: CUDA Binary Utilities Ch02 - cuobjdump
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-binary-utilities/index.html#cuobjdump
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: cuobjdump 的用法、-sass/-ptx/-elf/-res-usage 等輸出與擷取範例，以及完整選項表。
categorization: processor_architecture/GPU/nvidia/CUDA/BinaryUtilities
tags:
  - CUDA
  - cuobjdump
  - SASS
  - PTX
  - fatbin
  - toolchain
---

# 第 2 章 cuobjdump

> 官方章節：2. cuobjdump（2.1 Usage、2.2 Command-line Options）
> 相關：[[CUDA-BinUtils-Ch03-nvdisasm]]、[[CUDA-BinUtils-Ch04-InstructionSetReference]]

## 2.1 Usage
```
cuobjdump [options] <file>
```
`<file>` 可為 host 執行檔、物件檔、靜態函式庫、external fatbinary 或 cubin。

常用：
```bash
cuobjdump -sass a.out          # 反組譯 SASS
cuobjdump -ptx a.out           # 列出內嵌 PTX
cuobjdump -elf a.out           # 列出 ELF 區段資訊
cuobjdump -lelf a.out          # 只列出內含的 ELF（cubin）名稱
cuobjdump -xelf all a.out      # 抽出全部 cubin；也可給名稱子字串
cuobjdump -xptx all a.out      # 抽出全部 PTX
cuobjdump -res-usage a.out     # 每個 kernel 的資源用量
```

### `-res-usage` 輸出欄位
`REG`、`STACK`、`SHARED`、`LOCAL`、`CONSTANT`、`TEXTURE`、`SURFACE`、`SAMPLER`。
- **REG / TEXTURE / SURFACE / SAMPLER** 為「數量」。
- **STACK / SHARED / LOCAL / CONSTANT** 為「位元組」。
- 用來檢查 register 壓力、spill（local memory）與 shared memory 用量，對應 [[CUDA-NVCC-Ch07-MiscellaneousUsage]] 的 `--resource-usage`。

## 2.2 Command-line Options

| 選項 | 說明 |
|------|------|
| `-all` | 列出所有 fatbin 內容（預設行為之一） |
| `-elf` | 輸出 ELF 區段資訊 |
| `-symbols` | 列出 ELF 符號表 |
| `-ptx` | 輸出 PTX |
| `-sass` | 輸出 SASS |
| `-res-usage` | 輸出資源用量 |
| `-xelf <name\|all>` | 抽出指定（或全部）ELF 檔 |
| `-xptx <name\|all>` | 抽出指定（或全部）PTX 檔 |
| `-xtext <name\|all>` | 抽出指定（或全部）文字（SASS）檔 |
| `-fun <name>` | 限定函式（mangled 名稱） |
| `-findex <n>` | 限定函式索引 |
| `-arch <sm_XY>` | 限定架構（`sm_50` … `sm_90a`） |
| `-lelf` / `-lptx` / `-ltext` | 只列出 ELF／PTX／文字檔清單 |
| `-optf <file>` | 從檔案讀取選項 |
| `-sort` | 依名稱排序 |
| `-h` | 說明 |
| `-V` | 版本 |

> 提醒：`-arch` 只能選 SASS 對應的真實架構（`sm_XY`）。名稱需用 mangled name，可先用 [[CUDA-BinUtils-Ch05-cuFilt]] 還原閱讀。

---
上一章：[[CUDA-BinUtils-Ch01-Overview]]｜索引：[[BinaryUtilities/_index|BinaryUtilities 索引]]｜下一章：[[CUDA-BinUtils-Ch03-nvdisasm]]
