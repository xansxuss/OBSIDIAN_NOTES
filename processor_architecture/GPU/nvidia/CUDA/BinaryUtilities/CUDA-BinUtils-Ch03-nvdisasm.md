---
title: CUDA Binary Utilities Ch03 - nvdisasm
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-binary-utilities/index.html#nvdisasm
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: nvdisasm 反組譯 cubin、輸出控制流程圖與暫存器 life range 的用法與完整選項表。
categorization: processor_architecture/GPU/nvidia/CUDA/BinaryUtilities
tags:
  - CUDA
  - nvdisasm
  - SASS
  - cfg
  - cubin
  - toolchain
---

# 第 3 章 nvdisasm

> 官方章節：3. nvdisasm（3.1 Usage、3.2 Command-line Options）
> 相關：[[CUDA-BinUtils-Ch02-cuobjdump]]、[[CUDA-BinUtils-Ch04-InstructionSetReference]]

## 3.1 Usage
```
nvdisasm [options] <input cubin file>
```
- **重要**：nvdisasm 需要 cubin 內含 **relocation 資訊**才能完整反組譯。
  - 若沒有，可用 `-ndf`（不做 data flow 分析），或在編譯／連結時使用 `nvlink -preserve-relocs`（或對應 `-Xnvlink`）保留 relocation。

### 控制流程圖（CFG）
```bash
nvdisasm -cfg a.cubin   | dot -Tpng > cfg.png     # 基本區塊 + 指令
nvdisasm -bbcfg a.cubin | dot -Tpng > bbcfg.png   # 只有基本區塊關係
```
需要安裝 Graphviz 的 `dot`。

### 暫存器 life range（`-plr`）
`nvdisasm -plr` 在每行 SASS 旁以欄位標示各暫存器存活區間，可判斷 register 壓力來源。

### 行號資訊
- `-g`：顯示行號資訊（需 `nvcc -lineinfo` 或 `-G`）。
- `-gi`：把原始碼行內嵌顯示在反組譯結果。

## 3.2 Command-line Options

| 選項 | 說明 |
|------|------|
| `-base` | 指定基底位址顯示 |
| `-b <SMxx>` | `--binary`：輸入為 raw binary 時指定架構（`SM50` … `SM90a`） |
| `-fun <name>` | 限定函式 |
| `-lrm count\|wide\|narrow` | life range 顯示模式 |
| `-ndf` | 關閉 data flow 分析 |
| `-novliw` | 不以 VLIW 格式顯示（一行一指令） |
| `-optf <file>` | 從檔案讀取選項 |
| `-cfg` | 輸出控制流程圖（dot） |
| `-bbcfg` | 輸出基本區塊控制流程圖 |
| `-c` | 只列出基本區塊的程式碼 |
| `-poff` | 顯示指令偏移 |
| `-hex` | 以 hex 顯示指令編碼 |
| `-plr` | 列印暫存器 life range |
| `-g` | 顯示行號資訊 |
| `-gi` | 顯示行號與原始碼 |
| `-gp` | 顯示 PC 與行號對應 |
| `-raw` | raw 輸出 |
| `-sf` | 輸出時含函式簽章資訊 |
| `-h` / `-V` | 說明／版本 |

---
上一章：[[CUDA-BinUtils-Ch02-cuobjdump]]｜索引：[[BinaryUtilities/_index|BinaryUtilities 索引]]｜下一章：[[CUDA-BinUtils-Ch04-InstructionSetReference]]
