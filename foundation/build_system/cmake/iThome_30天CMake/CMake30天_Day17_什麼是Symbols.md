---
title: CMake30天 Day 17 什麼是 Symbols
source: https://ithelp.ithome.com.tw/articles/10320699
author: erichung0404
published: 2023-09-17
created: 2026-11-04
description: 複習 symbols 與 linker 合併 object files 成 ELF 的過程，並介紹用 readelf 與 objdump 檢查 binary 的方法。
categorization: foundation/build_system/cmake
tags:
  - CMake
  - symbols
  - ELF
  - readelf
  - objdump
  - linker
  - ithome-ironman
---

# CMake30天 Day 17 什麼是 Symbols

系列索引：[[CMake30天_系列索引]]｜上一篇：[[CMake30天_Day16_管理Library版本]]｜下一篇：[[CMake30天_Day18_LinkDependencies]]

> [!note] 完整度
> 原文擷取不完整（`nm` 等部分段落遺失），本篇整理可取得的內容。熟悉 C/C++ 的人，作者說可以跳過這篇。

## 為什麼要看這篇

- 搭配 Day 18 的 Link Dependencies：日後遇到 link 問題，不論是看 raw linker command 還是 `objdump` 看 op，都能自己 debug。
- 專案變複雜、library 與外部套件變多後，dependency tree 變得複雜，就容易出現 build error。

## Symbols 是什麼

- Day 11 說 symbols 包含各種變數，但嚴格來說，以單一 source file 為例，symbols 包含該檔案中**除 static variable 以外宣告的所有**變數與函式。
- 原因：static 是 local scope；而 symbols 的主要目的，是讓 linker 能找到 reference symbol 所需項目的真正位置，才能在產生 ELF 時 relocate 並填入欄位，所以只需要 global scope 的項目。
- 實際觀察 symbols 的做法，可回顧 [[CMake30天_Day12_寫出我的第一個Library]]（用 `nm` 看 U 與 T）。

## 檢查 binary 的工具

### `readelf`

- 檢查 ELF 類型的 binary，可看 relocation table、symbols、section headers 等；ELF 格式見 `elf(5)`。

```bash
readelf -SW build/src/Main | less     # -S 列出 section headers，-W 寬格式輸出
```

範例輸出中值得認識的 sections：

| section | 用途（補充，依一般 ELF 慣例） |
|---|---|
| `.interp` | 指定 dynamic linker 路徑 |
| `.dynsym`、`.dynstr` | 動態 symbols 及其名稱字串 |
| `.rela.dyn`、`.rela.plt` | relocation 資訊 |
| `.plt`、`.got` | 動態呼叫的跳板與位址表 |
| `.text` | 程式碼 |
| `.rodata` | 唯讀資料 |
| `.data`、`.bss` | 已初始化／未初始化的全域資料 |
| `.symtab`、`.strtab` | 完整 symbol table 與其字串 |

### `objdump`

- 反組譯 object file，看實際的 op 與組合語言：

```bash
objdump -d build/src/CMakeFiles/Main.dir/main.cpp.o   # -d 反組譯可執行區段
```

- 輸出會顯示 `main` 的機器碼與指令，例如 `endbr64`、`push %rbp`、`mov %rsp,%rbp` 等（原文擷取）。

## 小結

- 懂 symbols 與 ELF 結構，後面看 link 錯誤才不會一頭霧水。
- 下一篇：CMake 在建立 Link Dependency Tree 時的注意事項，見 [[CMake30天_Day18_LinkDependencies]]。
