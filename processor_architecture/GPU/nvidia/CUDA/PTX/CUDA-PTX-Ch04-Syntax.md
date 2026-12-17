---
title: PTX ISA Ch04 - Syntax
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#syntax
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 語法：來源格式、註解、敘述（指示詞與指令）、識別字，以及整數／浮點／述詞常數與常數運算式規則。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - syntax
  - assembly
---

# 第 4 章 Syntax

> 官方章節：4. Syntax（4.1 Source Format、4.2 Comments、4.3 Statements〔4.3.1 Directive Statements、4.3.2 Instruction Statements〕、4.4 Identifiers、4.5 Constants〔4.5.1–4.5.6〕）
> 相關：[[CUDA-PTX-Ch05-StateSpacesTypesVariables]]、[[CUDA-PTX-Ch11-Directives]]

PTX 是組合語言風格的文字模組；pseudo-operation 管理符號與定址。`ptxas` 負責最佳化並組譯成二進位。

## 4.1 Source Format
- ASCII 文字，換行為 `\n`；空白只用於分隔 token。
- 可用 C 前處理器 `cpp`（`#include`、`#define`、`#if`、`#ifdef`、`#line`、`#file` 等）。
- **區分大小寫**，關鍵字小寫。
- 每個模組必須以 `.version`（PTX 版本）開頭，接著 `.target`（目標架構）——見 [[CUDA-PTX-Ch11-Directives]]。

## 4.2 Comments
- 同 C/C++：`/* */`（不可巢狀）與 `//`；註解視為空白，不能出現在字元常數、字串或其他註解內。

## 4.3 Statements
- 敘述 = **指示詞（directive）** 或 **指令（instruction）**；以選用的 label 開頭、以分號結尾。

```ptx
        .reg     .b32 r1, r2;
        .global  .f32  array[N];

start:  mov.b32   r1, %tid.x;
        shl.b32   r1, r1, 2;          // 把 thread id 左移 2 bit
        ld.global.b32 r2, array[r1];  // thread[tid] 取得 array[tid]
        add.f32   r2, r2, 0.5;        // 加 1/2
```

### 4.3.1 Directive Statements
- 指示詞以 `.` 開頭（不會與使用者識別字衝突）。官方 Table 1 的指示詞：`.address_size .alias .align .branchtargets .callprototype .calltargets .common .const .entry .explicitcluster .extern .file .func .global .loc .local .maxclusterrank .maxnctapersm .maxnreg .maxntid .minnctapersm .noreturn .param .pragma .reg .reqnctapercluster .reqntid .section .shared .sreg .target .tex .version .visible .weak`。

### 4.3.2 Instruction Statements
- 指令 = opcode + 以逗號分隔的 0 個以上運算元 + 分號；運算元可為暫存器變數、常數運算式、位址運算式或 label。
- **目的運算元在前，來源在後**。
- 可有選用的 **guard predicate**：位於 label 後、opcode 前，寫作 `@p`，可取反 `@!p`。
- 所有指令關鍵字都是保留字（官方 Table 2），如 `abs add addc and atom bar bra call cvt div fma ld mad mov mul or ret selp setp shl shr st sub vote wmma wgmma xor …`（完整清單見 [[CUDA-PTX-Ch09-InstructionSet]]）。

## 4.4 Identifiers
- 規則：`[a-zA-Z][a-zA-Z0-9_$]*`，或 `[_$%][a-zA-Z0-9_$]+`。
- PTX 不規定最長長度，建議實作至少支援 1024 字元。
- 允許以 `%` 開頭（C/C++ 不允許），用來避免與編譯器產生的名稱衝突。預定義的 `%` 名稱：`%clock %clock64 %ctaid %envreg<32> %gridid %laneid %lanemask_{eq,le,lt,ge,gt} %nctaid %nsmid %ntid %nwarpid %pm0..%pm7 %smid %tid %warpid` 與常數 `WARP_SZ`。

## 4.5 Constants
### 4.5.1 Integer Constants
- 整數常數為 **64 位元**，型別為 `.s64` 或 `.u64`；用於指令／初始化時再依資料型別轉成適當大小。
- 可寫十進位、十六進位（`0x`）、八進位（`0`）、二進位（`0b`），尾碼 `U` 表示無號。
- 字面值預設有號（`.s64`），除非 `s64` 放不下或有 `U` 尾碼。`WARP_SZ` 目前所有架構皆為 **32**。

### 4.5.2 Floating-Point Constants
- 浮點常數以 **64 位元雙精度**表示，常數運算式以雙精度計算；沒有像 C 的尾碼字母。
- 另有**精確位元表示**：`0f` + 8 hex = 單精度；`0d` + 16 hex = 雙精度；這類單精度值不能用於常數運算式。
  ```ptx
  mov.f32  $f3, 0F3f800000;   // 1.0
  ```

### 4.5.3 Predicate Constants
- 整數常數可當述詞：0 = False，非 0 = True。

### 4.5.4 Constant Expressions
- 運算式由字面值、單元 `+ -`、四則運算、比較、三元 `?:`、括號組成；整數另可用 `! ~ % << >> & | ^ && ||`。**不支援整數與浮點的轉型**。
- 優先順序同 C（括號 > 單元 `+ - ! ~`、cast > `* / %` > `+ -` > `<< >>` > 比較 > `== !=` > `&` > `^` > `|` > `&&` > `||` > `?:`）。

### 4.5.5 Integer Constant Expression Evaluation
- 全以 64 位元計算，行為完全定義（含餘數與位移）。型別規則重點：
  - 單元 `+ -` 保持型別；`!` 結果為有號 0/1；`~` 以無號解讀且結果無號。
  - 若任一運算元無號，二元運算先做「一般算術轉換」成無號。
  - `%` 一律以**無號**解讀（與 C 不同）；位移的第二運算元當無號，結果型別同第一運算元；**有號右移為算術位移、無號為邏輯位移**。
  - `&& || == != < <= > >=` 結果為有號 0/1。
  - 可用 `(.s64)` `(.u64)` 轉型。三元運算子第一運算元須為整數，第二、三運算元同為整數或同為浮點。

### 4.5.6 Summary of Constant Expression Evaluation Rules
- 官方 Table 6 彙整各運算子的「運算元型別／解讀／結果型別」；原則同上述 4.5.5：浮點運算結果為 `.f64`，比較結果為 `.s64`，位元運算與位移依第一運算元型別。

---
上一章：[[CUDA-PTX-Ch03-PTXMachineModel]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch05-StateSpacesTypesVariables]]
