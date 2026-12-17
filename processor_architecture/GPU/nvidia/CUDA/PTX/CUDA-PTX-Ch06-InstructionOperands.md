---
title: PTX ISA Ch06 - Instruction Operands
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instruction-operands
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 指令運算元：型別相容、位址運算元（含 generic addressing）、陣列／向量運算元、型別轉換與捨入修飾詞、運算元成本。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - operands
  - cvt
  - addressing
---

# 第 6 章 Instruction Operands

> 官方章節：6. Instruction Operands（6.1 Operand Type Information、6.2 Source Operands、6.3 Destination Operands、6.4 Using Addresses, Arrays, and Vectors〔6.4.1 Addresses as Operands〔6.4.1.1 Generic Addressing〕、6.4.2 Arrays、6.4.3 Vectors、6.4.4 Labels and Function Names〕、6.5 Type Conversion〔6.5.1 Scalar Conversions、6.5.2 Rounding Modifiers〕、6.6 Operand Costs）
> 相關：[[CUDA-PTX-Ch05-StateSpacesTypesVariables]]、[[CUDA-PTX-Ch09-InstructionSet]]

## 6.1 Operand Type Information
- 所有運算元型別由宣告得知，必須與「指令範本＋指令型別」相容；**不做自動型別轉換**。
- 位元大小型別與同大小的任何型別相容；同大小的整數型別彼此相容。與指令型別不同但相容的運算元會被**靜默轉型**成指令型別。

## 6.2 Source Operands
- 來源運算元在指令說明中記作 `a`、`b`、`c`。PTX 是 **load-store 機器**：ALU 指令的運算元都必須是 `.reg` 變數；多數運算要求運算元大小一致。
- `cvt` 可處理幾乎任意型別／大小互轉；`ld`／`st` 在可定址狀態空間與暫存器間搬資料；`mov` 在暫存器間複製。
- 多數指令有選用的述詞 guard；少數指令有額外的述詞來源運算元，記作 `p, q, r, s`。

## 6.3 Destination Operands
- 單一結果存到 `d`，為 `.reg` 的純量或向量變數。

## 6.4 Using Addresses, Arrays, and Vectors
### 6.4.1 Addresses as Operands
記憶體指令的位址運算元形式：
| 形式 | 說明 |
|------|------|
| `[var]` | 可定址變數名稱 |
| `[reg]` | 整數或位元型別暫存器，內容為 byte 位址 |
| `[reg+immOff]` | 暫存器 + 常數 byte 偏移（有號 32-bit） |
| `[var+immOff]` | 變數位址 + 常數偏移 |
| `[immAddr]` | 立即絕對位址（無號 32-bit） |
| `var[immOff]` | 陣列元素 |

- **存取大小**＝指令存取的總 byte 數（`ld.v4.b32` = 16 bytes；`atom.f16x2` = 4 bytes）。位址必須**自然對齊**到存取大小的倍數，否則行為未定義（可能默默遮掉低位元、或產生錯誤）。
- 位址寬度 32 或 64 bit，**不支援 128-bit 位址**；必要時補零擴展，若暫存器比該狀態空間位址寬則截斷。位址運算用整數指令，**全部以 byte 為單位，沒有 C 風格的指標算術**。
```ptx
.shared .u16 x;   .reg .u16 r0;
.global .v4 .f32 V;  .reg .v4 .f32 W;
.const  .s32 tbl[256];  .reg .b32 p;  .reg .s32 q;

ld.shared.u16    r0, [x];
ld.global.v4.f32 W,  [V];
ld.const.s32     q,  [tbl+12];
mov.u32          p,  tbl;      // 取得 tbl 的位址
```
#### 6.4.1.1 Generic Addressing
- 記憶體指令若**未指定狀態空間**就用 generic 定址。`.const`、`.param`（kernel 參數）、`.local`、`.shared` 被建模成 generic 位址空間中的「視窗」，每個視窗有基底與大小（= 該狀態空間大小）。
- generic 位址除非落在 const/local/shared 視窗內，否則對應 **global**；`.param` 視窗包含在 `.global` 視窗內。視窗內的 generic 位址減去視窗基底即得底層狀態空間的位址。（轉換用 `cvta`，見 [[CUDA-PTX-Ch09-InstructionSet]]）

### 6.4.2 Arrays as Operands
- 陣列識別字是其所在空間中的位址常數，大小為編譯期常數。可用自算 byte 位址，或 `a[expr]`，方括號內為整數常數、暫存器、或「暫存器 + 常數偏移」。
```ptx
ld.global.u32  s, a[0];
ld.global.u32  s, a[N-1];
mov.u32        s, a[1];   // 把 a[1] 的位址移入 s
```

### 6.4.3 Vectors as Operands
- 只有少數指令支援向量運算元：`mov`、`ld`、`st`、`atom`、`red`、`tex`；向量也可當函式引數。
- 元素以 `.x .y .z .w` 或 `.r .g .b .a` 後綴取出；用大括號列表做樣式比對拆開向量：
```ptx
.reg .v4 .f32 V;   .reg .f32 a, b, c, d;
mov.v4.f32 {a,b,c,d}, V;          // a=V.x=V.r, b=V.y=V.g, c=V.z=V.b, d=V.w=V.a
ld.global.v4.f32  {a,b,c,d}, [addr+16];
ld.global.v2.u32  V2, [addr+8];
```
- 向量 load/store 可實作更寬的存取以改善記憶體效能。

### 6.4.4 Labels and Function Names as Operands
- label 只能用在 `bra`／`brx.idx`，函式名稱只能用在 `call`。函式名稱可用在 `mov` 取得函式位址（間接呼叫）。PTX 3.1 起 `mov` 可取 kernel 函式位址，傳給從 GPU 啟動 kernel 的系統呼叫（CUDA Dynamic Parallelism）。

## 6.5 Type Conversion
- 所有算術、邏輯、資料搬移指令的運算元必須**型別與大小相同**，除非「改變大小／型別」是指令定義的一部分；不同者要先轉換。

### 6.5.1 Scalar Conversions（`cvt` 規則，官方 Table 15）
| 來源＼目的 | 窄化 | 同寬 | 擴寬 | 轉浮點 |
|-----------|------|------|------|--------|
| 有號整數 | chop（只保留低位元） | – | sext（符號擴展） | s2f |
| 無號整數 | chop | – | zext（零擴展） | u2f |
| 浮點 → 整數 | f2s（有號）／f2u（無號） | | | |
| 浮點 ↔ 浮點 | f2f | | | |
- 註：若目的暫存器比目的格式寬，**先 chop 再依目的格式擴展**（例：`cvt.s16.u32` 目的為 32-bit 暫存器，先截成 16-bit 再符號擴展到 32-bit）。
- 轉成浮點時超出範圍者以浮點最大值表示（`f32`／`f64` 為 IEEE 754 Inf，`f16` 約 131,000）。例：`cvt.s32.u16` 把 u16 零擴展成 s32。

### 6.5.2 Rounding Modifiers
| 浮點捨入 | 說明 |
|----------|------|
| `.rn` | 尾數 LSB 捨入到最近偶數 |
| `.rna` | 捨入到最近，平手時遠離 0 |
| `.rz` | 向 0 捨入 |
| `.rm` | 向負無限大捨入 |
| `.rp` | 向正無限大捨入 |

| 整數捨入 | 說明 |
|----------|------|
| `.rni` | 捨入到最近整數，平手取偶數 |
| `.rzi` | 向 0 方向 |
| `.rmi` | 向負無限大方向 |
| `.rpi` | 向正無限大方向 |

## 6.6 Operand Costs
- 不同狀態空間的運算元影響速度；暫存器最快、global 最慢。延遲可由多執行緒（發出記憶體操作後切換到別的 warp）等方式隱藏。

| 空間 | 時間（clocks） | 備註 |
|------|----------------|------|
| Register | 0 | |
| Shared | 0 | |
| Constant | 0 | 攤銷成本低，第一次存取高 |
| Local | > 100 | |
| Parameter | 0 | |
| Immediate | 0 | |
| Global | > 100 | |
| Texture | > 100 | |
| Surface | > 100 | |

---
上一章：[[CUDA-PTX-Ch05-StateSpacesTypesVariables]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch07-AbstractingTheABI]]
