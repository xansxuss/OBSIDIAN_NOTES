---
title: PTX ISA Ch09 - Instruction Set
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instruction-set
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 指令集總覽：指令格式、述詞執行、比較運算子、型別規則、執行緒分歧與 9.7 各類指令的入口。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - instruction-set
  - predicate
---

# 第 9 章 Instruction Set

> 官方章節：9. Instruction Set（9.1 Format and Semantics、9.2 PTX Instructions、9.3 Predicated Execution〔9.3.1 Comparisons、9.3.2 Manipulating Predicates〕、9.4 Type Information〔9.4.1〕、9.5 Divergence of Threads、9.6 Semantics〔9.6.1〕、9.7 Instructions）
> 相關：[[CUDA-PTX-Ch06-InstructionOperands]]、[[CUDA-PTX-Ch08-MemoryConsistencyModel]]、[[CUDA-PTX-Ch10-SpecialRegisters]]

## 9.1 指令描述格式
- 每條指令的官方頁面依序為：**Syntax → Description → Semantics → PTX ISA Notes → Target ISA Notes → Examples**。
- 語意以 C 語言描述，C 不夠用時才用文字補充。

## 9.2 指令的一般形式
- 一條指令有 0～4 個運算元，前面可加**守衛述詞**（guard predicate）`@p`：

```ptx
@p   opcode;
@p   opcode a;
@p   opcode d, a;
@p   opcode d, a, b;
@p   opcode d, a, b, c;
```
- `d` 為目的運算元，`a`、`b`、`c` 為來源運算元。
- `setp` 會寫入**兩個**目的暫存器，以 `|` 分隔：

```ptx
setp.lt.s32  p|q, a, b;  // p = (a < b); q = !(a < b);
```
- 目的運算元可省略時，可用底線 `_`（bit bucket，位元垃圾桶）代替，表示丟棄結果。

## 9.3 述詞執行（Predicated Execution）
- 述詞暫存器是虛擬暫存器，型別為 `.pred`：`.reg .pred p, q, r;`
- 任何指令都能加 `@{!}p` 前綴；述詞為 False 時該指令不執行（不產生副作用）。
- 述詞通常由 `setp` 比較產生。對照 C：

```c
if (i < n)
    j = j + 1;
```
```ptx
      setp.lt.s32  p, i, n;    // p = (i < n)
@p    add.s32      j, j, 1;    // 若 i < n 則 j += 1
```
- 若要做真正的條件分支（或條件呼叫），將述詞掛在 `bra`／`call` 上：

```ptx
      setp.lt.s32  p, i, n;    // 比較 i 與 n
@!p   bra  L1;                 // 為 False 則跳過
      add.s32      j, j, 1;
L1:     ...
```
- 短分支以述詞執行通常比真分支快（不產生分歧），長區塊則相反。

### 9.3.1 比較運算子
**整數與位元大小（Table 21）**

| 意義 | 有號 | 無號 | 位元大小 |
|------|------|------|----------|
| a == b | `eq` | `eq` | `eq` |
| a != b | `ne` | `ne` | `ne` |
| a < b | `lt` | `lo` | n/a |
| a <= b | `le` | `ls` | n/a |
| a > b | `gt` | `hi` | n/a |
| a >= b | `ge` | `hs` | n/a |

- 無號用 `lo`（lower）、`ls`（lower-or-same）、`hi`（higher）、`hs`（higher-or-same）；位元大小型別只能比較相等／不等。

**浮點：有序（Table 22）**——任一運算元為 NaN 則結果為 False。

| 運算子 | 意義 |
|--------|------|
| `eq` `ne` `lt` `le` `gt` `ge` | 比較成立**且**兩者皆非 NaN |

**浮點：無序（Table 23）**——任一運算元為 NaN 則結果為 True。

| 運算子 | 意義 |
|--------|------|
| `equ` `neu` `ltu` `leu` `gtu` `geu` | 比較成立**或** isNaN(a) **或** isNaN(b) |

**NaN 測試（Table 24）**

| 運算子 | 意義 |
|--------|------|
| `num` | `!isNaN(a) && !isNaN(b)` |
| `nan` | `isNaN(a) \|\| isNaN(b)` |

### 9.3.2 述詞的操作
- 述詞可用 `and`、`or`、`xor`、`not`、`mov` 運算。
- **述詞與整數之間沒有直接轉換**，也不能直接 load／store 述詞暫存器；需用 `setp`（整數→述詞）與 `selp`（述詞→整數）：

```ptx
selp.u32 %r1,1,0,%p;    // 述詞轉 32 位元整數
```
- 相關：[[CUDA-PTX-Ch09-7-05-ComparisonSelection]]

## 9.4 指令與運算元的型別資訊
- 有型別的指令必須帶**型別大小後綴**，例如：

```ptx
.reg .u16 d, a, b;
add.u16 d, a, b;    // 16 位元無號加法
```
- 需要多個型別後綴的指令（如 `cvt`），後綴順序與運算元順序相同（先目的、後來源）：

```ptx
.reg .u16 a;
.reg .f32 d;
cvt.f32.u16 d, a;   // 16 位元無號 → 32 位元浮點
```
- **運算元型別與指令型別的相容規則**
  - 位元大小型別（`.bX`）與任何同大小型別相容。
  - 有號與無號整數只要大小相同即相容，運算元會被**默默轉型**為指令型別。
  - 浮點型別必須大小完全一致。

**Table 25：相容性**

| 指令型別＼運算元型別 | `.bX` | `.sX` | `.uX` | `.fX` |
|------|------|------|------|------|
| `.bX` | okay | okay | okay | okay |
| `.sX` | okay | okay | okay | invalid |
| `.uX` | okay | okay | okay | invalid |
| `.fX` | okay | invalid | invalid | okay |

- 注意：部分運算元的型別與指令型別無關，例如移位量一律為 `.u32`：

```ptx
// 64 位元算術右移；移位量 b 為 .u32
    shr.s64 d,a,b;
```

### 9.4.1 運算元寬度超過指令型別
- `ld`、`st`、`cvt` 允許資料運算元**比指令型別寬**，方便用一般寬度的暫存器存放 8／16 位元資料。
- **來源**較寬：資料被截斷（chop）到指令型別大小（Table 26）。
- **目的**較寬：依指令型別擴展至暫存器大小——有號整數指令做符號擴展（sext），其他做零擴展（zext）（Table 27）。
- 某些組合對特定指令仍無效，例如 `cvt` 不支援 `.bX` 指令型別。

## 9.5 控制結構中的執行緒分歧
- CTA 內的執行緒一起執行，直到遇到條件式控制結構（條件分支、條件呼叫、條件返回）；若走向不同路徑即**分歧**（divergent）。
- 分歧會降低效能，應盡快讓執行緒**重新匯合**（re-converge）。
- 所有控制結構預設都視為分歧點，除非指令標示為 **uniform**（後綴 `.uni`）——表示編譯器／程式設計者保證所有執行緒走同一路徑。
- 見 [[CUDA-PTX-Ch09-7-11-ControlFlow]]。

## 9.6 語意
- 以盡量簡單的 C 語言描述所有情況下的結果。

### 9.6.1 16 位元程式碼的機器相關語意
- GPU 可能是 16 位元或 32 位元資料路徑；32 位元路徑上 16 位元暫存器對應到 32 位元實體暫存器，16 位元運算會被提升為 32 位元，造成與 16 位元路徑**結果不同**。
- PTX 選擇不為此付出效能代價，因此 16 位元指令的語意是**機器相關**的。
- 若要可攜行為，需在適當位置自行加入明確的轉換（如 `cvt`）。

## 9.7 指令分類
所有 PTX 指令都可加述詞；各分類頁省略守衛述詞語法。

| 官方章節 | 筆記 | 指令數 |
|----------|------|--------|
| 9.7.1 | [[CUDA-PTX-Ch09-7-01-IntegerArithmetic\|整數算術]] | 24 |
| 9.7.2 | [[CUDA-PTX-Ch09-7-02-ExtendedPrecisionInteger\|擴充精度整數算術]] | 6 |
| 9.7.3 | [[CUDA-PTX-Ch09-7-03-FloatingPoint\|浮點運算]] | 22 |
| 9.7.4 | [[CUDA-PTX-Ch09-7-04-HalfPrecisionFP\|半精度浮點]] | 10 |
| 9.7.5 | [[CUDA-PTX-Ch09-7-05-ComparisonSelection\|比較與選擇]] | 4 |
| 9.7.6 | [[CUDA-PTX-Ch09-7-06-HalfPrecisionComparison\|半精度比較]] | 2 |
| 9.7.7 | [[CUDA-PTX-Ch09-7-07-LogicShift\|邏輯與位移]] | 9 |
| 9.7.8 | [[CUDA-PTX-Ch09-7-08-DataMovementConversion\|資料搬移與轉換]] | 33 |
| 9.7.9 | [[CUDA-PTX-Ch09-7-09-Texture\|Texture 指令]] | 4 |
| 9.7.10 | [[CUDA-PTX-Ch09-7-10-Surface\|Surface 指令]] | 4 |
| 9.7.11 | [[CUDA-PTX-Ch09-7-11-ControlFlow\|控制流程]] | 7 |
| 9.7.12 | [[CUDA-PTX-Ch09-7-12-ParallelSyncComm\|平行同步與通訊]] | 24 |
| 9.7.13 | [[CUDA-PTX-Ch09-7-13-WarpMMA\|Warp 層級矩陣乘加]] | 8 |
| 9.7.14 | [[CUDA-PTX-Ch09-7-14-WarpgroupMMA\|非同步 Warpgroup 層級矩陣乘加]] | 5 |
| 9.7.15 | [[CUDA-PTX-Ch09-7-15-StackManipulation\|堆疊操作]] | 3 |
| 9.7.16 | [[CUDA-PTX-Ch09-7-16-Video\|視訊指令]] | 8 |
| 9.7.17 | [[CUDA-PTX-Ch09-7-17-Miscellaneous\|其他指令]] | 5 |


## 英文／日本語小提醒
- predicate：述詞（中）／ プレディケート（日）。
- diverge / divergence：分歧（英）／ ダイバージェンス。
- re-converge：重新匯合。


---
上一章：[[CUDA-PTX-Ch08-MemoryConsistencyModel]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch10-SpecialRegisters]]
