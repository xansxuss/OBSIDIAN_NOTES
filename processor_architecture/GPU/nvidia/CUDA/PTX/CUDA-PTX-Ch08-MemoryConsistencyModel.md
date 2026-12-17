---
title: PTX ISA Ch08 - Memory Consistency Model
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#memory-consistency-model
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 記憶體一致性模型（sm_70 以上）：scope、proxy、morally strong、release/acquire、各種順序關係與公理，含 litmus tests。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - memory-model
  - atomics
  - fence
  - consistency
---

# 第 8 章 Memory Consistency Model

> 官方章節：8. Memory Consistency Model（8.1 Scope and applicability、8.2 Memory operations〔8.2.1–8.2.6〕、8.3 State spaces、8.4 Operation types〔8.4.1 mmio〕、8.5 Scope、8.6 Proxies、8.7 Morally strong operations〔8.7.1、8.7.2〕、8.8 Release and Acquire Patterns、8.9 Ordering of memory operations〔8.9.1–8.9.7〕、8.10 Axioms〔8.10.1–8.10.6〕）
> 相關：[[CUDA-PTX-Ch09-InstructionSet]]（`ld`/`st`/`atom`/`red`/`fence`/`bar`/`mbarrier`）、[[CUDA-PTX-Ch03-PTXMachineModel]]

- 多執行緒執行時，各執行緒的記憶體操作副作用是以**部分、且不一定相同的順序**被其他執行緒看見。本模型以「公理」精確規定哪些矛盾**不被允許**。
- 沒有任何限制時，每個讀取可回傳「對同一位置某次寫入所提交的值」（含初始寫入）；模型就是縮小這個「候選寫入集合」。

## 8.1 Scope and applicability
- 適用任何 PTX ISA 版本、執行在 **sm_70 以上**的程式。**不適用 texture（含 `ld.global.nc`）與 surface 存取**。
- **8.1.1 system scope 的原子性限制**：與 host CPU 通訊時，某些 system scope 的 strong 操作在部分系統上**不一定能原子執行**（見 CUDA Atomicity Requirements）。

## 8.2 Memory operations
- 記憶體基本單位為 **byte**；每個狀態空間是連續 byte 序列，每個 byte 對能存取該狀態空間的所有執行緒有唯一位址。
- 每個記憶體指令指定位址運算元（虛擬位址）與資料型別；實體位址加上型別大小構成一個**記憶體位置（memory location）**。操作為讀、寫，或原子 read-modify-write。
- **8.2.1 Overlap**：一個位置的起始位址落在另一位置的 byte 範圍內即重疊；兩操作指定相同虛擬位址且位置重疊才算操作重疊；兩位置完全相同為**完全重疊**，否則**部分重疊**。
- **8.2.2 Aliases**：兩個不同的虛擬位址映射到同一記憶體位置 → 互為 alias。
- **8.2.3 Multimem Addresses**：指向多個裝置上不同記憶體位置的虛擬位址，**只有 `multimem.*` 操作有效**，其他操作的行為未定義。
- **8.2.4 向量型別**：模型只處理純量（最大 64 bit 且對齊）；向量操作被建模為一組純量操作，以**未指定順序**對元素執行。
- **8.2.5 Packed 型別**：視為對相鄰位置的兩個純量操作，順序未指定。
- **8.2.6 Initialization**：每個 byte 由程式啟動前的假想寫入 W0 初始化——若屬於有初始值的變數則寫該值，否則寫「未知但固定」的值。

## 8.3 State spaces
- 模型中的關係**與狀態空間無關**；因果順序（causality order）涵蓋所有狀態空間的所有操作。但某狀態空間內的操作副作用只能被**也能存取該空間**的操作直接觀察到，這進一步限制同步效果。

## 8.4 Operation types
| 類型 | 對應指令／操作 |
|------|----------------|
| atomic operation | `atom`、`red` |
| read operation | 所有 `ld` 與 `atom`（不含 `red`） |
| write operation | 所有 `st`，以及會寫入的原子操作 |
| memory operation | 讀或寫 |
| volatile operation | 帶 `.volatile` 的指令 |
| acquire operation | 帶 `.acquire` 或 `.acq_rel` 的記憶體操作 |
| release operation | 帶 `.release` 或 `.acq_rel` 的記憶體操作 |
| mmio operation | 帶 `.mmio` 的 `ld`／`st` |
| memory fence operation | `membar`、`fence.sc`、`fence.acq_rel` |
| proxy fence operation | `fence.proxy`、`membar.proxy` |
| strong operation | memory fence，或帶 `.relaxed/.acquire/.release/.acq_rel/.volatile/.mmio` 的記憶體操作 |
| weak operation | 帶 `.weak` 的 `ld`／`st` |
| synchronizing operation | barrier、fence、release、acquire 操作 |

### 8.4.1 mmio Operation
- 帶 `.mmio` 的記憶體操作，通常用於映射到 peer I/O 裝置控制暫存器的位置，也可用於執行緒通訊但**效能差**。語意由底層 I/O 裝置決定，從一致性模型看等同 **strong operation**。
- 若符合 CUDA atomicity 要求，另有實作特性：寫入一定執行且在該 scope 內**不被合併**；讀取一定執行，**不被轉送、預取、合併、也不命中任何快取**（某些實作可能連周邊位置一併載入，量為 32–128 bytes）。

## 8.5 Scope
每個 strong 操作必須指定 **scope**（可與它直接互動並建立關係的執行緒集合）：
| Scope | 說明 |
|-------|------|
| `.cta` | 與目前執行緒同一 CTA 的所有執行緒 |
| `.cluster` | 同一 cluster 的所有執行緒 |
| `.gpu` | 同一運算裝置上目前程式的所有執行緒（含 host 程式在同裝置啟動的其他 kernel grid） |
| `.sys` | 目前程式所有執行緒，含所有裝置上的 grid 以及 host 程式本身 |
- **warp 不是 scope**；CTA 是模型中最小可成為 scope 的執行緒集合。

## 8.6 Proxies
- **memory proxy** = 某種記憶體存取方法的抽象標籤；兩個操作用不同存取方法就是不同 proxy。一般記憶體操作用 **generic proxy**；texture、surface 等各自使用不同的存取方法。
- 跨 proxy 同步要用 **proxy fence**。虛擬 alias 雖也用 generic 方法，但使用不同虛擬位址的行為如同不同 proxy，所以也需要 proxy fence 才能建立順序。

## 8.7 Morally strong operations
兩操作互為 **morally strong** 需**同時**滿足：
1. 在 program order 上相關（同一執行緒），或各自是 strong 且各自指定的 scope 都涵蓋對方所在的執行緒。
2. 經由同一個 proxy 執行。
3. 若都是記憶體操作，則必須**完全重疊**。

模型的大部分公理都依賴 morally strong 操作間的關係。
- **8.7.1 Conflict and Data-races**：兩個重疊的記憶體操作至少一個是寫入 → **衝突**；衝突且在 causality order 上無關、又非 morally strong → **data race**。
- **8.7.2 Mixed-size Data-races 限制**：完全重疊的 race 為 uniform-size，部分重疊為 mixed-size。**含 mixed-size data race 的程式不適用本公理**；公理僅足以描述只有 uniform-size race 的程式。但無論有無 mixed-size race，對「scope 互相涵蓋的重疊原子操作 A1、A2」，**其 RMW 必定一方完整執行完才開始另一方**（原子性）。

## 8.8 Release and Acquire Patterns
- **Release pattern**（讓目前執行緒先前的操作對其他執行緒的某些操作可見）在位置 M 上有三種形式：
  1. M 上的 release 操作（例：`st.release [M];`、`atom.acq_rel [M];`、`mbarrier.arrive.release [M];`）
  2. M 上的 release 操作，接著 program order 上 M 的 strong write（例：`st.release [M]; st.relaxed [M];`）
  3. memory fence，接著 M 的 strong write（例：`fence; st.relaxed [M];`）
  - 同步效果只影響在該 pattern **第一條指令之前**的操作。
- **Acquire pattern**（讓其他執行緒的某些操作對目前執行緒之後的操作可見）：
  1. M 上的 acquire 操作（例：`ld.acquire [M];`、`atom.acq_rel [M];`、`mbarrier.test_wait.acquire [M];`）
  2. M 上的 strong read，接著 M 上的 acquire 操作（例：`ld.relaxed [M]; ld.acquire [M];`）
  3. M 上的 strong read，接著 memory fence（例：`ld.relaxed [M]; fence;`）
  - 同步效果只影響在該 pattern **最後一條指令之後**的操作。
- 兩種 pattern 的效果可藉 causality order 的傳遞性延伸到其他執行緒的操作。

## 8.9 Ordering of memory operations
三種關係：**program order**（單一執行緒的順序）、**causality order**（跨執行緒同步建立的順序）、**communication order**（寫入對其他操作的可見性）。模型規定這些順序之間哪些矛盾被禁止。

### 8.9.1 Program Order
- 對應「循序處理器執行該 PTX 原始碼的順序」；單一執行緒內是全序且遞移，不跨執行緒。
- **8.9.1.1 Asynchronous Operations**：`cp.async`、`cp.async.bulk`、`cp.reduce.async.bulk`、`wgmma.mma_async` 的各變體會產生**與執行緒非同步**的操作：它們排序在同一執行緒先前的指令之後（`wgmma.mma_async` 例外），但**不屬於該執行緒的 program order**。例如 `cp.async` 的載入／儲存彼此之間、以及與同執行緒後續指令之間都沒有順序（`cp.async.commit_group`、`cp.async.mbarrier.arrive` 為例外）。

### 8.9.2 Observation Order
- 把寫入 W 經由「可選的一串原子 RMW」關聯到讀取 R：若 R 與 W morally strong 且 R 讀到 W 的值，或存在原子操作 Z 使 W 先於 Z、Z 先於 R，則 W 在 observation order 上先於 R。

### 8.9.3 Fence-SC Order
- 執行期決定的**無環偏序**，關聯每一對 morally strong 的 `fence.sc`。

### 8.9.4 Memory synchronization
- `fence.sc` X 在 Fence-SC order 上先於 Y → X synchronizes with Y。
- 同一 barrier 上：`bar{.cta}.sync/.red/.arrive` 與 `bar{.cta}.sync/.red` 互相同步；`barrier.cluster.arrive` 與 `barrier.cluster.wait` 同步。
- release pattern X 與 acquire pattern Y 同步：X 中某寫入在 observation order 上先於 Y 中某讀取，且 X 的第一個操作與 Y 的最後一個操作 morally strong。
- **API 同步**（亦會建立 synchronizes）：同一 CUDA stream 中任務完成 → 下一個任務開始；event record 與對應 event wait；kernel 啟動 → 所有 thread 開始、所有 thread 結束 → kernel 結束；CUDA graph 的起迄與節點相依；enqueue 的 API 呼叫開始 → 該任務開始；`cudaStreamSynchronize` / `cudaEventSynchronize` 返回；查詢 handle 回傳 `cudaSuccess` 視同對應同步 API 返回。這些機制同時參與 proxy-preserved base causality order。

### 8.9.5 Causality Order
- **Base causality order**（遞移）：X 在 program order 先於 Y、或 X synchronizes with Y、或經由中間操作 Z 組合。
- **Proxy-preserved base causality order**：X 先於 Y 於 base causality order，且（同位址 generic proxy）或（同位址同 proxy 且同一 thread block）或（X、Y 互為 alias 且沿路徑有 alias proxy fence）。
- **Causality order** = proxy-preserved base causality order，加上「X 先於 Z（observation order）且 Z 先於 Y（proxy-preserved base causality order）」。

### 8.9.6 Coherence Order
- 執行期決定的**遞移偏序**，關聯重疊的寫入：morally strong 或在 causality order 相關的寫入才有關係；在 data race 中的兩寫入無關。coherence order 無法直接觀察，只能經由「限制讀取的候選寫入」間接觀察。

### 8.9.7 Communication Order
- 非遞移順序，關聯寫入與其他重疊操作：W 先於重疊的 R（R 讀到 W 寫的任一 byte）；W 先於 W'（W 在 coherence order 先於 W'）；R 先於重疊的 W（R 讀到的寫入在 coherence order 上先於 W）。W 在此順序先於 X 即「W 對 X 可見」。

## 8.10 Axioms
- **8.10.1 Coherence**：W 在 causality order 先於重疊的 W' → W 必須在 coherence order 先於 W'。
- **8.10.2 Fence-SC**：Fence-SC order 不能與 causality order 矛盾。
- **8.10.3 Atomicity**：
  - **Single-Copy Atomicity**：衝突的 morally strong 操作以單一副本原子性執行。
  - **RMW 原子性**：原子操作 A 與重疊且 morally strong 的寫入 W 之間，不能同時出現「A 讀到先於 W 的寫入」與「A 在 coherence order 中跟在 W 後面」。
  - Litmus 1：兩個 `atom.sys.inc.u32 [x]`（morally strong）→ 最終 `x == 2`。Litmus 2：一個 `atom.cta`、一個 `atom.gpu`（不同 CTA，非 morally strong）→ 原子性不保證，`x == 1 或 2`。
- **8.10.4 No Thin Air**：值不可「憑空出現」（推測成真的自我滿足循環）。Load Buffering（LB）：x=y=0，T1 讀 x 寫 y、T2 讀 y 寫 x → 最終必為 x==0 且 y==0。
- **8.10.5 Sequential Consistency Per Location**：同一位置上兩兩 morally strong 的操作，communication order 不能與 program order 形成環。CoRR：T1 寫 x=1，T2 連續讀兩次 x（皆 relaxed.sys）→ 若第一次讀到 1，第二次也必為 1。
- **8.10.6 Causality**：communication order 不能與 causality order 矛盾（R 在 causality order 先於 W，則 R 不能讀 W；W 先於 R 時，R 不能讀 coherence 上早於 W 的寫入）。
  - **Message Passing（MP）**：T1：`st data=1; fence.sys; st.relaxed.sys flag=1`；T2：`ld.relaxed.sys flag; fence.sys; ld data` → 若讀到 flag==1 則 data 必為 1（release pattern「F1;W2」與 acquire pattern「R1;F2」同步）。
  - **CoWR**：alias 位址間需要 `fence.proxy.alias` 才能建立順序。
  - **Store Buffering（SB）**：兩執行緒各「寫自己的變數 → `fence.sc.sys` → 讀對方變數」→ 結果不會同時 r0==0 且 r1==0（`%r0 == 1 OR %r1 == 1`）。

```ptx
// Message Passing 範例（發佈 data，flag 為旗標）
// T1
st.global.u32          [data], 1;
fence.sys;                         // release pattern 的一部分
st.global.relaxed.sys.u32 [flag], 1;
// T2
ld.global.relaxed.sys.u32 %r0, [flag];
fence.sys;                         // acquire pattern 的一部分
ld.global.u32          %r1, [data];   // 若 %r0 == 1，則 %r1 必為 1
```

---
上一章：[[CUDA-PTX-Ch07-AbstractingTheABI]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch09-InstructionSet]]
