---
title: 效能監控單元（PMU）與硬體效能計數器（PMC）
source: ""
author: ""
published: ""
created: 2026-12-16
description: 說明 CPU 內建 PMU 與 PMC 的硬體組成、事件分類、計數與取樣模式、存取權限、常用衍生指標與 perf 指令，並列出常見陷阱
categorization: 處理器架構 / CPU 效能分析
tags:
  - PMU
  - PMC
  - 效能分析
  - perf
  - 微架構
  - CPU
---

# 效能監控單元（PMU）與硬體效能計數器（PMC）

## 心智圖

```mermaid
mindmap
  root((PMU 與 PMC))
    定義
      PMU 內建監控單元
      PMC 計數暫存器
      硬體層級 幾乎零開銷
    硬體組成
      事件選擇暫存器
      通用計數器
      固定功能計數器
      全域控制暫存器
      AMD PerfEvtSel PerfCtr
    事件分類
      週期 cycles
      指令 instructions retired
      快取 hit miss
      TLB miss
      分支 misses
      停頓 stall
      遠端 NUMA 存取
    計數模式
      Counting 累計差值
      Sampling 溢位中斷 PMI
      Skid 偏移
      PEBS 精確取樣
      IBS AMD 取樣
      Multiplexing 時間輪轉估計
    存取方式
      rdmsr wrmsr
      RDPMC 使用者態
      perf_event_open
      perf_event_paranoid
      虛擬機器 vPMU
    衍生指標
      IPC CPI
      快取未命中率
      MPKI
      分支未命中率
      Top-Down TMA
    常見陷阱
      計數器不足
      SMT 干擾
      頻率變動
      推測執行
      事件不可移植
      只能看到次數
```

## 1. 定義

- **PMU（Performance Monitoring Unit）**：CPU 內建的一組硬體單元，負責偵測並記錄微架構事件，例如指令執行、快取命中與未命中、分支預測錯誤、TLB 未命中等。
- **PMC（Performance Monitoring Counter）**：PMU 裡的計數暫存器。每個計數器可設定監控一種事件，事件發生時硬體自動累加。

PMC 的優點是硬體層級、精確，而且幾乎沒有額外開銷。限制是數量有限、事件定義依 CPU 型號而異，而且只能告訴你「發生了多少次」，不直接說明「為什麼慢」。

## 2. 硬體組成

以 Intel 為例：

| 組件 | 作用 |
|---|---|
| 事件選擇暫存器（IA32_PERFEVTSELx） | 指定事件代碼（event code）與 unit mask（umask），以及 USR/OS 計數範圍、edge 偵測、EN 啟用、INT 溢位中斷等控制位元 |
| 通用計數器（IA32_PMCx） | 可任意設定監控事件，寬度通常為 40 到 48 bit，溢位時可觸發 PMI（Performance Monitoring Interrupt） |
| 固定功能計數器（IA32_FIXED_CTRx） | 固定監控特定事件，不佔用通用計數器，常見有 instructions retired、unhalted core cycles、unhalted reference cycles |
| 全域控制（IA32_PERF_GLOBAL_CTRL / STATUS / OVF_CTRL） | 統一啟用、停用與查詢溢位狀態 |

AMD 的對應暫存器是 `PerfEvtSeln`（控制）與 `PerfCtrn`（計數），位於 AMD64 MSR 區段。通用計數器數量依世代與 SMT 狀態而變，以官方文件為準。

## 3. 事件分類

事件名稱與編碼不跨架構通用，必須查對應 CPU 的手冊。

- **週期**：cycles、ref-cycles。
- **指令**：instructions retired、uops。
- **快取**：L1D、L1I、L2、LLC 的 load/store hit 與 miss。
- **TLB**：dTLB load miss、iTLB miss、page walk cycles。
- **分支**：branches、branch-misses。
- **停頓**：frontend stall、backend stall、資源停頓。
- **記憶體與 NUMA**：遠端 DRAM 存取。
- **帶精確語意的事件**：例如 Intel 的 `mem_load_retired.l3_miss`。

Intel 的定義在 SDM 第 3B 卷的效能監控相關章節，AMD 則在 PPR 或 BKDG 中。兩者都以當前 CPU 型號的文件為準。

## 4. 計數模式

### 4.1 計數模式（Counting）

設定計數器後讓它累計，讀取前後兩次的差值即為該區段發生的事件數。`perf stat` 使用的就是這種模式。

### 4.2 取樣模式（Sampling）

設定週期 P，計數器每累計 P 次事件就溢位，觸發 PMI 中斷。中斷處理程式記錄當下的指令位址（IP）與堆疊等資訊。`perf record` 採用這種模式，也是熱點分析的基礎。

- **Skid（偏移）**：從溢位到中斷真正處理之間有延遲，記錄到的 IP 可能落在事件發生位置之後幾條指令上，造成熱點歸因偏差。
- **PEBS（Intel Precise Event-Based Sampling）**：由硬體把事件發生時的狀態直接寫入記錄緩衝區，IP 精確度高，偏移很小。
- **IBS（AMD Instruction-Based Sampling）**：以指令為單位取樣，提供類似的精確歸因能力。

### 4.3 多工與估計（Multiplexing）

事件數超過可用計數器時，Linux perf 會以時間輪流切換事件，並用下列公式估計真實值：

$$
\text{estimated} = \text{count} \times \frac{\text{time\_enabled}}{\text{time\_running}}
$$

輪流切換會增加估計誤差，因此事件數應盡量控制在計數器數量之內。

## 5. 存取方式與權限

- **核心態**：用 `rdmsr` / `wrmsr` 直接讀寫 MSR，驅動程式與 perf 子系統使用這種方式。
- **使用者態**：`RDPMC` 指令可在使用者空間快速讀取計數器，但受 `CR4.PCE` 控制，預設通常不開放。
- **Linux perf_event_open(2)**：統一的系統呼叫介面，`perf` 工具、PAPI、likwid 等都建立在它之上。
- **權限**：由 `/proc/sys/kernel/perf_event_paranoid` 控制，數值越高限制越嚴。能否量測核心事件還取決於 `CAP_PERFMON`。
- **虛擬機器**：需要 hypervisor 提供 vPMU，否則 guest 可能看不到計數器，或只能讀到受限的事件。

常見工具：Linux `perf`、Intel VTune、AMD uProf、likwid、PAPI。GPU 端則有 Nsight Compute 與 CUPTI。

## 6. 常用衍生指標

- **IPC（Instructions Per Cycle）** = instructions ÷ cycles。數值越高，流水線利用率越好。CPI 是它的倒數。
- **快取未命中率** = misses ÷ accesses。
- **MPKI（Misses Per Kilo Instructions）** = misses ÷ (instructions ÷ 1000)。與執行時間的相關性通常比未命中率穩定。
- **分支未命中率** = branch-misses ÷ branches。
- **Top-Down Microarchitecture Analysis（TMA）**：以 slots = 流水線寬度 × cycles 為分母，把時間拆成 Retiring、Bad Speculation、Frontend Bound、Backend Bound 四類，是判讀瓶頸的標準方法。

## 7. 常用指令

```bash
# 基本計數：週期、指令、快取與分支未命中
perf stat -e cycles,instructions,cache-misses,branch-misses ./a.out

# 詳細模式：包含更多快取與 TLB 資訊
perf stat -d ./a.out

# 取樣：每 100 萬個 cycles 記錄一次，再檢視熱點
perf record -e cycles -c 1000000 ./a.out
perf report

# 查詢本機支援的事件
perf list
```

## 8. 常見陷阱

- **計數器不足**：事件太多造成多工，估計值誤差變大。
- **SMT 干擾**：同一實體核心上的兩個邏輯執行緒共用資源，計數器數字可能混入另一條執行緒的行為。
- **頻率變動**：Turbo 或省電造成 cycles 與牆上時間不成比例。比較時應固定頻率，或改看 ref-cycles。
- **推測執行**：executed 與 retired 不同，只看 executed 會高估工作量。
- **取樣偏差**：沒有 PEBS 或 IBS 時，熱點可能歸到錯誤的指令。
- **事件不可移植**：同一事件名稱在不同 CPU 型號上語意可能不同，跨平台比較前要先查手冊。
- **只能看到次數**：計數器告訴你事件數量，判斷根因仍需搭配程式碼與 TMA 分析。

## 相關

- [[page_fault_進階與perf實測]]：用 perf 實測 page fault 的紀錄，可對照本文的計數與取樣用法。
- `processor_architecture/GPU/nvidia/CUDA/Nsight_Compute_在_Linux_預設下需要開啟_GPU_硬體效能計數器的權限.md`：GPU 端的硬體計數器與權限問題。
