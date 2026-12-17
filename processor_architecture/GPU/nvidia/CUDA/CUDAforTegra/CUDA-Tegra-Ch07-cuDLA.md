---
title: CUDA for Tegra Ch07 - cuDLA
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-for-tegra-appnote/index.html#cudla
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: cuDLA：以 CUDA 串流程式模型整合 DLA（深度學習加速器），含裝置／記憶體／同步模型、NvMediaDla 遷移與已知問題。
categorization: processor_architecture/GPU/nvidia/CUDA/CUDAforTegra
tags:
  - CUDA
  - cuDLA
  - DLA
  - Jetson
  - Tegra
  - NvSciSync
  - nvidia
---

# 第 7 章 cuDLA

> 官方章節：7. cuDLA（7.1 Developer Guide〔7.1.1 Device Model、7.1.2 Loading and Querying Modules、7.1.3 Memory Model、7.1.4 Task Execution and Synchronization Model、7.1.5 Error Reporting Model〕、7.2 Migrating from NvMediaDla to cuDLA、7.3 Profiling a cuDLA App、7.4 cuDLA Release Notes）
> 相關：[[CUDA-Tegra-Ch05-EGLInteroperability]]、[[CUDA-Tegra-Ch04-PortingConsiderations]]

## 7 概述
- **DLA（Deep Learning Accelerator）** 是 Tegra SoC 上的固定功能推論加速器，每瓦效能高，可原生執行許多網路層。
- 程式流程分**離線／線上**兩步：離線由 DLA compiler 把網路編成 **loadable**；線上由 DLA 硬體執行。傳統軟體堆疊為 NvMediaDla 與 DLA runtime/KMD。
- 想同時用 GPU 與 DLA 時，傳統做法要靠 EGLStream／NvSci 共享緩衝與同步，步驟多、排程調整空間小。
- **cuDLA 是 CUDA 程式模型的延伸**：可用 **stream、graph 等 CUDA 概念提交 DLA 任務**，共享緩衝與 GPU↔DLA 同步由 cuDLA 透明處理。

## 7.1 Developer Guide
cuDLA 與 CUDA 並用，所以「選了哪個 GPU」「目前 active context 及其生命週期」都會影響 cuDLA API 的行為。兩種執行模式：
- **Hybrid 模式**：DLA 與 CUDA GPU 結合（`CUDLA_CUDA_DLA`）。
- **Standalone 模式**：不與 GPU 耦合（`CUDLA_STANDALONE`），沒有 CUDA 互動。各 API 支援哪種模式以 API 規格為準。

### 7.1.1 Device Model
- 先用 `cudlaCreateDevice()` 建立 cuDLA 裝置 handle：把選定的 DLA 硬體實例與 CUDA 目前選取的 GPU 配成一個**邏輯實例**。
- **cuDLA 目前只支援 Tegra 的 iGPU**；目前 GPU 是 dGPU 會造成建立失敗。
- 可建立任意多個邏輯實例（視系統資源）。

```c
cudlaDevHandle devHandle;
cudlaStatus ret;
ret = cudlaCreateDevice(0 /* DLA 0 */, &devHandle, CUDLA_CUDA_DLA);  // hybrid
```

### 7.1.2 Loading and Querying Modules
- 提交任務前，裝置 handle 需要關聯一個 **loadable**（通常離線用 **TensorRT** 產生，內含輸入輸出 tensor 數量與中繼資料）。
- 流程：`cudlaModuleLoadFromMemory()` 載入 → `cudlaModuleGetAttributes()` 以 `CUDLA_NUM_INPUT_TENSORS` / `CUDLA_NUM_OUTPUT_TENSORS` 取得數量 → 配置 `cudlaModuleTensorDescriptor` 陣列 → 以 `CUDLA_INPUT_TENSOR_DESCRIPTORS` / `CUDLA_OUTPUT_TENSOR_DESCRIPTORS` 取得描述子。
- 應用依 tensor descriptor 設定資料緩衝的大小與格式。

### 7.1.3 Memory Model
- GPU 與 DLA 各有 MMU：**GMMU** 轉換 GPU 虛擬位址，**SMMU** 轉換 DLA 虛擬位址。
- **Hybrid**：CUDA 指標要先向 DLA **註冊**（`cudlaMemRegister()`，在 SMMU 建立項目並回傳 DLA 用的位址），之後提交任務用註冊後的位址。
- **Standalone**：沒有 CUDA，緩衝需來自 CUDA 以外；在 Tegra 上用 `cudlaImportExternalMemory()` 註冊 **NvSciBuf** 配置（`cudlaExternalMemoryHandleDesc` 的 `extBufObject`、`size`）。

```c
// hybrid：註冊 CUDA 配置的緩衝
cudaMalloc(&inputBufferGPU, size);
uint64_t* regPtr = NULL;
cudlaMemRegister(devHandle, (uint64_t*)inputBufferGPU, size, &regPtr, 0);
```

### 7.1.4 Task Execution and Synchronization Model
#### 7.1.4.1 Task Execution
- 提交 DLA 任務類似送 CUDA kernel；cuDLA 原生支援 CUDA stream：stream 中的 DLA 任務會在前面任務完成後才執行，GPU 與 DLA 任務可交錯在同一或多個 stream，`cudlaSubmitTask()` 處理記憶體與執行相依性。
- 輸入輸出 tensor 用**已註冊的位址**；`cudlaSubmitTask()` 保證先前操作對底層記憶體的結果對 DLA 可見。可預先註冊所有指標再重複使用。
- **Standalone** 模式 `stream` 參數必須為 **NULL**，任務依 **FIFO** 順序執行。

```c
cudaMemcpyAsync(inputBufferGPU, inputBuffer, inSize, cudaMemcpyHostToDevice, stream);
cudaMemsetAsync(outputBufferGPU, 0, outSize, stream);
cudlaTask task = {0};
task.moduleHandle = moduleHandle;
task.inputTensor = &inputBufferRegisteredPtr;   task.numInputTensors = 1;
task.outputTensor = &outputBufferRegisteredPtr; task.numOutputTensors = 1;
cudlaSubmitTask(devHandle, &task, 1, stream, 0);          // 放進 stream
cudaMemcpyAsync(outputBuffer, outputBufferGPU, outSize, cudaMemcpyDeviceToHost, stream);
```
- **多執行緒提交（7.1.4.1.1）**：若確定該 device handle 只在單一執行緒提交，且與其他 handle 在應用層沒有共享資料，可指定 `CUDLA_SUBMIT_SKIP_LOCK_ACQUIRE` 以最佳化提交路徑、縮短提交時間。

#### 7.1.4.2 Synchronization
- **Hybrid**：DLA 任務在 CUDA stream 裡，等 stream 完成即可；Event／Stream／Device 同步機制全部適用。
- **Standalone**：`cudlaTask` 可指定 **wait events** 與 **signal events**；任務等所有 wait events 都 signaled 才開始，並可回傳 signal event（fence）供別人等待完成。**cuDLA 1.0 只支援 NvSciSync fence** 作 wait event，且 signal event 也只能是 NvSciSync 物件。
- 與記憶體一樣，NvSciSync 物件要先向 cuDLA **註冊**（`cudlaImportExternalSemaphore()`）才能使用。
- 官方範例流程：
  1. 7.1.4.2.1 註冊外部 semaphore：`NvSciSyncObjAlloc` → `cudlaImportExternalSemaphore`。
  2. 7.1.4.2.2 設定 `cudlaSubmitTask()` 的 events：`NvSciSyncObjGenerateFence` 產生 pre-fence 放入 `waitEvents`（`type = CUDLA_NVSCISYNC_FENCE`）；`signalEvents` 放註冊後的 devPtrs 與 `eofFences`；呼叫 `cudlaSubmitTask(devHandle, &task, 1, NULL, 0)`。
  3. 7.1.4.2.3 等待 signal：先 `NvSciSyncObjSignal(syncObj1)` 觸發輸入 fence，再 `NvSciSyncFenceWait(eofFence, ctx, -1)` 等輸出完成（實務上由其他實體做 signal／wait）。
- **7.1.4.2.4 支援的同步原語**：cuDLA 支援兩種 NvSciSync 原語：**sync point** 與 **deterministic semaphore**；預設優先 sync point（透過 `cudlaGetNvSciSyncAttributes()` 在 attribute list 設定優先權）。
  - Deterministic semaphore：建立物件的 attribute list 需把 `NvSciSyncAttrKey_RequireDeterministicFences` 設為 true（7.1.4.2.5）；可在 signal 排入前就先排入 wait；每次 signal 讓 fence 值 **+1**，使用者要自行追蹤 signal 次數並插入對應 wait。
- **7.1.4.2.6 時間戳（Timestamp）**：standalone 模式可取得 fence 被 signal 的時間（DLA 時鐘快照，單位微秒）。waiter 的 attribute list 設 `NvSciSyncAttrKey_WaiterRequireTimestamps = true`（7.1.4.2.7）。搭配 **SOF／EOF** fence 可算出 DLA 執行任務的耗時。
- **7.1.4.2.8 取出時間戳**：先**等待 fence 完成**，之後才用 `NvSciSyncFenceGetTimestamp()` 取值（signal 前時間戳無效）。

#### 7.1.4.3 Fault Diagnostics
- 載入 module 時指定 `CUDLA_MODULE_ENABLE_FAULT_DIAGNOSTICS`，提交時指定 `CUDLA_SUBMIT_DIAGNOSTICS_TASK`，可探測 DLA 硬體狀態。
- 此模式下 standalone **不允許「只有 event、tensor 為 NULL」的提交**（因任務永遠跑內部載入的診斷 module）。該 module 不需輸入 tensor，但使用者仍須查詢輸出 tensor 數量、配置輸出記憶體並傳入。

#### 7.1.4.4 NOOP Submission
- 提交時 `flags` 帶 `CUDLA_SUBMIT_NOOP`：其他提交語意都保留（wait/signal events、stream 語意），**只是 DLA 跳過任務執行**。hybrid 與 standalone 都支援。

### 7.1.5 Error Reporting Model
- 錯誤分**同步錯誤**（API 回傳值）與**非同步錯誤**（任務之後才在硬體執行失敗，於後續 cuDLA API 呼叫或同步動作時才被報告）。
- **Hybrid**：DLA 硬體錯誤會經 CUDA 同步操作傳回。流程：`cudaStreamSynchronize` 回 `cudaErrorExternalDevice` → 對相關 handle 呼叫 **`cudlaGetLastError()`** 取得確切錯誤。若有多個 handle 都在 hybrid 提交，**每個 handle 都要檢查**。Driver API 的同步亦適用相同流程。
- **Standalone**：沒有透過同步偵錯的機制；只能等最後一次提交回傳的 NvSciSync fence，再查 `cudlaGetLastError()`（NvSciSync 目前不支援回報 DLA 硬體錯誤）。

```c
result = cudaStreamSynchronize(stream);
if (result == cudaErrorExternalDevice) {
    cudlaStatus hw = cudlaGetLastError(devHandle);   // 取得 DLA 的實際錯誤
    if (hw != cudlaSuccess) printf("Asynchronous error in HW = %u\n", hw);
}
```

## 7.2 Migrating from NvMediaDla to cuDLA
NvMediaDla → cuDLA 對照：

| NvMediaDla | cuDLA |
|-----------|-------|
| `NvMediaDlaGetVersion()` | `cudlaGetVersion()` |
| `NvMediaDlaPingById()` | 不需要（`cudlaCreateDevice` 內部 ping，成功才建立 handle） |
| `NvMediaDlaCreate()` / `Init()` | `cudlaCreateDevice()`（無法指定輸入任務數量） |
| `NvMediaDlaDestroy()` | `cudlaDestroyDevice()` |
| `NvMediaDlaGetNumEngines()` | `cudlaDeviceGetCount()` |
| `GetUMDVersion` / `GetMaxOutstandingTasks` / `GetInstanceId` / `GetNumTasks` / `NvSciSyncGetVersion` | 無對應 |
| `LoadableCreate` / `LoadableDestroy` / `AppendLoadable` / `SetCurrentLoadable` | 不需要（宣告 `cudlaModule` 變數並呼叫 `cudlaModuleLoadFromMemory()` 即可） |
| `GetNumOfInput/OutputTensors`、`Get{Input,Output}TensorDescriptor` | `cudlaModuleGetAttributes()` |
| `DataRegister()` / `DataUnregister()` | `cudlaMemRegister()` / `cudlaMemUnregister()` |
| `LoadLoadable()` / `RemoveLoadable()` | `cudlaModuleLoadFromMemory()` / `cudlaModuleUnload()` |
| `Submit()` | `cudlaSubmitTask()` |
| `FillNvSciSyncAttrList()` | `cudlaGetNvSciSyncAttributes()` |
| `RegisterNvSciSyncObj()` | `cudlaImportExternalSemaphore()` |
| `UnregisterNvSciSyncObj()` | `cudlaMemUnregister()` |
| `SetNvSciSyncObjforEOF()`、`InsertPreNvSciSyncFence()`、`GetEOFNvSciSyncFence()` | 不需要（由 `cudlaTask` 結構指定／取得） |

## 7.3 Profiling a cuDLA App
- 可用 **Nsight Systems** 分析 cuDLA API：
  ```bash
  nsys profile --trace nvtx -e CUDLA_NVTX_LEVEL=1 --output <file> <cudla_App>
  ```

## 7.4 cuDLA Release Notes（Known Issues in cuDLA 1.2.1）
- Hybrid 模式 cuDLA 內部用 CUDA **primary context** 配置記憶體 → 銷毀／重置 primary context 前，**必須先銷毀所有 cuDLA 裝置**。
- 銷毀 cuDLA device handle 前，須確定先前提交的任務都已完成，否則可能當機。
- 應用配置的 NvSciBuf 必須符合 **DLA 對齊限制**。
- 提交任務時，應用須自行確保 wait events 中**沒有重複的 fence**。
- 一般而言，cuDLA API 回傳的任何同步／非同步錯誤都視為**不可復原**，需重啟並重新初始化 cuDLA；唯一例外是 `cudlaErrorMemoryRegistered`（重複註冊同一記憶體）。
- 不支援：**UVM（CUDA 與 DLA 間）**、**CUDA Graph**、**per-thread default stream**、**CNP（CUDA dynamic parallelism）**、**block linear memory**、**CUDA VMM API**、**dGPU**。
- 特定條件下 DLA 韌體可能對某些任務**卡死**，造成 hybrid／standalone 應用 hang；應用需自行偵測並因應。

---
上一章：[[CUDA-Tegra-Ch06-CUDAUpgradablePackageforJetson]]｜索引：[[CUDAforTegra/_index|CUDA for Tegra 索引]]｜下一章：[[CUDA-Tegra-Ch08-Notices]]
