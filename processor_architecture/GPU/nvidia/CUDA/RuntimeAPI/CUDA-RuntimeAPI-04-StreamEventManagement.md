---
title: CUDA Runtime API - Stream & Event Management
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__STREAM.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: CUDA Stream 建立/銷毀/同步、Event 計時與同步、Graph Capture、cudaLaunchHostFunc 與 Stream 優先級
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - runtime-api
  - stream
  - event
  - graph-capture
  - nvidia
---

# Stream Management (6.5) & Event Management (6.6)

## Stream 基本操作

```cpp
// 建立 stream
cudaStream_t stream;
cudaStreamCreate(&stream);                                    // blocking stream
cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);   // non-blocking
cudaStreamCreateWithPriority(&stream, cudaStreamDefault, -1); // 高優先級（越負越高）

// 查詢可用優先級範圍（通常 0 到 -1）
int leastPri, greatestPri;
cudaDeviceGetStreamPriorityRange(&leastPri, &greatestPri);

// 銷毀（非同步：已排隊操作完成後才真正釋放）
cudaStreamDestroy(stream);

// 同步：等待 stream 內所有操作完成
cudaStreamSynchronize(stream);

// 非阻塞查詢：cudaSuccess（完成）或 cudaErrorNotReady（尚未完成）
cudaError_t status = cudaStreamQuery(stream);

// Stream 間等待 event
cudaStreamWaitEvent(stream, event, 0 /*flags*/);

// 複製 stream 屬性
cudaStreamCopyAttributes(dst_stream, src_stream);
```

### Stream Flag 常數

| Flag | 說明 |
|------|------|
| `cudaStreamDefault` (= 0) | 預設 blocking stream |
| `cudaStreamNonBlocking` | 不與 legacy default stream 同步 |

---

## Stream Attribute（CUDA 11.0+）

```cpp
// 設定 L2 Cache 存取策略（見 BestPractices Ch09）
cudaStreamAttrValue attr = {};
attr.accessPolicyWindow.base_ptr   = d_ptr;
attr.accessPolicyWindow.num_bytes  = size;
attr.accessPolicyWindow.hitRatio   = 0.6f;
attr.accessPolicyWindow.hitProp    = cudaAccessPropertyPersisting;
attr.accessPolicyWindow.missProp   = cudaAccessPropertyStreaming;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);

// 重置 L2 持久化 cache
cudaCtxResetPersistingL2Cache();
```

---

## Event 操作

```cpp
// 建立 Event
cudaEvent_t event;
cudaEventCreate(&event);
cudaEventCreateWithFlags(&event, cudaEventDefault);         // 一般
cudaEventCreateWithFlags(&event, cudaEventDisableTiming);   // 不記時（效能較好）
cudaEventCreateWithFlags(&event, cudaEventBlockingSync);    // CPU 阻塞等待
cudaEventCreateWithFlags(&event, cudaEventInterprocess);    // 供 IPC 使用

// 在 stream 中記錄 event
cudaEventRecord(event, stream);     // 預設 stream = legacy
cudaEventRecordWithFlags(event, stream, cudaEventRecordDefault);

// 等待 event 完成
cudaEventSynchronize(event);         // CPU 等待
cudaStreamWaitEvent(stream, event, 0); // 讓 stream 等待 event

// 查詢 event 是否完成（非阻塞）
cudaError_t s = cudaEventQuery(event);  // cudaSuccess or cudaErrorNotReady

// 計算兩個 event 之間的時間（ms）
float ms;
cudaEventElapsedTime(&ms, start_event, stop_event);

// 銷毀
cudaEventDestroy(event);
```

### CUDA 計時範例（搭配 [[CUDA-BestPractices-08-PerformanceMetrics]]）

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start, stream);
myKernel<<<grid, block, smem, stream>>>(args);
cudaEventRecord(stop, stream);

cudaEventSynchronize(stop);    // 等待 stop event 完成
float ms;
cudaEventElapsedTime(&ms, start, stop);
printf("Kernel time: %.3f ms\n", ms);

cudaEventDestroy(start);
cudaEventDestroy(stop);
```

---

## Host Callback（cudaLaunchHostFunc）

在 stream 中插入 Host 端回調，取代已過時的 `cudaStreamAddCallback`：

```cpp
void CUDART_CB myHostFunc(void* userData) {
    // 在 CPU 上執行，不可呼叫 CUDA API
    printf("Stream completed! userData=%p\n", userData);
}

// 在 stream 中插入 Host 回調
cudaLaunchHostFunc(stream, myHostFunc, userData);
```

> ⚠️ `cudaStreamAddCallback` 已被標記為 deprecated，建議改用 `cudaLaunchHostFunc`

---

## Stream Graph Capture（CUDA Graphs）

```cpp
// 開始捕獲 stream 中的操作為 CUDA Graph
cudaGraph_t graph;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

// 在 stream 中執行的操作都被捕獲（不實際執行）
cudaMemcpyAsync(d_data, h_data, size, cudaMemcpyHostToDevice, stream);
myKernel<<<grid, block, 0, stream>>>(d_data, n);
cudaMemcpyAsync(h_result, d_data, size, cudaMemcpyDeviceToHost, stream);

// 結束捕獲，取得 graph
cudaStreamEndCapture(stream, &graph);

// 建立 Executable Graph（instantiate）
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);

// 執行 graph（比逐個 launch 更快，開銷更低）
for (int i = 0; i < 1000; i++) {
    cudaGraphLaunch(graphExec, stream);
    cudaStreamSynchronize(stream);
}

// 清理
cudaGraphExecDestroy(graphExec);
cudaGraphDestroy(graph);
```

### Stream Capture Mode

| Mode | 說明 |
|------|------|
| `cudaStreamCaptureModeGlobal` | 全域模式，外部 stream 的操作都被記入（預設） |
| `cudaStreamCaptureModeThreadLocal` | 只捕獲同一 thread 內的相關操作 |
| `cudaStreamCaptureModeRelaxed` | 寬鬆模式（允許跨 thread 的 `cudaStreamEndCapture`） |

---

## Unified Memory 與 Stream 關聯

```cpp
// 將 Managed Memory 附加到特定 stream（限制並行存取範圍）
cudaMallocManaged(&ptr, size);
cudaStreamAttachMemAsync(stream, ptr, 0, cudaMemAttachSingle);  // 只有這個 stream 能存取
cudaStreamAttachMemAsync(stream, ptr, 0, cudaMemAttachGlobal);  // 所有 stream 可存取
cudaStreamAttachMemAsync(stream, ptr, 0, cudaMemAttachHost);    // 只有 CPU 可存取
```

---

## Stream 優先級與排程

```cpp
// 高優先級 stream 比低優先級更積極地搶佔 SM 資源
cudaStream_t highPri, lowPri;
cudaStreamCreateWithPriority(&highPri, cudaStreamDefault, greatestPriority);
cudaStreamCreateWithPriority(&lowPri,  cudaStreamDefault, leastPriority);

// 重要工作放高優先級 stream
criticalKernel<<<grid, block, 0, highPri>>>(args);
// 背景工作放低優先級 stream
backgroundKernel<<<grid, block, 0, lowPri>>>(args);
```

---

## Stream Capture 查詢

```cpp
// 查詢 stream 是否正在 capture
cudaStreamCaptureStatus status;
cudaStreamIsCapturing(stream, &status);
// status: cudaStreamCaptureStatusNone / Active / Invalidated

// 取得 capture 詳細資訊
unsigned long long captureId;
cudaGraph_t captureGraph;
const cudaGraphNode_t* deps;
size_t numDeps;
cudaStreamGetCaptureInfo(stream, &status, &captureId, &captureGraph, &deps, &numDeps);
```
