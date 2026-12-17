---
title: CUDA Driver API - Stream、Event 與 Stream Memory Operations
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__STREAM.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: cuStreamCreate、優先權、cuEventRecord 計時、cuLaunchHostFunc、Stream Capture 與 cuStreamWaitValue32 等 Stream Memory Operations
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - driver-api
  - stream
  - event
  - stream-memory-ops
  - nvidia
---

# Stream / Event / Stream Memory Ops（6.18、6.19、6.21）

> Runtime 對照：[[CUDA-RuntimeAPI-04-StreamEventManagement]]；預設 stream 規則見 [[CUDA-DriverAPI-01-ConceptsAndBehavior]]

## Stream 管理（6.18）

```cpp
CUstream s;
CU_CHECK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));   // 不與 legacy default stream 同步

// 帶優先權（數值越小優先權越高）
int lo, hi;
CU_CHECK(cuCtxGetStreamPriorityRange(&lo, &hi));        // 例：lo=0, hi=-5
CU_CHECK(cuStreamCreateWithPriority(&s, CU_STREAM_NON_BLOCKING, hi));

CU_CHECK(cuStreamSynchronize(s));       // 阻塞等待
CUresult q = cuStreamQuery(s);          // CUDA_SUCCESS=完成；CUDA_ERROR_NOT_READY=仍在執行
CU_CHECK(cuStreamDestroy(s));
```

| API | 說明 |
|-----|------|
| `cuStreamWaitEvent(s, ev, 0)` | s 之後的工作等 ev 完成（不阻塞 host） |
| `cuStreamGetCtx / GetId / GetPriority / GetFlags` | 屬性查詢 |
| `cuStreamAddCallback` | **已不建議**，改用 `cuLaunchHostFunc` |
| `cuStreamAttachMemAsync` | 把 managed memory 綁定到 stream |
| `cuStreamCopyAttributes` / `cuStreamSetAttribute` | L2 持久化 access policy window 等 |

### Host 回呼

```cpp
static void CUDA_CB onDone(void* userData) {
    // 注意：回呼內不可呼叫任何 CUDA API
    printf("batch %d done\n", *(int*)userData);
}
CU_CHECK(cuLaunchHostFunc(s, onDone, &batchId));
```

### L2 持久化 access policy

```cpp
CUstreamAttrValue v = {};
v.accessPolicyWindow.base_ptr  = (void*)devBuf;
v.accessPolicyWindow.num_bytes = windowBytes;
v.accessPolicyWindow.hitRatio  = 0.6f;
v.accessPolicyWindow.hitProp   = CU_ACCESS_PROPERTY_PERSISTING;
v.accessPolicyWindow.missProp  = CU_ACCESS_PROPERTY_STREAMING;
CU_CHECK(cuStreamSetAttribute(s, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &v));
// 需先 cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, ...)
```

### Stream Capture → Graph

```cpp
CUgraph g;  CUgraphExec ge;
CU_CHECK(cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_GLOBAL));
// 之後送進 s 的 kernel / memcpy / event 都被錄成 graph 節點，不會真的執行
CU_CHECK(cuLaunchKernel(fn, g_, 1, 1, b_, 1, 1, 0, s, args, nullptr));
CU_CHECK(cuStreamEndCapture(s, &g));
CU_CHECK(cuGraphInstantiate(&ge, g, 0));
CU_CHECK(cuGraphLaunch(ge, s));
```

| Capture 模式 | 說明 |
|--------------|------|
| `GLOBAL` | 任何 thread 做了不安全呼叫（如 `cuMemAlloc`）都會使 capture 失敗 |
| `THREAD_LOCAL` | 只檢查擷取的那個 thread |
| `RELAXED` | 不檢查潛在不安全呼叫 |

`cuStreamIsCapturing` / `cuStreamGetCaptureInfo` 查詢狀態；`cuThreadExchangeStreamCaptureMode` 暫時切換模式。後續流程見 [[CUDA-DriverAPI-07-GraphManagement]]。

## Event 管理（6.19）

```cpp
CUevent e0, e1;
CU_CHECK(cuEventCreate(&e0, CU_EVENT_DEFAULT));
CU_CHECK(cuEventCreate(&e1, CU_EVENT_DEFAULT));

CU_CHECK(cuEventRecord(e0, s));
// ... kernel ...
CU_CHECK(cuEventRecord(e1, s));
CU_CHECK(cuEventSynchronize(e1));

float ms;
CU_CHECK(cuEventElapsedTime(&ms, e0, e1));   // 解析度約 0.5 μs，量測的是 GPU 時間軸
```

| Flag | 效果 |
|------|------|
| `CU_EVENT_DEFAULT` | 預設，spin 等待 |
| `CU_EVENT_BLOCKING_SYNC` | 同步時讓出 CPU，省電、延遲略高 |
| `CU_EVENT_DISABLE_TIMING` | 關閉計時，**純同步用途效能較佳** |
| `CU_EVENT_INTERPROCESS` | 可跨 process（需搭配 `DISABLE_TIMING`），用 `cuIpcGetEventHandle` |

`cuEventRecordWithFlags(..., CU_EVENT_RECORD_EXTERNAL)` 用於 stream capture 中的外部事件節點。

## Stream Memory Operations（6.21）

讓 **GPU 端在 stream 內直接讀寫 / 等待一個 32 或 64 位元記憶體值**，不需要 CPU 介入，適合 GPU 與外部裝置（網卡、其他 GPU、CPU thread）之間低延遲通知。

```cpp
// 等待：stream 暫停直到 *flag >= 1
CU_CHECK(cuStreamWaitValue32(s, flagDevPtr, 1, CU_STREAM_WAIT_VALUE_GEQ));

// 寫入：stream 到此位置時，把 flag 設為 1
CU_CHECK(cuStreamWriteValue32(s, flagDevPtr, 1, CU_STREAM_WRITE_VALUE_DEFAULT));

// 批次提交多個操作，降低提交成本
CUstreamBatchMemOpParams ops[2] = {};
ops[0].operation          = CU_STREAM_MEM_OP_WAIT_VALUE_32;
ops[0].waitValue.address  = flagDevPtr;
ops[0].waitValue.value    = 1;
ops[0].waitValue.flags    = CU_STREAM_WAIT_VALUE_EQ;
ops[1].operation          = CU_STREAM_MEM_OP_WRITE_VALUE_32;
ops[1].writeValue.address = doneDevPtr;
ops[1].writeValue.value   = 1;
CU_CHECK(cuStreamBatchMemOp(s, 2, ops, 0));
```

| Wait 條件 | 意義 |
|-----------|------|
| `CU_STREAM_WAIT_VALUE_EQ` | 等於 |
| `..._GEQ` | 大於等於（以環繞比較處理 wrap-around） |
| `..._AND` | `(*addr & value) != 0` |
| `..._NOR` | `~(*addr \| value) != 0` |
| `..._FLUSH` | 附帶 flush 以確保 GPUDirect RDMA 寫入可見 |

- 使用前需確認 `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS`（以裝置實際回報為準）
- 位址須為 device 可存取記憶體（`cuMemAlloc`、已註冊 host memory 的 device pointer 等）
- `cuStreamWaitValue32` 對 host 端寫入者要注意記憶體順序，必要時用 `CU_STREAM_WAIT_VALUE_FLUSH`
