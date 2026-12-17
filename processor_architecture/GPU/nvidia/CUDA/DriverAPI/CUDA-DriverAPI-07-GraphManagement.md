---
title: CUDA Driver API - Graph Management
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-driver-api/group__CUDA__GRAPH.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: cuGraphCreate/AddNode、cuGraphAddNode 通用節點參數、更新、條件節點與 Graph 除錯 API
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - driver-api
  - graph
  - cuGraph
  - conditional-node
  - nvidia
---

# Graph Management（6.24）

> Runtime 對照：[[CUDA-RuntimeAPI-07-GraphManagement]]；Graph 物件**非執行緒安全**，見 [[CUDA-DriverAPI-01-ConceptsAndBehavior]]

## 生命週期

```
cuGraphCreate / Stream Capture → 加節點與依賴 → cuGraphInstantiate → cuGraphLaunch (重複) → Destroy
```

## 手動建圖

```cpp
CUgraph g;
CU_CHECK(cuGraphCreate(&g, 0));

// Kernel 節點
CUDA_KERNEL_NODE_PARAMS kp = {};
kp.func           = fn;
kp.gridDimX       = grid;  kp.gridDimY = 1;  kp.gridDimZ = 1;
kp.blockDimX      = 256;   kp.blockDimY = 1; kp.blockDimZ = 1;
kp.sharedMemBytes = 0;
void* args[] = { &dA, &dB, &dC, &n };
kp.kernelParams   = args;

CUgraphNode nKernel, nCopy;
// Memcpy 節點
CUDA_MEMCPY3D cp = {};
cp.srcMemoryType = CU_MEMORYTYPE_HOST;   cp.srcHost   = h;
cp.dstMemoryType = CU_MEMORYTYPE_DEVICE; cp.dstDevice = dA;
cp.WidthInBytes  = bytes; cp.Height = 1; cp.Depth = 1;
CU_CHECK(cuGraphAddMemcpyNode(&nCopy, g, nullptr, 0, &cp, ctx));

// Kernel 依賴 memcpy
CU_CHECK(cuGraphAddKernelNode(&nKernel, g, &nCopy, 1, &kp));

CUgraphExec ge;
CU_CHECK(cuGraphInstantiate(&ge, g, 0));     // CUDA 12：flags 版本，舊的 5 參數版本已移除
CU_CHECK(cuGraphLaunch(ge, stream));
```

## 節點類型

| 加入 API | 節點 | 說明 |
|----------|------|------|
| `cuGraphAddKernelNode` | Kernel | 參數結構 `CUDA_KERNEL_NODE_PARAMS`（v1/v2/v3） |
| `cuGraphAddMemcpyNode` | Memcpy | 需傳 context |
| `cuGraphAddMemsetNode` | Memset | |
| `cuGraphAddHostNode` | Host callback | |
| `cuGraphAddChildGraphNode` | 子圖 | 可巢狀 |
| `cuGraphAddEmptyNode` | 空節點 | 僅表達依賴 |
| `cuGraphAddEventRecordNode` / `EventWaitNode` | 事件 | |
| `cuGraphAddExternalSemaphoresSignalNode` / `WaitNode` | 外部信號量 | 見 [[CUDA-DriverAPI-08-InteropAndMisc]] |
| `cuGraphAddMemAllocNode` / `MemFreeNode` | 圖內配置 | 位址在實例化時固定 |
| `cuGraphAddBatchMemOpNode` | 批次 stream memory op | |
| `cuGraphAddNode` | **通用**，傳 `CUgraphNodeParams`（含 `type` 欄位） | CUDA 12.2+，新節點類型主要走這條 |

### 通用 `cuGraphAddNode` + 條件節點（CUDA 12.3+）

```cpp
CUgraphConditionalHandle h;
CU_CHECK(cuGraphConditionalHandleCreate(&h, g, ctx, /*defaultVal=*/0,
                                        CU_GRAPH_COND_ASSIGN_DEFAULT));

CUgraphNodeParams np = {};
np.type                  = CU_GRAPH_NODE_TYPE_CONDITIONAL;
np.conditional.handle    = h;
np.conditional.type      = CU_GRAPH_COND_TYPE_IF;      // 或 WHILE
np.conditional.size      = 1;
np.conditional.ctx       = ctx;

CUgraphNode cond;
CU_CHECK(cuGraphAddNode(&cond, g, deps, ndeps, &np));
CUgraph body = np.conditional.phGraph_out[0];          // 取得要往裡面加節點的子圖
// 在 kernel 內用 cudaGraphSetConditional(h, v) 決定是否執行 / 是否繼續迴圈
```

`IF` 條件為真時執行 body 一次；`WHILE` 每輪結束再評估，達成 **GPU 端迴圈，不返回 CPU**（如 decode 迴圈的終止判斷）。

## Graph 更新（不必重新實例化）

| API | 用途 |
|-----|------|
| `cuGraphExecKernelNodeSetParams` | 改單一 kernel 節點參數 |
| `cuGraphExecMemcpyNodeSetParams` / `MemsetNodeSetParams` / `HostNodeSetParams` | 同上 |
| `cuGraphExecChildGraphNodeSetParams` | 換子圖內容（拓撲須相同） |
| `cuGraphExecEventRecordNodeSetEvent` / `WaitNodeSetEvent` | 換 event |
| `cuGraphExecUpdate` | 以新 graph 整體更新，回傳 `CUgraphExecUpdateResultInfo`（含失敗原因與節點） |
| `cuGraphNodeSetEnabled` | 啟用 / 停用某節點（Kernel / Memcpy / Memset） |
| `cuGraphExecGetFlags` | 查實例化旗標 |

```cpp
CUgraphExecUpdateResultInfo info;
CUresult r = cuGraphExecUpdate(ge, newGraph, &info);
if (r != CUDA_SUCCESS) {
    // info.result 說明原因，例如 CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED
    cuGraphExecDestroy(ge);
    CU_CHECK(cuGraphInstantiate(&ge, newGraph, 0));
}
```

## 實例化旗標

| Flag | 效果 |
|------|------|
| `CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH` | 再次 launch 時自動釋放上次未釋放的圖內配置 |
| `..._DEVICE_LAUNCH` | 允許在 device 端 launch 此 graph |
| `..._USE_NODE_PRIORITY` | 使用節點層級優先權 |
| `..._UPLOAD` | 實例化時順便上傳 |

`cuGraphInstantiateWithParams` 以 `CUDA_GRAPH_INSTANTIATE_PARAMS` 傳入，並能取回失敗節點與結果（`CUgraphInstantiateResult`）。`cuGraphUpload(ge, stream)` 預先上傳以降低首次 launch 延遲。

## 查詢、複製與除錯

```cpp
size_t n = 0;
CU_CHECK(cuGraphGetNodes(g, nullptr, &n));
std::vector<CUgraphNode> nodes(n);
CU_CHECK(cuGraphGetNodes(g, nodes.data(), &n));

CUgraphNodeType t;
CU_CHECK(cuGraphNodeGetType(nodes[0], &t));

CUgraph clone;  CU_CHECK(cuGraphClone(&clone, g));          // 注意：仍須外部序列化
CU_CHECK(cuGraphDebugDotPrint(g, "graph.dot", CU_GRAPH_DEBUG_DOT_FLAGS_VERBOSE));
// dot -Tpng graph.dot -o graph.png
```

- 圖內記憶體配置：`cuDeviceGetGraphMemAttribute / SetGraphMemAttribute / cuDeviceGraphMemTrim` 管理圖專用記憶體池
- 邊的詳細資料（port 與 edge type）：`CUgraphEdgeData`，配合 `cuGraphAddDependencies`（12.3 起為 v2 版本帶 edgeData）
- `cuGraphKernelNodeCopyAttributes` / `Get/SetAttribute`：節點層級 launch 屬性（cluster、優先權等）

## 何時使用 Graph？

| 情境 | 建議 |
|------|------|
| 固定流程重複執行（推論、模擬步進） | Stream Capture + 反覆 `cuGraphLaunch` |
| 只有參數改變 | `cuGraphExec*SetParams` |
| 需要 GPU 端分支 / 迴圈 | 條件節點 |
| 流程不確定、拓撲常變 | 不適合；直接 stream launch |
