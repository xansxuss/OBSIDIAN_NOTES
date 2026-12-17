---
title: CUDA Runtime API - Graph Management
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__GRAPH.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-07
description: CUDA Graph 建立、節點操作、即時更新（cudaGraphExecUpdate）、條件節點與 Multi-instance Graph 完整參考
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - runtime-api
  - graph
  - stream-capture
  - cuda-graph
  - nvidia
---

# Graph Management (6.30)

> 相關概念已在 [[CUDA-RuntimeAPI-04-StreamEventManagement]] 介紹（Stream Capture 段落）；本篇聚焦完整 Graph API。

## 為什麼要用 CUDA Graph？

每次 kernel launch 本身有 **CPU 端 launch overhead**（μs 等級）。  
對於**重複執行相同工作序列**的場景（推論迴圈、模擬步進），Graph 可：

1. 一次性「錄製」整條執行路徑（kernel + memcpy + event）
2. 之後以 **一次 `cudaGraphLaunch` 取代 N 次獨立 launch**
3. 減少 CPU→GPU 的命令提交次數，降低 latency

---

## Graph 生命週期

```
建立 Graph → 新增節點 → 實例化 → 循環 Launch → 銷毀
```

---

## 方式一：Stream Capture（最常用）

```cpp
cudaGraph_t graph;
cudaGraphExec_t graphExec;
cudaStream_t captureStream;

cudaStreamCreate(&captureStream);

// 開始錄製
cudaStreamBeginCapture(captureStream, cudaStreamCaptureModeGlobal);

// 將所有 GPU 操作送進 captureStream
cudaMemcpyAsync(d_in, h_in, size, cudaMemcpyHostToDevice, captureStream);
kernel1<<<grid, block, 0, captureStream>>>(d_in, d_mid);
kernel2<<<grid, block, 0, captureStream>>>(d_mid, d_out);
cudaMemcpyAsync(h_out, d_out, size, cudaMemcpyDeviceToHost, captureStream);

// 結束錄製 → 取得 graph
cudaStreamEndCapture(captureStream, &graph);

// 實例化（生成可執行版本）
cudaGraphInstantiate(&graphExec, graph, 0);

// 推論迴圈：只用一次 launch
for (int i = 0; i < 1000; i++) {
    // 每次更新輸入資料
    memcpy(h_in, next_input, size);
    cudaGraphLaunch(graphExec, execStream);
    cudaStreamSynchronize(execStream);
}

// 清理
cudaGraphExecDestroy(graphExec);
cudaGraphDestroy(graph);
cudaStreamDestroy(captureStream);
```

---

## 方式二：手動建立（Explicit Graph Construction）

```cpp
cudaGraph_t graph;
cudaGraphCreate(&graph, 0);

// 核心節點參數
cudaKernelNodeParams kernelParams = {};
kernelParams.func = (void*)myKernel;
kernelParams.gridDim = dim3(blocks);
kernelParams.blockDim = dim3(256);
void* kargs[] = {&d_data, &n};
kernelParams.kernelParams = kargs;
kernelParams.sharedMemBytes = 0;

cudaGraphNode_t kernelNode;
cudaGraphAddKernelNode(&kernelNode, graph,
    nullptr, 0,       // 無依賴節點
    &kernelParams);

// Memcpy 節點
cudaMemcpy3DParms copyParams = {};
copyParams.srcPtr = make_cudaPitchedPtr(h_in, size, size, 1);
copyParams.dstPtr = make_cudaPitchedPtr(d_in, size, size, 1);
copyParams.extent = make_cudaExtent(size, 1, 1);
copyParams.kind = cudaMemcpyHostToDevice;

cudaGraphNode_t memcpyNode;
cudaGraphAddMemcpyNode(&memcpyNode, graph, nullptr, 0, &copyParams);

// 設定依賴（kernelNode 依賴 memcpyNode）
cudaGraphAddDependencies(graph, &memcpyNode, &kernelNode, 1);

// 實例化
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, 0);
```

---

## 即時更新（cudaGraphExecUpdate，CUDA 11.1+）

**不需要重新實例化**，直接更新已存在的 graphExec：

```cpp
cudaGraphExecUpdateResult updateResult;
cudaGraphNode_t errorNode;

// 修改 graph 中的節點參數後
cudaGraphExecUpdate(graphExec, updatedGraph,
    &errorNode, &updateResult);

if (updateResult != cudaGraphExecUpdateSuccess) {
    // 更新失敗 → 需要重新實例化
    cudaGraphExecDestroy(graphExec);
    cudaGraphInstantiate(&graphExec, updatedGraph, 0);
}
```

### 允許更新的內容（無需重新實例化）

| 操作 | 說明 |
|------|------|
| Kernel 參數值 | 相同函式指標，參數不同 |
| Memcpy 位址 | 相同大小和方向 |
| Memset 值 | 相同大小和位址 |
| Host function 參數 | |

### 不允許（必須重新實例化）

- 節點的**拓撲結構**（依賴關係）改變
- Kernel 函式指標改變
- Memcpy 大小或方向改變

---

## 節點類型

| API | 說明 |
|-----|------|
| `cudaGraphAddKernelNode` | Kernel launch |
| `cudaGraphAddMemcpyNode` | Memcpy（1D/2D/3D） |
| `cudaGraphAddMemsetNode` | Memset |
| `cudaGraphAddHostNode` | CPU callback（`cudaHostFn_t`） |
| `cudaGraphAddChildGraphNode` | 嵌入子 graph |
| `cudaGraphAddEmptyNode` | 純依賴同步節點 |
| `cudaGraphAddEventRecordNode` | Event record |
| `cudaGraphAddEventWaitNode` | Event wait |
| `cudaGraphAddMemAllocNode` | 圖內 stream-ordered 分配 |
| `cudaGraphAddMemFreeNode` | 圖內 stream-ordered 釋放 |

---

## 條件節點（Conditional Nodes，CUDA 12.3+）

允許 Graph 內部依條件動態分支或迴圈，不需要返回 CPU：

```cpp
// If 節點：條件成立才執行子 graph
cudaGraphConditionalHandle handle;
cudaGraphConditionalHandleCreate(&handle, graph,
    0,                          // 預設值（0=false）
    cudaGraphCondAssignDefault);

cudaGraphNodeParams ifParams = {};
ifParams.type = cudaGraphNodeTypeConditional;
ifParams.conditional.handle = handle;
ifParams.conditional.type = cudaGraphCondTypeIf;
ifParams.conditional.size = 1;  // 子 graph 數量

cudaGraphNode_t ifNode;
cudaGraphAddNode(&ifNode, graph, deps, numDeps, &ifParams);

// 在子 graph 中設定條件（通常在 kernel 內）
// __device__ void setCondition(cudaGraphConditionalHandle h, unsigned val)
// cudaGraphSetConditional(handle, value);
```

---

## Graph 查詢與除錯

```cpp
// 取得所有節點
size_t numNodes;
cudaGraphGetNodes(graph, nullptr, &numNodes);
std::vector<cudaGraphNode_t> nodes(numNodes);
cudaGraphGetNodes(graph, nodes.data(), &numNodes);

// 取得節點類型
cudaGraphNodeType nodeType;
cudaGraphNodeGetType(node, &nodeType);

// 匯出為 DOT 圖（除錯用）
cudaGraphDebugDotPrint(graph, "graph.dot", cudaGraphDebugDotFlagsVerbose);
// 可用 graphviz 視覺化：dot -Tpng graph.dot -o graph.png

// 查詢實例化後的節點對應
cudaGraphNode_t instanceNode;
cudaGraphExecGetNode(graphExec, originalNode, &instanceNode);
```

---

## cudaGraphInstantiateWithFlags (CUDA 11.4+)

```cpp
// flags 控制實例化行為
cudaGraphInstantiateWithFlags(&graphExec, graph,
    cudaGraphInstantiateFlagAutoFreeOnLaunch);  // launch 後自動釋放舊版本（for update flow）

// CUDA 12.0：進一步細分
cudaGraphInstantiateParams params = {};
params.flags = cudaGraphInstantiateFlagDeviceLaunch;  // 允許 device 端 launch
cudaGraphInstantiateWithParams(&graphExec, graph, &params);
```

---

## 效能考量

| 場景 | 建議 |
|------|------|
| 推論迴圈（固定工作量） | Stream Capture → 迴圈內只 `cudaGraphLaunch` |
| 參數每輪改變 | `cudaGraphExecKernelNodeSetParams` 或 `cudaGraphExecUpdate` |
| 拓撲動態改變 | Conditional Nodes 或重新 Capture |
| Debug Graph 結構 | `cudaGraphDebugDotPrint` 匯出 DOT |
| 多 GPU | 每個 device 建立獨立 graphExec |
