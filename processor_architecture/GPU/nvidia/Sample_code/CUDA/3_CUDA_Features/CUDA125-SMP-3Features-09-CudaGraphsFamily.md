---
title: CUDA Samples 12.5 範例解析 - 3_CUDA_Features/simpleCudaGraphs + jacobiCudaGraphs + graphMemoryNodes + graphMemoryFootprint + graphConditionalNodes
source: cuda-samples-12.5/Samples/3_CUDA_Features/simpleCudaGraphs/, jacobiCudaGraphs/, graphMemoryNodes/, graphMemoryFootprint/, graphConditionalNodes/
author: NVIDIA
published:
created: 2026-12-11
description: CUDA Graphs——把整串操作錄製成可重複執行的圖、更新已實例化圖的kernel參數、圖內記憶體配置節點的虛擬位址重用、條件節點實現圖內if/while邏輯
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/3_CUDA_Features
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CUDAGraphs
  - StreamCapture
  - GraphMemoryNodes
  - ConditionalNodes
---

# 3_CUDA_Features/CUDA Graphs 系列範例解析（simpleCudaGraphs + jacobiCudaGraphs + graphMemoryNodes + graphMemoryFootprint + graphConditionalNodes）

> **CUDA Graphs** 把一連串 kernel 啟動、記憶體操作、同步等動作，預先定義成一張「圖（graph）」，之後能重複、低額外負擔地整批啟動執行——避免每次單獨啟動每個 kernel 時，CPU 端重複付出的驅動程式呼叫開銷（對於由大量小 kernel 組成、需要反覆執行很多次的工作流程，這個開銷累積起來相當可觀）。這五篇範例涵蓋 Graphs API 由淺入深的核心能力。

## 一、simpleCudaGraphs——兩種建立圖的方式：顯式API vs. Stream Capture

```cuda
// 方式一：顯式API，手動一個節點一個節點地建立圖的結構
cudaGraphCreate(&graph, 0);
cudaGraphAddKernelNode(&kernelNode, graph, nodeDependencies.data(), nodeDependencies.size(), &kernelNodeParams);
// ...繼續加入更多節點，並明確指定每個節點依賴哪些先前的節點...
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);   // 把圖「實例化」成可執行的形式
cudaGraphLaunch(graphExec, streamForGraph);                 // 啟動整張圖

// 方式二：Stream Capture，讓既有的一般CUDA程式碼自動「錄製」成圖
cudaStreamBeginCapture(stream1, cudaStreamCaptureModeGlobal);
// ...照常在stream1上啟動一連串kernel、做cudaMemcpyAsync等操作，就像平常寫程式一樣...
cudaStreamEndCapture(stream1, &graph);    // 結束錄製，這段期間在stream1上發生的所有操作自動變成一張圖
```
建立圖有兩種方式：**顯式 API**（Explicit API）要求程式設計者手動呼叫 `cudaGraphAddKernelNode()` 等函式，一個節點一個節點地描述圖的結構與節點間依賴關係，控制力最強但也最繁瑣；**Stream Capture** 則讓既有、已經寫好的一般 stream-based CUDA 程式碼，透過 `cudaStreamBeginCapture()`／`cudaStreamEndCapture()` 包起來，驅動程式會自動「錄製」這段期間在該 stream 上發生的所有操作，自動轉換成對應的圖結構——這讓既有程式碼幾乎不需要改寫，就能享受到 Graphs 帶來的重複啟動效能優勢，是實務上更常用的建圖方式。無論哪種方式產生的圖，都要先呼叫 `cudaGraphInstantiate()` 把圖轉換/驗證成一個可執行的「圖實例（graph executable）」，才能用 `cudaGraphLaunch()` 啟動。

## 二、jacobiCudaGraphs——不重建圖，直接更新已實例化圖的參數

```cuda
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
// ...第一次迭代後，發現kernel的參數需要改變（例如輸入/輸出緩衝區要交換）...
cudaGraphExecKernelNodeSetParams(graphExec, node, &newKernelNodeParams);   // 直接修改已實例化圖中，某個節點的kernel參數
cudaGraphLaunch(graphExec, stream);

// 若圖的「結構」本身改變了（而不只是參數數值），改用cudaGraphExecUpdate整批更新
cudaGraphExecUpdateResult updateResult_out;
cudaGraphExecUpdate(graphExec, graph, NULL, &updateResult_out);   // 嘗試把新版的graph結構套用到既有的graphExec上
if (updateResult_out != cudaGraphExecUpdateSuccess) {
  cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);   // 若更新失敗（結構差異太大），才退回重新完整實例化
}
```
Jacobi 疊代法是一種需要反覆執行「同一組運算、但每次輸入資料不同（上一輪的輸出變成下一輪的輸入）」的疊代演算法——如果每次疊代都重新從零建立並實例化一張新圖，實例化本身的開銷會抵銷掉 Graphs 帶來的效能優勢。本範例示範兩種「重用既有圖」的技巧：`cudaGraphExecKernelNodeSetParams()` 可以在不重新實例化整張圖的情況下，直接修改圖中**某一個節點**的 kernel 參數（例如交換輸入/輸出指標）；而 `cudaGraphExecUpdate()` 則是更廣義的整批更新機制，嘗試把一張新建立（或修改過）的圖結構，套用到既有已實例化的圖實例上——如果兩者結構相容（差異夠小），更新會成功且比完整重新實例化快得多；若結構差異過大導致更新失敗，則回退為呼叫完整的 `cudaGraphInstantiate()`。這套「盡量更新、更新失敗才重建」的模式，是需要在迴圈中反覆啟動結構相近但參數會變化的圖時的標準做法。

## 三、graphMemoryNodes + graphMemoryFootprint——把記憶體配置/釋放也變成圖的節點

```cuda
cudaGraphAddMemAllocNode(&allocNodeInput, graph, NULL, 0, &allocParams);   // 「配置記憶體」本身成為圖中的一個節點
// ...後續節點使用這塊記憶體...
cudaGraphAddMemFreeNode(&freeNodeInput, graph, &dependencies, count, dPtr);  // 「釋放記憶體」也是圖中的一個節點
```
延續 [[CUDA125-SMP-2Concepts-18-streamOrderedAllocation]] 介紹的 Stream-Ordered Allocator（`cudaMallocAsync`/`cudaFreeAsync`），CUDA Graphs 更進一步，讓**記憶體配置與釋放本身**也能成為圖結構中的節點（`cudaGraphAddMemAllocNode`/`cudaGraphAddMemFreeNode`），而不只是圖裡的 kernel 節點去使用一塊事先配置好的記憶體。這讓整個「配置 → 使用 → 釋放」的完整記憶體生命週期都能被編碼進圖結構本身，每次重複啟動這張圖時，記憶體的配置與釋放也會跟著自動重複執行。`graphMemoryFootprint` 進一步示範了這個機制底層的一項重要最佳化：圖內的記憶體配置節點，在多次重複啟動（甚至是不同圖之間）會**重用同一塊虛擬位址與實體記憶體**——只要前一次配置的記憶體已經在圖的執行序列中被釋放，下一次執行到配置節點時，驅動程式會嘗試重新使用同一塊虛擬位址範圍，而不是每次都另外申請新的位址空間，有效降低重複執行圖形時的虛擬位址空間與實體記憶體用量增長。

## 四、graphConditionalNodes——在圖結構內表達 if／while 邏輯

```cuda
cudaGraphConditionalHandle handle;
cudaGraphConditionalHandleCreate(&handle, graph);   // 建立一個「條件控制代碼」，供上游kernel寫入條件值

// 上游的一般kernel節點，負責把判斷結果寫入這個handle
cudaGraphNodeParams params = { cudaGraphNodeTypeKernel };
params.kernel.kernelParams = kernelArgs;   // kernelArgs包含了這個handle，kernel內會依邏輯設定其值
cudaGraphAddNode(&node, graph, NULL, 0, &params);

// 建立一個「條件節點」，依照handle目前的值決定是否執行其內部的子圖(body graph)
cudaGraphNodeParams cParams = { cudaGraphNodeTypeConditional };
cParams.conditional.handle = handle;
cParams.conditional.type   = cudaGraphCondTypeIf;    // 也支援cudaGraphCondTypeWhile等其他條件型態
cudaGraphAddNode(&node, graph, &node, 1, &cParams);
cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];   // 條件節點內部其實是一張獨立的子圖
cudaGraphAddNode(&bodyNode, bodyGraph, NULL, 0, &params);      // 把真正要有條件執行的kernel節點加進這張子圖
```
在條件節點問世之前，圖結構本身是靜態且無條件的——圖中每個節點每次啟動都一定會被執行，若要表達「依資料內容決定是否執行某段邏輯」這種動態控制流程，就必須退回到 host 端程式碼來做判斷（這會打斷圖執行、引入 host-device 往返）。`cudaGraphNodeTypeConditional` 這種**條件節點**，讓圖本身的結構能夠包含 `if`（`cudaGraphCondTypeIf`）或 `while` 等條件邏輯：條件節點內部實際上是一張獨立的「子圖（body graph）」，是否執行這張子圖，取決於一個由上游的一般 kernel 節點動態寫入的「條件控制代碼（conditional handle）」的值——這讓整個判斷與分支邏輯都能完全留在 GPU 端、留在圖結構內部完成，不需要 CPU 介入，是讓 CUDA Graphs 能夠表達更複雜、資料相依控制流程的關鍵擴充。

## 相關筆記

- [[CUDA125-SMP-2Concepts-18-streamOrderedAllocation]]（Stream-Ordered記憶體配置的基礎，graphMemoryNodes是其在圖結構中的進一步整合）
- [[CUDA125-SMP-3Features-03-cdpSimplePrint_cdpSimpleQuicksort]]（CDP也是一種讓GPU自主決定控制流程的機制，與圖條件節點相比：CDP是在kernel執行中動態啟動子kernel，而條件節點是在圖結構本身預先編碼好分支邏輯，兩者解決類似問題但設計哲學不同）
