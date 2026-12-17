---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/segmentationTreeThrust
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/segmentationTreeThrust/kernels.cuh
author: NVIDIA
published:
created: 2026-12-11
description: 用平行化Boruvka最小生成樹演算法建構影像分割樹，每輪各頂點找最小權重邊、消除循環、壓縮群集，反覆直到收斂
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - MST
  - Boruvka
  - ImageSegmentation
  - Thrust
---

# 2_Concepts_and_Techniques/segmentationTreeThrust 原始碼解析

> 檔案：`kernels.cuh`。本範例用**平行化 Boruvka 最小生成樹（Minimum Spanning Tree, MST）演算法**建構影像的階層式分割樹（segmentation tree）——把影像看作一張圖（每個像素或區域是一個頂點，相鄰區域間的色彩差異是邊的權重），透過反覆合併權重最小的邊，由細到粗逐層產生多個解析度層級的影像分割結果（範例資料夾內的 `level_00.ppm` 到 `level_09.ppm` 正是這個分割樹不同層級的視覺化輸出）。

## 一、為什麼用 Boruvka 演算法——適合平行化的 MST 構建方式

最小生成樹有多種經典演算法：Kruskal（依權重排序後逐一嘗試加入邊）、Prim（從一個頂點逐步擴張）、**Boruvka**（每一輪讓**每個頂點同時**找出自己最便宜的連接邊，一次性合併多條邊）。Kruskal 和 Prim 本質上是序列演算法（下一步依賴前一步的狀態），而 Boruvka 的「每輪所有頂點同時各自決策」正好符合 GPU 大量執行緒平行處理的模式——這正是本範例選擇 Boruvka 而非其他 MST 演算法的原因。

## 二、每輪核心步驟：每個頂點各自找出最小權重邊的後繼節點

```cuda
__global__ void getSuccessors(const uint *verticesOffsets, const uint *minScannedEdges,
                              uint *successors, uint verticesCount, uint edgesCount) {
  uint tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < verticesCount) {
    // verticesOffsets配合minScannedEdges（事先用Thrust做過分段掃描min-scan）
    // 找出「這個頂點所有相鄰邊中，權重最小的那條邊」指向的頂點
    uint successorPos = (tid < verticesCount - 1) ? (verticesOffsets[tid + 1] - 1) : (edgesCount - 1);
    successors[tid] = minScannedEdges[successorPos];
  }
}
```
每個頂點都平行地找出自己的「最小權重邊所連接的另一端頂點」，記錄為自己的 `successor`（後繼）——這一步本身借助 Thrust 事先做好的**分段最小值掃描（segmented min-scan）**，把「在每個頂點自己的邊清單範圍內找最小值」這個子問題，轉換成一般的掃描操作完成，再次體現本系列善用 Thrust 現成平行基礎運算（scan/sort）組合出複雜演算法的設計模式。

## 三、消除循環——Boruvka 演算法平行化時的經典陷阱

```cuda
__global__ void removeCycles(uint *successors, uint verticesCount) {
  uint tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < verticesCount) {
    uint successor = successors[tid];
    uint nextSuccessor = successors[successor];
    if (tid == nextSuccessor) {       // 偵測到A→B、B→A互指的雙向循環
      if (tid < successor) {
        successors[tid] = tid;        // 用頂點編號大小打破對稱性，編號較小的一方自己當自己的後繼（代表它是這組的「根」）
      } else {
        successors[successor] = successor;
      }
    }
  }
}
```
如果頂點 A 認為「B 是我的最小權重邊目標」，同時頂點 B 也認為「A 是我的最小權重邊目標」（兩者互為對方的最小邊），會形成一個長度為 2 的循環（A→B→A）——這在建構樹狀結構時是不允許的（樹不能有環）。`removeCycles` 偵測這種雙向互指的情況，並用一個簡單規則（**比較頂點編號大小**）決定性地打破對稱性：編號較小的頂點把自己設為自己的後繼（代表這組合併後，較小編號的頂點晉升為這一小簇的「代表/根」節點），確保最終結構確實是樹而非含有循環的圖。這種「用一個與資料無關的確定性規則（如編號大小）打破平行演算法中的對稱性」思路，是平行圖演算法中處理「多個執行緒同時想要互相連接」這類競爭情境的常見手法。

## 四、反覆收縮頂點，逐層建構分割樹

後續的 `getRepresentatives`（找出每個頂點所屬群集的最終代表）、`calculateEdgesInfo`／`makeNewEdges`（把合併後的群集收縮成新的、規模更小的圖，重新計算群集之間的邊）等步驟，共同完成 Boruvka 演算法的一輪「收縮（contraction）」：這一輪找到的最小邊全部合併後，頂點數量大幅減少（理論上至少減半），圖變小後再重複整個流程（找最小邊 → 消除循環 → 收縮），直到只剩一個頂點（代表整張圖已合併成一棵樹）。**每一輪收縮後的頂點集合**正好對應影像分割樹的一個解析度層級——這也是範例資料夾內多個 `level_XX.ppm` 檔案的來源：層級 0 是原始最細緻的分割，層級越高代表經過越多輪 Boruvka 合併、分割區域越粗略。

## 相關筆記

- [[CUDA125-SMP-2Concepts-15-SortScan]]（本篇借助Thrust做分段掃描的基礎，與scan範例的Hillis-Steele掃描同屬掃描類平行基礎運算）
- [[CUDA125-SMP-2Concepts-13-particles]]（同樣是善用Thrust排序/掃描基礎運算拼裝出複雜空間/圖演算法的設計模式）
