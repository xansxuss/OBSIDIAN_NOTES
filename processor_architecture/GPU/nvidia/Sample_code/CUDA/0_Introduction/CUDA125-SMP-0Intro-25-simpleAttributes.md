---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleAttributes
source: cuda-samples-12.5/Samples/0_Introduction/simpleAttributes/simpleAttributes.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範Ampere架構起的L2快取常駐(persisting L2 cache)機制，用cudaAccessPolicyWindow+cudaStreamSetAttribute指定熱點資料優先留在L2
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - PersistingL2Cache
  - cudaAccessPolicyWindow
  - MemoryHierarchy
---

# 0_Introduction/simpleAttributes 原始碼解析

> 檔案：`simpleAttributes.cu`。示範 **Ampere 架構（Compute Capability 8.0）起**引入的 **L2 快取常駐（persisting L2 cache）**機制——讓程式設計者能明確告知硬體「這塊特定的裝置記憶體區域是熱點資料，請優先保留在 L2 快取中，不要被其他資料的存取擠出去」，是對記憶體層級更細粒度的控制手段，與既有筆記 `processor_architecture/GPU/nvidia/CUDA/memory_hierarchy` 系列相互補充。

## 一、問題背景——L2 快取的爭奪

一般情況下，L2 快取的內容由硬體依照**存取近時性（recency）**自動管理（類似 LRU），所有 kernel 共用同一個 L2 快取空間，彼此競爭。若程式中有一塊資料被**非常頻繁地重複存取**（例如一個反覆被所有執行緒讀取的小型查表資料），但 kernel 同時又存取了一塊遠大於 L2 容量的資料（本範例中的 `bigData`），一般的 LRU 策略可能讓這塊熱點小資料被大資料的存取流量不斷擠出 L2 快取，即使它本該長期留在快取中受益。Persisting L2 機制讓程式設計者能明確劃出一塊「優先常駐」的記憶體區域，不受其他資料存取流量的排擠影響。

## 二、cudaDeviceSetLimit——啟用並設定可用的常駐容量

```cuda
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, deviceProp.persistingL2CacheMaxSize);
```
必須先用 `cudaDeviceSetLimit()` 設定「整個裝置總共允許多少 L2 容量被用於常駐」——`deviceProp.persistingL2CacheMaxSize` 是硬體回報的上限值（若此值為 0，代表裝置不支援此特性，範例會提前退出）；本範例直接設到硬體允許的最大值。

## 三、cudaAccessPolicyWindow——描述「哪塊記憶體、用什麼策略」

```cuda
cudaAccessPolicyWindow accessPolicyWindow;
accessPolicyWindow.base_ptr = (void *)dataDevicePointer;        // 這塊「熱點」資料的起始位址
accessPolicyWindow.num_bytes = dataSize * sizeof(int);           // 這塊資料的大小
accessPolicyWindow.hitRatio = 1.f;                               // 命中時套用hitProp的機率（1.0=全部）
accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;        // 命中時：常駐留在L2
accessPolicyWindow.missProp = cudaAccessPropertyNormal;           // 未命中（視窗外的存取）：一般策略
```
`cudaAccessPolicyWindow` 結構體描述一個「存取策略視窗」——`base_ptr`／`num_bytes` 劃定記憶體位址範圍（本範例指向 `dataDevicePointer`，即前述的小塊熱點資料，刻意配置成 `deviceProp.l2CacheSize / 4` 大小，確保遠小於 L2 容量，適合全部常駐），`hitProp = cudaAccessPropertyPersisting` 告知硬體對這塊範圍內的存取要常駐在 L2；相對地，另一塊刻意配置成 `l2CacheSize * 4`（遠大於L2容量）的 `bigDataDevicePointer`（程式中稱為 `trash`／`bigData`）完全不在這個視窗範圍內，其存取沿用一般快取替換策略——這塊大資料的大量存取流量正是用來**測試**常駐視窗是否真的能保護 `dataDevicePointer` 不被擠出 L2 的壓力來源。

## 四、cudaStreamSetAttribute——把策略視窗套用到 stream

```cuda
cudaStreamAttrID streamAttrID = cudaStreamAttributeAccessPolicyWindow;
cudaStreamAttrValue streamAttrValue;
streamAttrValue.accessPolicyWindow = accessPolicyWindow;
cudaStreamSetAttribute(stream, streamAttrID, &streamAttrValue);
```
Persisting L2 的設定是**附加在 stream 上**的屬性（而非附加在單一 kernel 或單一記憶體配置上）——`cudaStreamSetAttribute()` 把剛才建構好的 `accessPolicyWindow` 設定值，套用到某個特定 `cudaStream_t`；之後在這個 stream 中啟動的 kernel，只要存取到視窗範圍內的記憶體，就會套用指定的快取策略。這個設計讓同一塊記憶體可以在不同 stream 的脈絡下套用不同的快取優先策略。

## 五、cudaCtxResetPersistingL2Cache——重置，避免殘留影響

```cuda
cudaCtxResetPersistingL2Cache();  // 清除「之前可能已標記為常駐」的快取行狀態
```
在真正啟動測試 kernel 之前呼叫，確保先前任何可能殘留的常駐標記被清除、重新開始，避免歷史狀態影響這次量測的公平性——這在撰寫效能實驗/基準測試程式時是常見的「重置環境狀態」慣例。

## 相關筆記

- `processor_architecture/GPU/nvidia/CUDA/memory_hierarchy`（既有筆記，GPU記憶體層級概念）
- `processor_architecture/GPU/nvidia/CUDA/Bank_Conflict_記憶庫衝突.md`（既有筆記，另一種記憶體層級最佳化技巧對照）
