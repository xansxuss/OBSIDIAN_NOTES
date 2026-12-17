---
title: "CUDA C Best Practices Guide Ch01 - Preface"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#preface"
author: ""
published: ""
created: 2026-11-07
description: "Best Practices Guide 導言：APOD 設計循環（Assess/Parallelize/Optimize/Deploy）與應用程式評估方法。"
categorization: "GPU/CUDA/最佳實踐"
tags:
  - CUDA
  - BestPractices
  - APOD
  - 效能調校
  - 開發方法論
---

## 1.1 本指南適用對象

需具備 C++ 閱讀能力，以及以下基礎知識：
- [[CUDA-Programming-Guide-01-Introduction]]：CUDA 平台概覽
- CUDA C++ Programming Guide（完整語言參考）
- CUDA Toolkit Reference Manual（API 參考）

---

## 1.2 APOD 設計循環

Best Practices Guide 的核心方法論：**Assess → Parallelize → Optimize → Deploy**，是一個持續循環的迭代過程。

```
        ┌─────────────────────────────────────────┐
        │                                         ▼
  Assess → Parallelize → Optimize → Deploy ──────┘
  （評估）    （平行化）    （最佳化）  （部署）
```

### 1.2.1 Assess（評估）

找出程式中佔用最多執行時間的 **hotspot**，評估是否適合 GPU 加速：

- 使用 **Amdahl's Law**（強擴展）：加速比上限 = 1 / (1 - P)，P 為可平行化比例
- 使用 **Gustafson's Law**（弱擴展）：當問題規模隨資源增長時，加速效益更大
- 確認運算密集度（Arithmetic Intensity）= FLOP / Memory bytes

### 1.2.2 Parallelize（平行化）

選擇平行化策略：

| 方式 | 說明 | 範例 |
|------|------|------|
| **GPU 優化函式庫** | 最快，幾乎免修改 | cuBLAS、cuFFT、Thrust |
| **平行化編譯器指示** | 少量修改 | OpenACC、OpenMP |
| **CUDA C++ 重寫** | 完全掌控 | 自訂 kernel |

### 1.2.3 Optimize（最佳化）

每輪平行化完成後進行效能分析，重點：
- **記憶體存取效率**（最重要）
- **執行配置**（block/grid 大小）
- **指令效率**

> 優化是循環的：測量 → 找瓶頸 → 修正 → 測量。

### 1.2.4 Deploy（部署）

- 效能提升通常可在初步修改後就部署，不必等到完美
- 部署後繼續下一輪 APOD 循環
- 目標是持續將加速效果交付給使用者

---

## 1.3 推薦閱讀順序

新手應**依序閱讀**全文；老手可作為參考手冊查詢。部分主題會在不同章節中重複出現（以不同角度探討）。

---

## 1.4 評估應用程式

關鍵問題：
1. **哪些函式最耗時？** → 用 profiler 找 hotspot
2. **這些函式有多少資料平行性？** → 決定 GPU 加速潛力
3. **資料傳輸成本是否划算？** → 計算 Arithmetic Intensity

> **經驗法則**：若函式佔總執行時間 < 10%，即使加速 10x 也只改善 ~9%。先攻佔大頭。

---

## 相關章節

- [[CUDA-BestPractices-03-ApplicationProfiling]]：如何 profile 找 hotspot
- [[CUDA-BestPractices-08-PerformanceMetrics]]：量測效能指標
- [[CUDA-Programming-Guide-05-PerformanceGuidelines]]：Programming Guide 效能指引
