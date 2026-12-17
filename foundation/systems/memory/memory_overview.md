---
title: 記憶體主題總覽
source:
author:
published:
created: 2026-12-15
description: 串起 OS、硬體、系統設計與 C/C++ 層級記憶體筆記的總覽，說明各層只保留自己的視角
categorization: foundation/systems/memory
tags:
  - memory
  - overview
  - OS
  - hardware
  - memory-pool
  - MMIO
---

## 用途

記憶體相關筆記分散在多個目錄。為避免同一主題在不同層重複寫，各層只保留**該層的視角**，跨層比較則集中在本篇。

| 層級 | 目錄 | 視角 |
|---|---|---|
| 作業系統 | `foundation/OS/memory/` | 記憶體對齊等與程式語言結合的實作規則 |
| 硬體 | `foundation/hardware/memory/` | 硬體記憶體階層與參考資料 |
| 系統設計 | `foundation/systems/memory/` | 記憶體池、MMIO 等系統設計模式 |
| 邊緣 AI | `edge_AI/architecture/pinned_memory/` | 目前尚無筆記，待補 pinned memory 與 zero-copy 相關內容 |

## 各篇筆記

- [[foundation/OS/memory/C&CPP記憶體對齊]]：對齊邊界的定義、不對齊的代價，以及用編譯器指定或配置函式達成對齊。
- [[foundation/systems/memory/memory_pool/memory_pool]]：物件池的設計，以預先配置與歸還取代頻繁的 `new`/`malloc`，避免碎片化。
- [[foundation/systems/memory/MIMO/MMIO]]：把裝置暫存器映射到記憶體位址空間，讀寫需考慮 volatile 與不可快取屬性。
- `foundation/hardware/memory/reference.md`：目前只有參考連結，尚未整理成筆記。

## 心智圖

```mermaid
mindmap
  root((記憶體主題總覽))
    作業系統層
      記憶體對齊
        對齊邊界
        編譯器指定對齊
    系統設計層
      記憶體池
        預先配置
        常數時間取得物件
        避免碎片化
      MMIO
        裝置映射到位址空間
        volatile 與不可快取
    硬體層
      記憶體階層參考
    邊緣 AI 層
      pinned memory 待補
```
