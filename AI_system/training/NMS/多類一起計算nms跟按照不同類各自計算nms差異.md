---
title: Class-wise NMS vs Class-agnostic NMS 差異比較
source: 
author: 
published: 
created: 2026-11-05
description: 解析物件偵測中多類一起計算 NMS（class-agnostic）與按類各自計算 NMS（class-wise）的核心差異與適用場景。
categorization: AI_system/training/NMS
tags:
  - NMS
  - 物件偵測
  - Class-wise-NMS
  - Class-agnostic-NMS
  - 後處理
  - PyTorch
---

## 兩種 NMS 方法定義

| 方法 | 說明 |
|---|---|
| **Class-wise NMS** | 每個類別分開做一次 NMS（最常見） |
| **Class-agnostic NMS** | 所有類別的框混在一起做一次 NMS，不管是狗還是貓 |

**核心差異：是否允許不同類別的 box 相互抑制（suppression）**

---

## 行為對比

### Class-wise NMS

- 貓 vs 狗 的框**互不干涉**
- 適合多類物件明顯不同的場景（行人、車輛、交通號誌）

### Class-agnostic NMS

- 不同類別的 box 可能互相壓制
- 常用於只關心最顯著目標的任務（top-1 物件偵測）

---

## 實際例子

```
dog_1: score=0.95
cat_1: score=0.93  (IoU with dog_1 = 0.7)

Class-wise NMS  → 兩者都保留（不同類）
Class-agnostic  → 只保留 dog_1（高 IoU → 壓掉 cat_1）
```

---

## 適用場景建議

| 應用場景 | 建議方法 | 原因 |
|---|---|---|
| 多類別偵測（COCO, Pascal VOC） | Class-wise NMS | 可保留相同區域中不同物件 |
| 單類別模型（如人臉偵測） | Class-agnostic NMS | 不需分類別壓制 |
| 類別高度相似（細分類） | Class-agnostic + 類別加權 | 避免過多重複輸出 |
| 僅關心 top-k 物件 | Class-agnostic NMS | 關注最強信心框 |

---

## 實作（PyTorch）

```python
from torchvision.ops import batched_nms

# Class-wise NMS（Torchvision 內建）
keep = batched_nms(boxes, scores, labels, iou_threshold=0.5)

# Class-agnostic NMS（全部設同一類別）
labels_zero = torch.zeros_like(labels)
keep = batched_nms(boxes, scores, labels_zero, iou_threshold=0.5)
```

---

## 注意事項

**多標籤問題（multi-label NMS）**  
若一個框有多個類別標籤（sigmoid 而非 softmax），class-wise NMS 會讓同一 box 重複出現，需額外處理（保留最大分數那個類別）。

**Class-agnostic 類別多時損失多樣性**  
高分框集中在某類時，其他類別框容易被壓掉。

---

## 延伸：Hybrid NMS

類別加權 IoU，對相似類別之間互壓更嚴格：

```pseudo
adj_iou = IoU * similarity(c1, c2)
```

對有樹狀結構的類別（如 COCO-stuff）特別有效。

---

## 總結比較

| 項目 | Class-wise NMS | Class-agnostic NMS |
|---|---|---|
| 不同類別互壓？ | ❌ 否 | ✅ 是 |
| 可保留同區不同物件？ | ✅ | ❌ |
| 多類場景表現 | ✅ | ⚠️ 可能不穩 |
| 單類 / top-k 場景 | ⚠️ 重複 | ✅ 簡單 |

---

## 相關筆記

- [[model_architecture/YOLO/YOLOv8_yaml架構詳解|YOLOv8（使用 Class-wise NMS）]]
- [[model_architecture/YOLO/YOLOX架構詳解|YOLOX（SimOTA 標籤分配）]]
- [[training/loss_function|損失函數整理]]
