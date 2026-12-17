---
title: Object Tracking：物件偵測結合 ByteTrack 追蹤
source: https://medium.com/tech-blogs-by-nest-digital/object-tracking-object-detection-tracking-using-bytetrack-0aafe924d292
author: Atri Saxena
published: 2023-11-07
created: 2026-10-21
description: 說明 ByteTrack 如何關聯「幾乎每一個」偵測框（含低分框）改善多目標追蹤，並以 YOLOv8 + Supervision 做車輛追蹤與計數。
categorization: computer_vision/ByteTrack
aliases:
  - "Object_Tracking_using_ByteTrack"
tags:
  - 物件追蹤
  - MOT
  - ByteTrack
  - 資料關聯
  - YOLOv8
  - Supervision
  - 車流計數
---

## 文章重點

- 一句話：ByteTrack 不只用高分偵測框做追蹤，而是把**低分框也納入關聯**，藉此找回被遮擋的目標、減少斷掉的軌跡。
- 作者以 [[YOLOV8]] 當偵測器、Supervision 套件載入 ByteTrack，示範車輛追蹤與進出計數。

## 多目標追蹤（MOT）

- 任務：影片每一幀都要偵測物件並給 Object ID，下一幀同一個物件必須維持同一個 ID。
- 常見 MOT 演算法：SORT、[[Deep_Sort]]、StrongSORT、[[ByteTrack]]。
- 物件追蹤的做法分類：

| 方法 | 依據 |
| --- | --- |
| Feature-based | 顏色、形狀、紋理等特徵 |
| Template Matching | 預先定義的模板，在每幀中比對 |
| Correlation-based | 計算目標與後續幀候選區域的相似度 |
| Deep learning-based | 以大量資料訓練的神經網路做偵測與追蹤 |

## 既有 MOT 的兩個問題

1. **丟掉低分框**：多數方法用門檻濾掉低分偵測框，但低分框常代表**被遮擋的真實物件**。濾掉會造成漏檢與軌跡斷裂。
   - 論文範例：同一目標的分數從 0.8 → 0.4 → 0.1，照門檻過濾，這條軌跡就消失了。
2. **全收又會多出誤檢**：把所有框都納入，背景誤檢也會跟著進來。
   - 解法：低分框與既有 tracklet 的**相似度**，足以區分「真實物件」與「背景」。能被運動預測框配對上的低分框，就是被遮擋的物件；配對不到的就是背景，直接移除。

## 資料關聯（Data Association）

資料關聯是 MOT 的核心：先算 tracklet 與偵測框的**相似度**，再依相似度**配對**。

### 相似度線索

| 線索 | 做法 | 適用 |
| --- | --- | --- |
| 位置 / 運動 | [[Kalman_Filter]] 預測下一幀位置，再算與偵測框的 IoU（SORT 的做法） | 短距離配對 |
| 外觀 | Re-ID 特徵的 cosine similarity（[[Deep_Sort]] 另外用一個深度模型） | 長時間遮擋後重新認出 |

### 配對策略

- 方法：[[Hungarian_Algorithm]] 或 Greedy assignment。
- SORT：一次配對完成。
- DeepSORT：cascade matching，先配最近有更新的 tracker，再配丟失較久的。

## BYTE 演算法

輸入：影片、偵測器 `Det`、偵測分數門檻；輸出：每幀的框與 ID。

1. 偵測器輸出每幀的框與分數，依門檻拆成 `Det_high` 與 `Det_low`。
2. 以 Kalman filter 預測所有現有 track 在當前幀的位置。
3. **第一次關聯**：`Det_high` 對 track，用 IoU 或 Re-ID 相似度配對。
4. **第二次關聯**：`Det_low` 對「第一次沒配到的 track」，用運動相似度（IoU）配對。
5. 兩次都沒被配到的低分框視為背景，丟棄。

> [!note] 補充（來自 ByteTrack 論文，原文章未詳述）
> 第一次沒配到的高分框會用來**建立新 track**；沒配到的 track 會先標成 lost 並保留一段時間，之後才刪除。第二次關聯只用 IoU，原因是低分框常被遮擋或模糊，外觀特徵不可靠。

- 特點：BYTE 只是一種**關聯策略**，可搭配不同的相似度與配對方法，彈性高。
- 文章引述成績：MOTA 76.6，高於 SORT 的 74.6 與 DeepSORT 的 75.4。

## 實作：YOLOv8 + ByteTrack 車輛追蹤與計數

- 偵測器：Ultralytics YOLOv8（COCO 預訓練權重）。
- 追蹤與視覺化：Roboflow Supervision（提供 ByteTrack、標註、計數）。
- 效果：每台新車指派 ID，標示類別名稱與信心分數，並統計進、出的車流量。
- 文章的執行指令：

```bash
python sv_bytetracker_yolo.py \
  --source_weights_path yolov8m.pt \   # YOLOv8 權重（medium 版）
  --source_video_path test_video.mp4 \ # 輸入影片
  --target_video_path test_pred.mp4 \  # 輸出標註後的影片
  --confidence_threshold 0.1           # 偵測信心門檻，刻意設很低
```

- 重點：`--confidence_threshold 0.1` 設得很低，是為了**讓低分框進入追蹤器**，BYTE 才有低分框可以做第二次關聯；若偵測器端就用 0.5 以上濾掉，ByteTrack 的優勢就用不上。
- 原文可移除程式內的類別過濾，改追蹤其他類別。
- 抓取到的頁面沒有包含 `sv_bytetracker_yolo.py` 的程式碼本身。

> [!note] 補充：最小範例（非原文，未在此環境執行驗證）
> 下面是依 Ultralytics 與 Supervision 常見用法寫的骨架，參數名稱請以你安裝的版本為準。

```python
import supervision as sv
from ultralytics import YOLO

model = YOLO("yolov8m.pt")       # 載入偵測模型
tracker = sv.ByteTrack()         # 建立 ByteTrack 追蹤器（內部維護各 track 的狀態）

# 逐幀產生偵測結果；conf 設低，讓低分框也能進入追蹤器
for result in model("test_video.mp4", conf=0.1, stream=True):
    detections = sv.Detections.from_ultralytics(result)  # 轉成 Supervision 的格式
    detections = tracker.update_with_detections(detections)  # 做 BYTE 關聯，回傳帶 tracker_id 的偵測
    print(detections.tracker_id)  # 每個框對應的 Object ID
```

## 應用場景

- **車輛**：交通流量分析、逆向行駛偵測、路口車流。
- **產線**：產品計數與追蹤。
- **零售**：追蹤顧客動線、對哪些商品或類別有興趣、拿起多久、最後購買或放回。
- **顧客體驗**：偵測顧客找不到商品或停留過久的狀態。

## 總結

- MOT 常見方法有 SORT、DeepSORT、ByteTrack 等。
- ByteTrack 把低分偵測框一併納入追蹤。
- 資料關聯 = 算 tracklet 與偵測框的相似度 + 配對策略。
- 相似度：IoU（搭配 Kalman 預測）或 Re-ID；長時間遮擋時外觀相似度較有用。
- 配對策略：Hungarian algorithm。
- BYTE 先關聯高分框，再關聯低分框。

## 相關筆記

- [[ByteTrack]]、[[Strack]]
- [[Deep_Sort]]
- [[Kalman_Filter]]
- [[Hungarian_Algorithm]]
- [[YOLOV8]]
- [[高速影像追蹤FPS需求]]

## 參考資料

- ByteTrack: Multi-Object Tracking by Associating Every Detection Box（arXiv 2110.06864）
- SORT（arXiv 1602.00763）、DeepSORT（arXiv 1703.07402）
- Ultralytics：https://github.com/ultralytics/ultralytics
- Supervision：https://github.com/roboflow/supervision
