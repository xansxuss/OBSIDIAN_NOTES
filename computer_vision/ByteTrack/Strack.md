---
title: STrack
source: https://arxiv.org/abs/2110.06864
author: Zhang et al.
published: 2021-10-13
created: 2026-11-05
description: ByteTrack 中的追蹤單元類別 STrack，管理單一目標的位置、ID、生命週期與卡爾曼濾波
categorization: computer_vision/ByteTrack
tags:
  - ByteTrack
  - STrack
  - multi-object-tracking
  - Kalman-filter
  - object-tracking
  - python
---

## STrack 的角色定位

在 [[ByteTrack]] 中，STrack 是**每個被追蹤物件的抽象單元**。整個追蹤流程分三階段：

1. **Detection** — YOLOv8 等偵測器產生 bbox + confidence score
2. **Matching** — STrack 與當前偵測做 IoU/Kalman 匹配
3. **Update / Life-cycle** — 匹配成功則更新，失敗則老化，超齡則刪除

---

## 核心資料結構

```python
class STrack:
    def __init__(self, tlwh, score, cls_id=None):
        self.tlwh = np.asarray(tlwh, dtype=np.float32)  # bbox: [x, y, w, h]
        self.score = score                               # detection confidence
        self.cls_id = cls_id                             # 類別 ID（可選）
        self.kalman_filter = KalmanFilter()              # 卡爾曼濾波器
        self.is_activated = False                        # 是否進入追蹤佇列
        self.track_id = 0                                # 唯一 ID
        self.frame_id = 0                                # 最近更新幀
        self.start_frame = 0                             # 初始幀
        self.age = 0                                     # 生命週期計數
        self.time_since_update = 0                       # 自上次更新經過幀數
```

### 欄位說明

| 欄位 | 說明 |
|---|---|
| `tlwh` | 左上角 (x,y) + 寬高，方便轉 tlbr 計算 IoU |
| `score` | 偵測信心值，用於匹配排序 |
| `kalman_filter` | 預測下一幀 bbox |
| `is_activated` | True = 已確認追蹤（非剛建立的 tentative） |
| `track_id` | 全程不變的唯一識別碼 |
| `age` / `time_since_update` | 生命週期控制與刪除判斷 |

---

## 核心方法

### `predict()` — 卡爾曼預測

```python
def predict(self):
    self.kalman_filter.predict()
    self.tlwh = self.kalman_filter.get_state()
    self.age += 1
    self.time_since_update += 1
```

內部卡爾曼公式（[[Kalman_Filter]]）：

$$\mathbf{x}_{t|t-1} = F \mathbf{x}_{t-1|t-1}$$
$$P_{t|t-1} = F P_{t-1|t-1} F^T + Q$$

### `update(detection)` — 匹配後更新

```python
def update(self, detection):
    self.frame_id = detection.frame_id
    self.time_since_update = 0      # 重置計數器
    self.age += 1
    self.is_activated = True

    self.kalman_filter.update(detection.tlwh)
    self.tlwh = self.kalman_filter.get_state()
    self.score = detection.score
```

### BBox 格式轉換

ByteTrack 內部常用兩種格式：

- **tlwh**: `[x, y, w, h]`（儲存格式）
- **tlbr**: `[x1, y1, x2, y2]`（IoU 計算格式）

$$x_1 = x,\quad y_1 = y,\quad x_2 = x+w,\quad y_2 = y+h$$

---

## 生命週期管理

```
建立 (tentative)
    │ 連續幾幀匹配成功
    ▼
確認 (confirmed)  ──────── 每幀 predict()
    │ time_since_update > max_age
    ▼
刪除 (deleted)
```

- 匹配成功 → `time_since_update = 0`（維持生命）
- 未匹配 → `time_since_update += 1`
- 超過 `max_age` → 刪除，不依賴 ReID

---

## 匹配策略中的角色

1. **第一輪（高分）**：活躍 STrack × high_det IoU 匹配 → 更新
2. **第二輪（低分）**：未匹配 STrack × low_det 再匹配 → 補洞（[[ByteTrack]] 核心）

## 相關筆記

- [[ByteTrack]] — 完整演算法流程
- [[Kalman_Filter]] — 狀態向量與預測/更新數學
- [[Hungarian_Algorithm]] — 指派問題求解
