---
title: 強化學習核心邏輯與作法
source: 
author: 
published: 
created: 2026-07-28
description: 強化學習的核心組件（環境、智能體、策略、價值函數）與基本訓練流程詳解，附 Q-learning 實作範例。
categorization: AI_system/model_architecture/reinforcement_learning
tags:
  - 強化學習
  - Q-learning
  - 環境
  - 策略
  - 價值函數
  - Python
---

## 強化學習核心組件

### 1. 環境（Environment）
提供智能體互動的場所，根據行動更新狀態並給予回報：
- **狀態（State）**：描述環境當前情況（數值、向量、圖像等）
- **回報（Reward）**：行動後的反饋數值
- **行動（Action）**：智能體可選擇的操作

### 2. 智能體（Agent）
學習在環境中選擇最優動作，目標是長期最大化回報。

### 3. 策略（Policy）
智能體在各狀態下選擇行動的規則：
$$\pi(s) \rightarrow \text{機率分佈 over } a$$

### 4. 價值函數（Value Function）

**狀態價值函數 V(s)**：從狀態 s 開始的預期回報：
$$V(s) = \mathbb{E}[R_t | S_t = s]$$

**行動價值函數 Q(s, a)**：在狀態 s 選擇動作 a 後的預期回報：
$$Q(s, a) = \mathbb{E}[R_t | S_t = s, A_t = a]$$

### 5. 回報（Return）
折扣累積回報（考慮時間因素）：
$$G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots$$

其中 $\gamma \in [0, 1]$ 為折扣因子。

---

## 訓練流程

```
1. 初始化環境與智能體
         ↓
2. 選擇行動（ε-greedy）
   ├── 探索（Exploration）：隨機選擇動作
   └── 利用（Exploitation）：選擇最大 Q 值動作
         ↓
3. 執行行動，獲得新狀態 s' 和回報 r
         ↓
4. 更新策略/價值函數
         ↓
5. 判斷是否終止 → 否則回到步驟 2
```

### ε-greedy 策略
$$a = \begin{cases} \text{隨機動作} & \text{以機率 } \epsilon \\ \arg\max_a Q(s, a) & \text{以機率 } 1 - \epsilon \end{cases}$$

---

## Q-learning 更新公式

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ R_{t+1} + \gamma \max_a Q(s_{t+1}, a) - Q(s_t, a_t) \right]$$

---

## Q-learning 實作範例（Python）

```python
import numpy as np
import random

# 定義 Q 表（5個狀態，5種行動）
Q = np.zeros((5, 5))

# 超參數
alpha = 0.1   # 學習率
gamma = 0.9   # 折扣因子
epsilon = 0.1 # 探索率

# 假設的回報表
reward = np.array([
    [-1, -1, -1, -1, -1],
    [-1,  0,  0, -1, 10],
    [-1,  0,  0, -1, -1],
    [-1, -1, -1, -1, -1],
    [-1, -1, -1,  0,  0]
])

# Q-learning 訓練循環
for episode in range(1000):
    state = 0  # 初始狀態
    while state != 4:  # 終止條件
        # ε-greedy 選擇動作
        if random.uniform(0, 1) < epsilon:
            action = random.randint(0, 4)  # 探索
        else:
            action = np.argmax(Q[state])   # 利用

        next_state = action
        r = reward[state, action]

        # 更新 Q 值（Bellman 方程）
        Q[state, action] += alpha * (r + gamma * np.max(Q[next_state]) - Q[state, action])
        state = next_state

print("最終 Q 表：")
print(Q)
```

---

## 應用場景

| 領域 | 範例 |
|---|---|
| 遊戲 AI | AlphaGo、Atari 遊戲 |
| 機器人控制 | 行走、抓取、機械臂操作 |
| 自駕車 | 路況決策、換道、停車 |
| 資源分配 | 資料中心冷卻、電網調度 |

## 相關筆記

- [[Reinforcement_learning/Reinforcement_learning_algorithms|RL 演算法詳解]]
- [[Reinforcement_learning/Reinforcement_learning_framework|RL 框架比較]]
- [[Reinforcement_learning/MadMario|MadMario DQN 範例]]
