---
title: 強化學習演算法總整理
source: 
author: 
published: 
created: 2026-07-28
description: 強化學習各類演算法詳解，含值迭代、策略梯度、Actor-Critic、模型基方法、MARL 等。
categorization: AI_system/model_architecture/reinforcement_learning
tags:
  - 強化學習
  - Q-learning
  - DQN
  - PPO
  - Actor-Critic
  - MARL
  - 演算法
---

## 演算法分類總覽

```
強化學習演算法
├── 值迭代方法（Value-based）
│   ├── Q-learning
│   ├── SARSA
│   └── DQN / Double DQN
├── 策略梯度方法（Policy Gradient）
│   ├── REINFORCE
│   ├── Actor-Critic (A2C/A3C)
│   └── PPO / TRPO
├── 深度強化學習（Deep RL）
│   ├── DDPG（連續動作空間）
│   └── TD3（DDPG 改進版）
├── 模型基方法（Model-based）
│   └── MCTS（蒙地卡羅樹搜索）
├── 演化策略（ES）
│   └── CMA-ES
├── 逆強化學習（IRL）
├── 多智能體 RL（MARL）
│   └── MADDPG / CTDE
└── 元強化學習（Meta-RL）
```

---

## 1. 值迭代方法（Value-based）

### Q-learning
無模型、離線（off-policy）學習，更新 Q 值：

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ R_{t+1} + \gamma \max_a Q(s_{t+1}, a) - Q(s_t, a_t) \right]$$

- $\alpha$：學習率
- $\gamma$：折扣因子（未來回報的權重）

### SARSA（State-Action-Reward-State-Action）
與 Q-learning 類似，但為 on-policy（根據實際選擇的動作更新）：

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ R_{t+1} + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \right]$$

| 比較 | Q-learning | SARSA |
|---|---|---|
| 學習策略 | Off-policy | On-policy |
| 更新依據 | 最大 Q 值動作 | 實際選擇的動作 |
| 安全性 | 較積極 | 較保守 |

### Deep Q-Network (DQN)
以深度神經網路逼近 Q 函數，解決高維輸入問題（如圖像）：
- **Experience Replay**：打破樣本相關性
- **Target Network**：固定 target Q-value，每隔 N 步同步

---

## 2. 策略梯度方法（Policy Gradient）

### REINFORCE
蒙地卡羅策略梯度：
$$\nabla J(\theta) = \mathbb{E}\left[ \nabla \log \pi_\theta(a_t | s_t) \cdot G_t \right]$$

### Actor-Critic
同時使用 Actor（選動作）與 Critic（估值）兩個網路：

- **Actor 更新**：$\theta_{actor} \leftarrow \theta_{actor} + \alpha \nabla \log \pi_\theta(a_t|s_t) \cdot \delta_t$
- **Critic 更新**：$\delta_t = R_{t+1} + \gamma V(s_{t+1}) - V(s_t)$（Advantage）

### PPO（Proximal Policy Optimization）
基於 TRPO 的改進，限制每次更新範圍以穩定訓練：
- 比 TRPO 計算更高效
- 目前最廣泛使用的 Policy Gradient 方法

---

## 3. 深度強化學習

### DDPG（Deep Deterministic Policy Gradient）
連續動作空間的 Q-learning + Actor-Critic 結合：
- 使用目標網路 + 經驗回放

### TD3（Twin Delayed DDPG）
DDPG 的改進，解決高變異性問題：
- **雙重 Q-network**：降低高估 Q 值的問題
- **延遲更新**：Actor 更新頻率低於 Critic

---

## 4. 模型基方法

### MCTS（蒙地卡羅樹搜索）
1. **選擇**：根據 UCT 策略選路徑
2. **擴展**：擴展新節點
3. **模擬**：隨機 rollout
4. **回溯**：更新統計資訊

應用：AlphaGo、棋類遊戲

---

## 5. 多智能體 RL（MARL）

| 方法 | 說明 |
|---|---|
| CTDE | 集中訓練、分散執行 |
| Independent Q-learning | 各智能體獨立學習 |
| MADDPG | 多智能體 DDPG，支援合作/競爭 |

---

## 6. 其他進階方法

| 方法 | 說明 |
|---|---|
| **逆強化學習（IRL）** | 從示範行為推斷回報函數，用於模仿學習 |
| **元強化學習（Meta-RL）** | 快速適應新任務，「學如何學」 |
| **CMA-ES** | 演化策略，適合高維最佳化 |
| **MPC** | 模型預測控制，結合 RL 與最佳化 |
| **Self-Play** | 自我對抗學習，AlphaGo 採用 |

## 相關筆記

- [[Reinforcement_learning/Reinforcement_learning_logic|RL 核心邏輯]]
- [[Reinforcement_learning/Reinforcement_learning_framework|RL 框架比較]]
- [[Reinforcement_learning/MadMario|MadMario DQN 範例]]
