---
title: MadMario - PyTorch 強化學習範例
source: https://github.com/pytorch/tutorials/tree/main/intermediate_source/mario_rl_tutorial
author: PyTorch
published:
created: 2026-07-28
description: 用 PyTorch 實作 DQN 訓練 Mario 通關的完整強化學習範例教學。
categorization: AI_system/model_architecture/reinforcement_learning
tags:
  - 強化學習
  - DQN
  - PyTorch
  - Mario
  - 範例
---

## 資源

| 資源 | 說明 |
|---|---|
| [MadMario - PyTorch Tutorials](https://github.com/pytorch/tutorials/tree/main/intermediate_source/mario_rl_tutorial) | 官方 PyTorch RL 教學，DQN 訓練 Mario |

## 範例說明

**MadMario** 是 PyTorch 官方提供的強化學習入門範例：
- 環境：Super Mario Bros（使用 `gym-super-mario-bros` 套件）
- 演算法：**Double DQN（Deep Q-Network）**
- 架構：CNN 特徵提取 + Q-value 輸出

### 訓練流程
```
env.reset() → 觀察狀態 s
    ↓
Agent 選擇動作 a（ε-greedy）
    ↓
env.step(a) → 新狀態 s', 獎勵 r, done
    ↓
存入 Replay Buffer
    ↓
從 Buffer 抽樣，計算 TD target
    ↓
更新 Q-network（最小化 Bellman 誤差）
```

### 核心元件
- **Experience Replay**：打破樣本相關性，提升訓練穩定度
- **Target Network**：固定 target Q-value 計算，每隔 N 步同步
- **CNN 特徵提取**：處理像素輸入（84×84 灰階幀）

## 相關筆記

- [[Reinforcement_learning/Reinforcement_learning_framework|RL 框架比較]]
- [[Reinforcement_learning/Reinforcement_learning_algorithms|RL 演算法]]
- [[deployment/pytorch/Pytorch|PyTorch]]
