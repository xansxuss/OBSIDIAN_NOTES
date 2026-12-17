---
title: 強化學習框架比較
source: https://github.com/DLR-RM/stable-baselines3
author:
published:
created: 2026-07-28
description: 八大主流強化學習框架（OpenAI Gym、SB3、Ray RLlib 等）的功能比較與適用場景。
categorization: AI_system/model_architecture/reinforcement_learning
tags:
  - 強化學習
  - OpenAI-Gym
  - Stable-Baselines3
  - Ray-RLlib
  - 框架比較
---

## 主流 RL 框架一覽

| 框架 | 開發者 | 特色 | 適用場景 |
|---|---|---|---|
| [OpenAI Gym](https://github.com/openai/gym) | OpenAI | 標準化環境介面，豐富內建環境 | 環境建立、算法驗證 |
| [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3) | DLR-RM | 高品質實作（PPO/SAC/TD3 等），PyTorch | 研究與部署的穩定基準 |
| [Ray RLlib](https://github.com/ray-project/ray/tree/master/rllib) | Anyscale | 分散式訓練，支援多種框架 | 大規模平行訓練 |
| [TF-Agents](https://github.com/tensorflow/agents) | Google | TensorFlow 生態，完整 pipeline | TF 環境整合 |
| [Dopamine](https://github.com/google/dopamine) | Google | 輕量、研究導向，專注 value-based | 學術研究 |
| [Acme](https://github.com/deepmind/acme) | DeepMind | 分散式架構，模組化設計 | 大規模分散式 RL |
| [Coach](https://github.com/IntelLabs/coach) | Intel Labs | 多演算法支援，視覺化工具 | 工業應用研究 |
| [PyTorch Lightning Bolts](https://github.com/Lightning-AI/lightning-bolts) | Lightning AI | 與 Lightning 整合，DQN/PPO | PyTorch Lightning 生態 |

## 框架選擇建議

```
快速上手入門
    → Stable Baselines3（文件完整，代碼簡潔）

大規模平行/分散式訓練
    → Ray RLlib

研究自訂算法
    → Acme（DeepMind）或 Dopamine

與 TensorFlow 整合
    → TF-Agents

與 PyTorch Lightning 整合
    → PyTorch Lightning Bolts
```

## 演算法支援對照

| 演算法 | SB3 | RLlib | TF-Agents |
|---|---|---|---|
| DQN | ✅ | ✅ | ✅ |
| PPO | ✅ | ✅ | ✅ |
| SAC | ✅ | ✅ | ✅ |
| TD3 | ✅ | ✅ | ❌ |
| A3C/A2C | ✅ | ✅ | ✅ |
| DDPG | ✅ | ✅ | ✅ |

## 相關筆記

- [[Reinforcement_learning/MadMario|MadMario DQN 範例]]
- [[Reinforcement_learning/Reinforcement_learning_algorithms|RL 演算法詳解]]
- [[Reinforcement_learning/Reinforcement_learning_logic|RL 核心邏輯]]
