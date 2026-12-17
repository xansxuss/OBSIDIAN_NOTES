---
title: 強化學習參考資源
source: https://github.com/DLR-RM/stable-baselines3
author:
published:
created: 2026-07-28
description: 強化學習機器人應用與 Stable-Baselines3 框架的參考連結。
categorization: AI_system/model_architecture/reinforcement_learning
tags:
  - 強化學習
  - Stable-Baselines3
  - 機器人
  - 參考資源
---

## 參考連結

| 資源 | 說明 |
|---|---|
| [RL for Robotics](https://www.reddit.com/r/reinforcementlearning/comments/pg7c1b/what_are_some_good_resources_to_learn_rl_for/) | Reddit 討論：學習機器人 RL 的資源推薦 |
| [Stable-Baselines3 GitHub](https://github.com/DLR-RM/stable-baselines3) | 高品質 RL 演算法實作，基於 PyTorch |

## Stable-Baselines3 快速入門

```python
from stable_baselines3 import PPO
import gym

env = gym.make("CartPole-v1")
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)

obs = env.reset()
for _ in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    if done:
        obs = env.reset()
```

## 相關筆記

- [[Reinforcement_learning/Reinforcement_learning_framework|RL 框架比較]]
- [[Reinforcement_learning/MadMario|MadMario DQN 範例]]
