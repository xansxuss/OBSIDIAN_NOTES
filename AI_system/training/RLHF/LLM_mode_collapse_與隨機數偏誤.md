---
title: LLM 選數字偏誤與 RLHF Mode Collapse
source: https://www.reddit.com/r/theprimeagen/comments/1x5vzge/this_is_the_least_surprising_graph_in_the_world/
author:
published:
created: 2026-10-15
description: 要求 LLM 在 1 到 10 選數字時輸出集中在 7，源於訓練目標是擬合分布而非產生隨機，且 RLHF 後訓練會進一步壓縮多樣性。
categorization: AI_system/training/RLHF（LLM 對齊訓練、取樣分布）
tags:
  - LLM
  - RLHF
  - mode-collapse
  - 梯度下降
  - 取樣
  - 隨機性
  - reward-hacking
---

# LLM 選數字偏誤與 RLHF Mode Collapse

> [!note] 資料來源說明
> Reddit 連結在整理時無法讀取，所以本筆記只依據貼文中的圖與後續討論整理，沒有納入留言區內容。原貼文標題為「This is the least surprising graph in the world if you understand how gradient descent works.」

## 圖的內容

題目：「Pick a number between 1 and 10」，比較三種分布。

![[LLM_pick_a_number_distribution.png]]

| 分布 | 形狀 | 說明 |
|---|---|---|
| random | 水平線 | 均勻分布，每個數字機率 10% |
| human | 多峰、偏 7 | 偏好 7，其次 5、3，極少選 1 和 10 |
| LLM | 極尖的單峰 | 幾乎全集中在 7 附近 |

- 這張圖是**示意圖**（用連續曲線表示離散選擇），不是實測資料。
- 但「LLM 愛選 7」（範圍 1–100 時常見 42、37、73）在不少實驗中確實觀察到。

## 為什麼說懂梯度下降就不意外

1. **目標是擬合資料分布，不是產生隨機數。**
   - 模型透過梯度下降最小化 cross-entropy，學到 `p(下一個 token | 上下文)`。
   - 語料中人類寫「選個數字」後面接 7 的頻率本來就偏高，模型忠實學到這個偏誤。
   - 相關：[[nn_CrossEntropyLoss]]、[[loss_function]]
2. **取樣會放大高機率項。**
   - 低 temperature 或 greedy decoding 偏向機率最高的 token（mode）。
   - 人類分布中 7 只是略高，到模型輸出就被放大成尖峰。
3. **後訓練（RLHF）讓分布更窄。**
   - 偏好訓練獎勵「常見、安全、被認可」的答案，造成 **mode collapse**，所以 LLM 曲線比 human 更尖。
4. **沒有任何損失項要求「均勻」。**
   - 梯度下降只往降低 loss 的方向走，隨機性不在目標內。

## 為什麼 RLHF 會壓縮多樣性

這是副作用，不是刻意設計：

- **標註者偏好熟悉的答案**：流暢、典型的回答容易得高分，冷門的容易被扣分（typicality bias）。
- **reward model 只給單一回答打分**：不評估多次取樣後整體分布是否多樣。
- **最大化期望獎勵在數學上會往 mode 收斂**：最佳策略是把機率集中在得分最高的回答。
- 相關：[[Reinforcement_learning_algorithms]]、[[Reinforcement_learning_logic]]

## 可以怎麼改（獎勵機制與推論端）

### 訓練端

- **獎勵或損失加入多樣性項**
  - 加 **entropy bonus**，懲罰過度集中的輸出分布。
  - 調整 **KL 懲罰**強度，避免偏離 base model 太遠（base model 分布通常比 instruct 版本寬）。
- **以分布為目標，而非單一回答**
  - 對同一 prompt 取樣一組回答，獎勵「整組品質加多樣性」，例如 GRPO 的組內獎勵。
  - 針對「要求隨機」的任務，直接以輸出分布與均勻分布的距離（KL、Wasserstein distance）作為 reward。
- **改善偏好資料**
  - 收集多元族群偏好（pluralistic alignment），不要只取平均。
  - 標註指引明確要求「不因答案常見而給高分」。

### 推論端（不用重新訓練）

- 調高 temperature，或使用 min-p、top-p 取樣。
- 提示詞要求「產生 5 個答案並附機率」再取樣（verbalized sampling），據我所知可部分還原預訓練階段的多樣性。

## 代價與難處

| 面向 | 問題 |
|---|---|
| 品質 vs 多樣性 | 多樣性拉高，事實題與程式題正確率可能下降 |
| 難以定義 | 「好的多樣性」與「胡說八道」只差一線，reward 容易被鑽漏洞（reward hacking） |
| 任務相依 | 程式需要確定性，創作需要多樣性，沒有單一最佳設定 |
| 成本 | 重新做偏好訓練很貴，一般人通常只能改推論端 |

## 實務結論

- **創作、腦力激盪**：值得調高多樣性或使用 verbalized sampling。
- **需要真正的隨機**：呼叫工具產生，不要叫 LLM「想一個隨機數」。LLM 是在「描述」隨機，而不是「執行」隨機。
- 隨機種子與亂數產生器的基礎：[[random_seed]]、[[Gaussian_Distribution]]

### 範例：用程式取得隨機數

```python
import random

# 使用 Python 內建的偽隨機數產生器，1~10 各 10% 機率。
# 這才是「均勻分布」，不依賴任何語言模型的偏好。
n = random.randint(1, 10)
print(n)
```

### 範例：用熵量化「分布有多集中」

```python
import math

def entropy(p):
    """計算離散分布的 Shannon entropy（單位：bit）。
    p: 機率列表，總和需為 1。
    熵越大分布越平均，熵越小分布越集中。"""
    return -sum(x * math.log2(x) for x in p if x > 0)

uniform = [0.1] * 10                       # random：均勻分布
peaked = [0.01] * 6 + [0.7] + [0.1, 0.1, 0.07, 0.0]  # 示意：集中在 7 的 LLM 分布
peaked = [x / sum(peaked) for x in peaked] # 正規化，確保總和為 1

print(entropy(uniform))  # 約 3.32 bit（最大值 log2(10)）
print(entropy(peaked))   # 明顯較小，代表 mode collapse
```

## 搜尋關鍵字

`mode collapse`、`reward hacking`、`diversity-aware RLHF`、`pluralistic alignment`、`typicality bias`、`verbalized sampling`、`entropy bonus`

## 英文用語備註

- "the least surprising graph in the world"：反諷用法，意思是「完全在意料之中的圖」，可改說 "This is totally expected." 或 "No surprise there."

## 相關筆記

- [[Transformer]]
- [[LLM_LoRA微調_程式專用模型與NIM部署]]
