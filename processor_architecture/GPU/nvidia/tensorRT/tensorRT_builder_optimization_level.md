---
title: TensorRT Builder Optimization Level 詳細說明
source: TensorRT 10.5 Performance Guide（Builder Performance）、TensorRT Release Notes、trtexec --help
created: 2026-12-17
tags:
  - TensorRT
  - 效能調校
  - engine-build
---

# TensorRT Builder Optimization Level 詳細說明

## 1. 概念

Builder optimization level（建構最佳化等級）是 **建置 engine 時** 的設定，控制 builder 為每一層搜尋 tactic（kernel 實作方式）的力度。builder 會評估候選 tactic 並挑選最快的一種。

- 等級越高：搜尋的 tactic 越多，建置時間越長，較有機會找到更快的 kernel。
- 等級越低：搜尋越少，建置越快，engine 效能可能較差。
- 預設值為 **3**，有效範圍為 **0 到 5**。
- 只影響建置階段，不改變推論 API 與 engine 的輸入輸出介面。
- 不決定精度。FP16、INT8 等精度要另外用 builder flag 或 precision 設定指定。

## 2. 設定方式

```cpp
// C++ (IBuilderConfig)
config->setBuilderOptimizationLevel(5);
```

```python
# Python
config = builder.create_builder_config()
config.builder_optimization_level = 5
```

```bash
# trtexec
trtexec --onnx=model.onnx --saveEngine=model.engine --builderOptimizationLevel=5
```

## 3. 等級比較

| 等級 | 建置時間 | Engine 效能 | 適用情境 |
|------|----------|-------------|----------|
| 0 | 最快 | 可能較差 | 開發、快速驗證模型能否轉換 |
| 1–2 | 較快 | 較保守 | 迭代開發、建置時間敏感的流程 |
| 3（預設） | 適中 | 適中 | 一般情況 |
| 4 | 長 | 可能更好 | 正式部署；level 5 不穩時的替代選項 |
| 5（最高） | 最長 | 可能更好（若找到更優 tactic） | 追求最佳推論效能 |

官方文件只給出大致趨勢，各等級之間的確切 tactic 差異未詳述，應以實測為準。

## 4. 實際影響與注意事項

- 提高等級 **不保證** 推論變快。builder 的計時結果受建置機器負載影響。
- 效益通常在卷積、矩陣乘法等計算密集的層較明顯。若瓶頸在記憶體頻寬或 CPU 端前後處理，提升有限。
- Dynamic shape 模型較高等級可能為 optimization profile 選出更合適的 kernel，仍需實測確認。
- **Level 5 偶有建置失敗**：release notes 記載會出現 `Skipping tactic 0x* due to exception Assertion index <= signedSize(shaders) failed`，此時改用 level 4。
- Engine 與建置它的 GPU 架構、TensorRT 版本綁定，換硬體或升級版本後需重建。
- 等級 4–5 的建置時間可能很長，CI 流程要調整逾時設定。

## 5. 實務策略

| 情境 | 建議 |
|------|------|
| 開發／快速驗證 | level 0，不使用 timing cache |
| 同一模型多次建置 | 序列化 timing cache 並重複使用 |
| 追求最佳效能 | level 5（失敗時改 4），搭配 timing cache |
| CI/CD | 將 timing cache 存為 artifact，每次建置時載入 |

建議流程：先以預設值 3 建立基準 → 量測延遲與吞吐量 → 逐步試 4、5 → 比較建置時間與效能增益，效益不明顯就不必花那麼長的建置時間。每次只改一個參數。

## 6. 心智圖

```mermaid
mindmap
  root((Builder Optimization Level))
    概念
      建置時 tactic 搜尋力度
      預設 3 範圍 0 到 5
      不影響精度
    設定方式
      C++ setBuilderOptimizationLevel
      Python builder_optimization_level
      trtexec builderOptimizationLevel
    等級
      0 最快建置
      3 預設平衡
      5 最長建置最可能最佳
    注意
      效能不保證提升
      level 5 偶有失敗改用 4
      engine 綁定 GPU 與版本
    策略
      開發用 0
      部署用 4 或 5
      搭配 timing cache
```

## 7. 相關筆記

- [[TRT1050-PF-Ch07-BuilderPerformance]]：官方 Builder Performance 章節（timing cache 與 optimization level）
- [[TRT1050-PF-Ch04-Optimization]]：推論最佳化策略
- [[trtexec_help]]：trtexec 完整參數說明

## 8. 來源

- `processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Performance/TRT1050-PF-Ch07-BuilderPerformance.md`
- `processor_architecture/GPU/nvidia/tensorRT/v10.5.0/ReleaseNotes/TRT1050-RN-Ch03-TensorRTRelease8XX.md`
- `processor_architecture/GPU/nvidia/tensorRT/trtexec_help.md`
