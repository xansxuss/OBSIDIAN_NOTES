---
title: "Pruning Ultralytics YOLO Models with NVIDIA Model Optimizer"
source: "https://y-t-g.github.io/tutorials/yolo-prune/"
author: "Mohammed Yasin"
published: 2025-09-27
created: 2026-08-21
description: "使用 NVIDIA ModelOpt 對 YOLOv8m 進行 FastNAS 剪枝，降低 FLOPs 至 66%，模型縮小 37%，推論速度提升約 30 FPS。"
categorization: AI_system/optimization/pruning
aliases:
  - "Pruning Ultralytics YOLO Models with NVIDIA Model Optimizer"
tags:
  - Pruning
  - YOLOv8
  - NVIDIA-ModelOpt
  - 模型壓縮
  - TensorRT
  - Ultralytics
  - FLOPs優化
---

## 核心概念

**Pruning（剪枝）** 是在不重新訓練的前提下，移除模型中重要性低的權重或神經元，達到：
- **模型體積縮小**
- **FLOPs 降低（運算量減少）**
- **推論速度提升**

NVIDIA ModelOpt 使用 **FastNAS** 方法進行結構化剪枝（Structured Pruning），保留完整 subnet 結構，與 TensorRT 相容。

---

## 工具鏈

| 工具 | 功能 |
|---|---|
| [NVIDIA ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer) | 剪枝 + 量化統一框架 |
| Ultralytics custom branch | 修改儲存機制以支援 ModelOpt |
| TensorRT | 剪枝後加速推論 |

```bash
pip install nvidia-modelopt git+https://github.com/ultralytics/ultralytics@qat-nvidia
```

> [!note] Colab 筆記本
> [Open in Colab](https://colab.research.google.com/drive/1BX6zAm1Q_VNR8iXfaq0Aoctpw2NaTZAu)

---

## 儲存機制修改

ModelOpt 封裝後的模型不能 pickle，需修改 `save_model()` 儲存 `state_dict` + ModelOpt config：

```python
# 儲存時額外存入 modelopt_state
extras = {
    "modelopt_state": mto.modelopt_state(model),
    "state_dict": model.state_dict(),
    "model_class": model.__class__,
    "yaml": model.yaml,
    "names": model.names,
    "nc": model.nc,
}
```

```python
# 載入時重建模型
model = ckpt["model_class"](ckpt["yaml"], verbose=False)
mto.restore_from_modelopt_state(model, ckpt["modelopt_state"])
model.load_state_dict(ckpt["state_dict"])
```

---

## 自訂 PrunedTrainer

繼承原始 Trainer，在 `_setup_train()` 裡插入剪枝步驟：

```python
class PrunedTrainer(model.task_map[model.task]["trainer"]):
    def _setup_train(self):
        super()._setup_train()

        def collect_func(batch):
            return self.preprocess_batch(batch)["img"]

        def score_func(model):
            model.eval()
            metrics = self.validator(model=model)
            return metrics["fitness"]

        prune_constraints = {"flops": "66%"}  # 目標：降至原始 FLOPs 的 66%
        self.model.is_fused = lambda: True    # 停用 fusing（與 subnet search 衝突）

        self.model, prune_res = mtp.prune(
            model=self.model,
            mode="fastnas",
            constraints=prune_constraints,
            dummy_input=torch.randn(1, 3, self.args.imgsz, self.args.imgsz).to(self.device),
            config={
                "score_func": score_func,
                "data_loader": self.train_loader,
                "collect_func": collect_func,
                "max_iter_data_loader": 20,
            },
        )
        # 重建 EMA、optimizer、scheduler
        self.ema = ModelEMA(self.model)
        # ... (詳見原文)
```

啟動訓練：

```python
results = model.train(data="coco128.yaml", trainer=PrunedTrainer, epochs=50)
```

---

## 剪枝結果

| 指標 | 原始 YOLOv8m | 剪枝後 |
|---|---|---|
| Params | 25.9M | 16.4M（-37%） |
| FLOPs | 79.3 GFLOPs | 52.3 GFLOPs（-34%） |
| 模型大小 | 99 MB | 62.7 MB |
| 推論時間（T4 TRT FP16） | 6.4 ms | 5.4 ms（約 +30 FPS） |

---

## 選擇剪枝目標的建議

ModelOpt 訓練時會輸出可行範圍：

```
│ flops  │ 17.97G │ 25.99G（centroid） │ 39.47G │
```

- 目標不能低於 `min`（此例 ~45% 的 max）
- NVIDIA 建議選 **centroid** 附近（此例 66%）

---

## 相關筆記

- [[optimization/Quantization/Quantization_reference|量化參考資源]]
- [[optimization/pruning/神經網路模型壓縮技術—剪枝|剪枝演算法整理]]
- [[model_architecture/YOLO/YOLOv8_yaml架構詳解|YOLOv8 架構]]
- [[model_architecture/YOLO/Ultralytics_option|Ultralytics 訓練參數]]
