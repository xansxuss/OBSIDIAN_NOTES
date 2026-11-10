---
title: PyTorch SSD 實作參考
source:
author:
published:
created: 2026-07-28
description: SSD（Single Shot MultiBox Detector）各版本 PyTorch 實作 GitHub 資源整理。
categorization: AI_system/model_architecture/object detection
tags:
  - SSD
  - 目標偵測
  - PyTorch
  - GitHub
  - reference
---

## SSD PyTorch 實作資源

| 專案 | 說明 |
| --- | --- |
| [amdegroot/ssd.pytorch](https://github.com/amdegroot/ssd.pytorch#datasets) | 原版 SSD PyTorch 實作，含 VOC/COCO 資料集設定說明 |
| [sgrvinod/a-PyTorch-Tutorial-to-Object-Detection](https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Object-Detection) | 教學導向，詳細說明 SSD 原理、anchor box、訓練流程，適合學習 |
| [lufficc/SSD](https://github.com/lufficc/SSD) | 高效能 SSD 實作，支援多種骨幹網路（VGG、ResNet、MobileNet） |
| [qfgaohao/pytorch-ssd](https://github.com/qfgaohao/pytorch-ssd) | 輕量化 SSD 實作，適合嵌入式或行動裝置部署 |

## SSD 架構重點

- **Single Shot**：在單次前向傳播中同時完成分類與定位，不需 region proposal 步驟（與 Faster R-CNN 相比速度較快）
- **Multi-scale feature maps**：在不同解析度的特徵圖上預測，可偵測不同大小的物體
- **Default boxes（Anchor）**：每個特徵圖位置預設多種長寬比的框，透過回歸調整

## 相關筆記

- [[model_architecture/object detection/_index|object detection]]
- [[model_architecture/YOLO/_index|YOLO]]
- [[深度學習特徵融合]]
