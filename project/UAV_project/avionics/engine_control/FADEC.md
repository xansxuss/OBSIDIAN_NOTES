---
title: FADEC 全權數位引擎控制
source:
author:
published:
created: 2026-12-11
description: FADEC（全權數位引擎控制）的定義、組成、功能、冗餘設計，以及和無人機 ESC/ECU 的對應關係。
categorization: avionics/engine_control
tags:
  - FADEC
  - avionics
  - engine-control
  - 航空電子
  - UAV
  - PX4
  - DroneCAN
---

# FADEC 全權數位引擎控制

> **FADEC** = Full Authority Digital Engine Control
> 由電腦全權管理航空引擎，飛行員只下達「推力需求」，不直接調整燃油或引擎參數。

## 名稱拆解

| 字詞 | 意義 |
|---|---|
| **Full Authority** | 全權：電腦對引擎有完整控制權，沒有機械式備援可讓飛行員直接接管 |
| **Digital** | 數位：用微處理器計算控制律，取代傳統液壓機械（hydromechanical）控制器 |
| **Engine Control** | 控制燃油流量、可變幾何結構、啟動與點火等 |

## 系統組成

### 控制核心
- **EEC / ECU**（Electronic Engine Control）：核心控制電腦
- 通常有兩個獨立的通道（Channel A / B）

### 感測器
- 轉速：N1（低壓轉子）、N2（高壓轉子）
- 排氣溫度（EGT）、壓力、溫度
- 油門桿角度（TLA, Throttle Lever Angle）

### 致動器
- 燃油計量閥（FMV, Fuel Metering Valve）
- 可變定子葉片（VSV, Variable Stator Vane）
- 放氣閥（Bleed valve）

### 通訊介面
- 透過 **ARINC 429** 或 **AFDX** 與飛機航電系統交換資料

## 主要功能

1. **推力管理**：把油門桿位置換算成目標 N1 或 EPR，再用閉迴路控制燃油流量
2. **引擎保護**：
   - 防止超轉、超溫、壓縮機失速
   - 限制加速 / 減速速率（accel / decel schedule）
3. **自動啟動**：按順序執行啟動機帶轉 → 點火 → 供油 → 監控；偵測到熱啟動（hot start）會自動中止
4. **故障偵測與健康監控**：記錄故障碼，提供維修資料

```text
油門桿 (TLA) ──► EEC 控制律 ──► 燃油計量閥 ──► 引擎
                    ▲                              │
                    └──── N1/N2、EGT、壓力感測器 ◄──┘
                         （閉迴路回授）
```

## 冗餘設計

「全權」意味著 FADEC 失效時引擎就無法控制，因此冗餘設計是重點：

- **雙通道**：一個通道主動控制，另一個熱備援，故障時自動切換
- **獨立電源**：引擎驅動的專用發電機 **PMA**（Permanent Magnet Alternator），不依賴飛機電源
- **跨通道資料交換**：兩個通道互相比對感測器數值，排除失效的感測器

## 優缺點

| 優點 | 缺點 |
|---|---|
| 省油 | 沒有手動接管手段 |
| 減輕飛行員負擔 | 軟體需通過 **DO-178C**（DAL A 等級）認證 |
| 延長引擎壽命 | 開發與認證成本很高 |
| 重量較輕、方便診斷 | |

## 和無人機的對應關係

| 機型 | 對應 FADEC 角色的元件 | 說明 |
|---|---|---|
| 電動多旋翼 | **ESC**（電子變速器） | PX4 送出油門指令，ESC 負責馬達閉迴路控制 |
| 油動 / 渦輪無人機 | **ECU** | 例如 JetCat 微型渦輪 ECU、Currawong EFI |

- PX4 可透過 **DroneCAN** 讀取引擎 ECU 的轉速、溫度、燃油等遙測資料
- 相關筆記：[[UAV_project_list]]、[[MAVLink]]

## 延伸主題

- 控制律設計（燃油排程、PID / 增益排程）
- PX4 整合引擎 ECU（DroneCAN 驅動）
- DO-178C 軟體認證流程
