---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - kitti_dump_probe
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/kitti_dump_probe/kitti_dump_probe.cpp
author: NVIDIA
published:
created: 2026-12-11
description: kitti_dump_probe 原始碼解析：Service Maker BufferProbe::IBatchMetadataOperator實作，依kitti-dir屬性把每幀偵測框以KITTI標準格式逐幀落檔
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - BufferProbe
  - KITTI
---

# kitti_dump_probe 原始碼解析

> 檔案：`kitti_dump_probe.cpp`＋`kitti_dump_probe.hpp`。Service Maker 自訂模組，實作 `BufferProbe::IBatchMetadataOperator`，把每一幀的偵測框結果輸出成 **KITTI 格式**標註檔（一幀一個 `.txt` 檔），與傳統範例 [[DS710-SRC-29-TransferLearningApp]] 的 `make_kitti_data()` 目的相同，但走 Service Maker 的物件導向 Metadata API。

## 一、`kitti-dir` 屬性與插件註冊

```cpp
DS_CUSTOM_FACTORY_DEFINE_PARAMS_BEGIN(probe_param_spec)
DS_CUSTOM_FACTORY_DEFINE_PARAM(kitti-dir, string, "kitti-dir", "directory of kitti output", "/tmp/kitti")
DS_CUSTOM_FACTORY_DEFINE_PARAMS_END

DS_CUSTOM_FACTORY_DEFINE_WITH_PARAMS(FACTORY_NAME, "kitti dump adding custom probe factory", "probe",
    "this is a kitti dumping custom probe factory", "NVIDIA", "",
    probe_param_spec, BufferProbe, NvDsKittiDump)
```
與 [[DS710-SM-MOD-01-AddMessageMetaProbe]] 相同的插件註冊樣板，唯一屬性 `kitti-dir`（字串型別，預設 `/tmp/kitti`）決定輸出目錄。

## 二、核心邏輯：逐幀產生檔名、逐物件寫入一行 KITTI 格式

```cpp
class NvDsKittiDump: public BufferProbe::IBatchMetadataOperator {
 public:
  virtual probeReturn handleData(BufferProbe& probe, BatchMetadata& data) {
    std::string output_dir = "/tmp/kitti/";
    probe.getProperty("kitti-dir", output_dir);
    FrameMetadata::Iterator frame_itr;
    for (data.initiateIterator(frame_itr); !frame_itr->done(); frame_itr->next()) {
      uint stream_id = (*frame_itr)->padIndex();
      snprintf(bbox_file, ..., "%s/%03u_%06lu.txt", output_dir.c_str(), stream_id, (*frame_itr)->frameNum());
      FILE *bbox_params_dump_file = fopen(bbox_file, "w");
      ObjectMetadata::Iterator obj_itr;
      for (frame_meta.initiateIterator(obj_itr); !obj_itr->done(); obj_itr->next()) {
        ObjectMetadata& object_meta = obj_itr->get();
        float left = object_meta.rectParams().left;
        float right = left + object_meta.rectParams().width;
        ...
        if (object_meta.objectId() == UNTRACKED_OBJECT_ID) {
          fprintf(bbox_params_dump_file, "%s 0.0 0 0.0 %f %f %f %f 0.0 0.0 0.0 0.0 0.0 0.0 0.0 %f\n",
              object_meta.label().c_str(), left, top, right, bottom, confidence);
        } else {
          fprintf(bbox_params_dump_file, "%s %lu 0.0 0 0.0 %f %f %f %f 0.0 0.0 0.0 0.0 0.0 0.0 0.0 %f\n",
              object_meta.label().c_str(), object_meta.objectId(), left, top, right, bottom, confidence);
        }
      }
      fclose(bbox_params_dump_file);
    }
    return probeReturn::Probe_Ok;
  }
};
```

### 1. 檔名慣例：`<串流編號>_<幀號>.txt`
```cpp
snprintf(bbox_file, ..., "%s/%03u_%06lu.txt", output_dir.c_str(), stream_id, frameNum());
// 例： /tmp/kitti/001_000042.txt
```
`%03u` 零補三位的串流編號（`padIndex()`，對應該物件所屬的輸入來源 pad）＋ `%06lu` 零補六位的幀號，確保檔名依字典序排序即等同時間序，是多路來源逐幀落檔的常見命名慣例。

### 2. `UNTRACKED_OBJECT_ID`（`0xFFFFFFFFFFFFFFFF`）——有無追蹤 ID 的欄位差異
```cpp
if (object_meta.objectId() == UNTRACKED_OBJECT_ID) {
  fprintf(..., "%s 0.0 0 0.0 %f %f %f %f ...");          // 無追蹤ID：省略 track id 欄位
} else {
  fprintf(..., "%s %lu 0.0 0 0.0 %f %f %f %f ...");      // 有追蹤ID：多印一個 object_meta.objectId()
}
```
KITTI 格式標準欄位為 `類別 截斷度 遮擋度 觀測角 左上右下bbox 高寬長 xyz位置 旋轉角`，此處是精簡版只填類別、bbox、信心值，其餘以 `0.0` 佔位；追蹤 ID（`objectId()`）若為 `0xFFFFFFFFFFFFFFFF` 表示該物件未被 `nvtracker` 賦予追蹤編號（例如未啟用追蹤器，或剛偵測到的新物件），此時輸出格式省略追蹤 ID 欄位，是否輸出該欄位完全依偵測框是否已被追蹤決定。

### 3. `rectParams()`——左上角＋寬高 轉 左上右下座標
```cpp
float left = object_meta.rectParams().left;
float right = left + object_meta.rectParams().width;
```
Service Maker 的 `ObjectMetadata::rectParams()` 回傳的仍是傳統 DeepStream `NvOSD_RectParams` 風格的「左上角座標＋寬高」表示法，KITTI 格式要求的是「左上右下」兩點座標，因此需要手動加總轉換——這是與 [[DS710-SRC-29-TransferLearningApp]] 的 `make_kitti_save_path()`/`make_kitti_data()` 完全相同的欄位轉換邏輯，只是改用 Service Maker 的 Metadata 存取介面。

## 三、與其他模組/範例的關係

- 同為 `IBatchMetadataOperator` 介面實作，迭代器寫法對照 [[DS710-SM-MOD-01-AddMessageMetaProbe]]。
- KITTI 格式輸出目的與欄位轉換邏輯對照傳統範例 [[DS710-SRC-29-TransferLearningApp]]。

## 相關筆記

- [[DS710-SM-MOD-01-AddMessageMetaProbe]]
- [[DS710-SRC-29-TransferLearningApp]]
