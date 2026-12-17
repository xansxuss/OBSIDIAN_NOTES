---
title: GDS 1.20 cuObjClient API Specification Ch13 - Logging Configuration
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/logging-configuration.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch13：Logging Configuration。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 13. Logging Configuration

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/logging-configuration.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

cuObjClient uses the JSON configuration selected by the CUFILE_ENV_PATH_JSON environment variable. The logging.max_file_size_mb field controls the maximum log file size in megabytes.

```text
{
  "logging": {
    "level": "ERROR",
    "max_file_size_mb": 32
  }
}
```

max_file_size_mb defaults to 32. Set it to -1 for no limit. Valid values are -1 or 1 through 4096.

The same setting can be provided with the CUFILE_LOGFILE_MAX_SIZE_MB environment variable:

```text
CUFILE_LOGFILE_MAX_SIZE_MB=32
```

---
上一篇：[[GDS120-COC-Ch12-UsagePatterns]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch14-RDMAPeerMemoryConfiguration]]
