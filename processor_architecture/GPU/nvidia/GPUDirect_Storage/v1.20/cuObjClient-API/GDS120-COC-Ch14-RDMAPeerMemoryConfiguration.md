---
title: GDS 1.20 cuObjClient API Specification Ch14 - RDMA Peer Memory Configuration
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/rdma-peer-memory-configuration.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch14：RDMA Peer Memory Configuration。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 14. RDMA Peer Memory Configuration

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/rdma-peer-memory-configuration.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

cuObjClient uses the JSON configuration selected by the CUFILE_ENV_PATH_JSON environment variable. The properties.rdma_peer_type field selects the RDMA peer-memory type used with CUDA device memory.

```text
CUFILE_ENV_PATH_JSON=/path/to/cuobj.json
```

```text
{
  "properties": {
    "rdma_peer_type": "dmabuf"
  }
}
```

rdma_peer_type defaults to "nvidia_peermem". Valid values are "dmabuf" and "nvidia_peermem". Set "rdma_peer_type": "dmabuf" to request DMA-BUF support. DMA-BUF use requires platform support for DMA-BUF.

The same selection can be made with the CUFILE_DMABUF_ENABLE environment variable. Set CUFILE_DMABUF_ENABLE=TRUE to request "dmabuf", or CUFILE_DMABUF_ENABLE=FALSE to request "nvidia_peermem". The environment variable is applied after the JSON configuration.

This setting does not make CUDA managed memory registerable. CUDA managed memory is supported only with unregistered cuObjGet() or cuObjPut() operations.

---
上一篇：[[GDS120-COC-Ch13-LoggingConfiguration]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch15-ConstantsAndLimits]]
