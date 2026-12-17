---
title: GDS 1.20 NVIDIA cuObject Overview Ch2 - Technical Specifications and Protocols
source: https://docs.nvidia.com/gpudirect-storage/cuobject/technical-specifications-and-protocols.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「NVIDIA cuObject Overview」Ch2：Technical Specifications and Protocols。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObject
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 2. Technical Specifications and Protocols

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/technical-specifications-and-protocols.html>（GDS v1.20）；章號與官方 PDF `cuobject.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 2.1. Transport Layer: Dynamic Connection (DC)

The current implementation of cuObject requires Dynamic Connection (DC) transport. Unlike Reliable Connections (RC), DC transport does not require pre establishing connections between every client and server pair.

Scalability

- Clients do not need knowledge of the storage server topology or object distribution.

Resource Efficiency

- Connections are established only when required for data transport, preserving NIC resources.

Protocol Support

- DC works over InfiniBand and RoCEv2.

## 2.2. RDMA enabled GET and PUT workflow

To negotiate the RDMA transfer within a standard S3 HTTP request, cuObject uses custom header tags.

Request tag

- The client sends x-amz-rdma-token containing RDMA metadata (for example, 00007f7c...) to the proxy or gateway.

Reply tag

- If the transfer is successfully offloaded to RDMA, the proxy responds with x-amz-rdma-reply.

## 2.3. Data Flow Sequence (GET and PUT operation)

1. Client: GPU application or data loader library issues an HTTP GET or PUT through an S3 SDK.
2. The S3 SDK checks for RDMA support, registers the memory, and initiates the GET or PUT request.
3. The cuObject client library checks request validity, selects an optimal NIC, and performs memory registration.
4. The cuObject client library performs a callback with the RDMA tag and context.
5. The S3 SDK resumes the operation and sends the RDMA tag (for example, x-amz-rdma-token) to the storage gateway or endpoint.
6. Gateway: parses the tag and, if enabled, instructs specific data nodes to transfer data using RDMA.
7. Data nodes allocate a local buffer and register it for RDMA using cuObject server APIs.
8. The cuObject server APIs synchronously or asynchronously perform IO using the local buffer and remote RDMA tag. The library establishes a DC connection with the client and pushes or pulls the data via RDMA (RDMA_WRITE or RDMA_READ) directly to or from the client GPU or system memory.
9. Gateway returns HTTP status 200 OK once the RDMA transfer is complete. An RDMA reply tag (for example, x-amz-rdma-reply) is sent to inform the RDMA status.

---
上一篇：[[GDS120-CO-Ch01-ProductArchitectureAndDesignPhilosophy]]｜索引：[[GPUDirect_Storage/v1.20/cuObject/_index|索引]]｜下一篇：[[GDS120-CO-Ch03-APIReferenceForDevelopers]]
