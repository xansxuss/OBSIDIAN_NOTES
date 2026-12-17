---
title: GDS 1.20 Getting Started with GPUDirect Storage Ch3 - Linking with GDSIO
source: https://docs.nvidia.com/gpudirect-storage/getting-started/linking-with-gdsio.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Getting Started with GPUDirect Storage」Ch3：Linking with GDSIO。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/GettingStarted
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 3. Linking with GDSIO

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/getting-started/linking-with-gdsio.html>（GDS v1.20）；章號與官方 PDF `getting-started.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

The following is a simple example program that performs a GPU-to-storage write using the GDSIO library:

```cpp
#include <iostream>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <cufile.h>
int main() {

    CUfileHandle_t cfHandle;
    CUfileDescr_t cfDescr = {};
    const char *filename = "/mnt/gds/testfile";
    int fd = open(filename, O_CREAT | O_RDWR, 0664);
    if (fd < 0) {
        perror("File open failed");
        return 1;
    }

    // Set up GDS descriptor
    cfDescr.handle.fd = fd;
    cfDescr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
    CUfileError_t status = cuFileHandleRegister(&cfHandle, &cfDescr);
    if (status.err != CU_FILE_SUCCESS) {
        std::cerr << "cuFileHandleRegister failed: " << status.err << std::endl;
        close(fd);
        return 1;
    }

    // Alloc GPU memory and fill GPU memory with data
    void *devPtr;
    size_t bufferSize = 8192;
    cudaMalloc(&devPtr, bufferSize);
    cudaMemset(devPtr, 0xAB, bufferSize);

    // Perform the write
    ssize_t writtenBytes = cuFileWrite(cfHandle, devPtr, bufferSize, 0, 0);
    if (writtenBytes < 0) {
        perror("cuFileWrite failed");
    } else {
        std::cout << "Wrote " << writtenBytes << " bytes to the file." << std::endl;
    }
getBoolParameter()
    // Clean up
    cuFileHandleDeregister(cfHandle);
    close(fd);
    cudaFree(devPtr);
    return 0;
}
```

Compile the sample above with the following command:

```text
g++ -o gds_example gds_example.cc -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcuda -lcufile -lcudart
```

More information regarding the API can be found in the cuFile API Reference Guide.

---
上一篇：[[GDS120-GS-Ch02-DemonstratingGDSWithGDSIO]]｜索引：[[GPUDirect_Storage/v1.20/GettingStarted/_index|索引]]｜下一篇：[[GDS120-GS-Ch04-TroubleshootingGDSIssues]]
