---
title: cuDNN 8.9.7 Developer Guide Ch02 - Core Concepts
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/developer-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Developer Guide 第 2 章：Core Concepts
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/DeveloperGuide
tags:
  - cuDNN
  - developer-guide
  - nvidia
  - GPU
---

# 第 2 章 Core Concepts

> 官方章節：2. Core Concepts

- **Handle**：先 `cudnnCreate()` 建立，之後每個操作 GPU 資料的函式都要傳入，最後 `cudnnDestroy()`；多執行緒時建議每個 host thread 一個 handle，並在建立前以 `cudaSetDevice` 指定裝置。
- **Tensor 與 layout**：tensor descriptor（3D／4D／5D）、packed／partially-packed／spatially-packed／overlapping；卷積 layout 有 NCHW、NHWC、NC/32HW32；MatMul layout。
- **Tensor Core**：math mode 為 `CUDNN_TENSOR_OP_MATH` 時才會使用；預設 `CUDNN_DEFAULT_MATH` 避開 Tensor Core；使用時建議 NHWC、channel／batch 補到 8 的倍數、緩衝區對齊 128 bit。

## 官方內容（節錄）

## 2.1. cuDNN Handle

An application using cuDNN must initialize a handle to the library context by calling cudnnCreate(). This handle is explicitly passed to every subsequent library function that operates on GPU data. Once the application finishes using cuDNN, it can release the resources associated with the library handle using cudnnDestroy(). This approach allows the user to explicitly control t…

For example, an application can use cudaSetDevice (prior to creating a cuDNN handle) to associate different devices with different host threads, and in each of those host threads, create a unique cuDNN handle that directs the subsequent library calls to the device associated with it. In this case, the cuDNN library calls made with different handles would automatically run on di…

The device associated with a particular cuDNN context is assumed to remain unchanged between the corresponding cudnnCreate() and cudnnDestroy() calls. In order for the cuDNN library to use a different device within the same host thread, the application must set the new device to be used by calling cudaSetDevice() and then create another cuDNN context, which will be associated w…

## 2.2. Tensors and Layouts

### 2.2.1. Tensor Descriptor

- a number of dimensions from 3 to 8
- a data type (32-bit floating-point, 64 bit-floating point, 16-bit floating-point...)
- an integer array defining the size of each dimension
- an integer array defining the stride of each dimension (for example, the number of elements to add to reach the next element from the same dimension)
This tensor definition allows, for example, to have some dimensions overlapping each other within the same tensor by having the stride of one dimension smaller than the product of the dimension and the stride of the next dimension. In cuDNN, unless specified otherwise, all routines will support tensors with overlapping dimensions for forward-pass input tensors, however, dimensi…

#### 2.2.1.1. WXYZ Tensor Descriptor

- all the strides are strictly positive
- the dimensions referenced by the letters are sorted in decreasing order of their respective strides

#### 2.2.1.2. 3-D Tensor Descriptor

#### 2.2.1.3. 4-D Tensor Descriptor

- NCHW
- NHWC
- CHWN

#### 2.2.1.4. 5-D Tensor Descriptor

- NCDHW
- NDHWC
- CDHWN

#### 2.2.1.5. Fully-Packed Tensors

- the number of tensor dimensions is equal to the number of letters preceding the fully-packed suffix
- the stride of the i-th dimension is equal to the product of the (i+1)-th dimension by the (i+1)-th stride
- the stride of the last dimension is 1

#### 2.2.1.6. Partially-Packed Tensors

- the strides of all dimensions NOT referenced in the -packed suffix are greater or equal to the product of the next dimension by the next stride
- the stride of each dimension referenced in the -packed suffix in position i is equal to the product of the (i+1)-st dimension by the (i+1)-st stride
- if the last tensor's dimension is present in the -packed suffix, its stride is 1
For example, an NHWC tensor WC-packed means that the c_stride is equal to 1 and w_stride is equal to c_dim x c_stride. In practice, the -packed suffix is usually applied to the minor dimensions of a tensor but can be applied to only the major dimensions; for example, an NCHW tensor that is only N-packed.

#### 2.2.1.7. Spatially Packed Tensors

#### 2.2.1.8. Overlapping Tensors

### 2.2.2. Data Layout Formats

The recommended way to specify the layout format of a tensor is by setting its strides accordingly. For compatibility with the v7 API, a subset of the layout formats can also be configured through the cudnnTensorFormat_t enum. The enum is only supplied for legacy reasons and is deprecated.

#### 2.2.2.1. Example Tensor

- N is the batch size; 1
- C is the number of feature maps (that is,, number of channels); 64
- H is the image height; 5
- W is the image width; 4
To keep the example simple, the image pixel elements are expressed as a sequence of integers, 0, 1, 2, 3, and so on. Refer to Figure 1.

In the following subsections, we’ll use the above example to demonstrate the different layout formats.

#### 2.2.2.2. Convolution Layouts

##### 2.2.2.2.1. NCHW Memory Layout

- Beginning with the first channel (c=0), the elements are arranged contiguously in row-major order.
- Continue with second and subsequent channels until the elements of all the channels are laid out. Refer to Figure 2.
- Proceed to the next batch (if N is > 1).

##### 2.2.2.2.2. NHWC Memory Layout

- Begin with the first element of channel 0, then proceed to the first element of channel 1, and so on, until the first elements of all the C channels are laid out.
- Next, select the second element of channel 0, then proceed to the second element of channel 1, and so on, until the second element of all the channels are laid out.
- Follow the row-major order of channel 0 and complete all the elements. Refer to Figure 3.
- Proceed to the next batch (if N is > 1).

##### 2.2.2.2.3. NC/32HW32 Memory Layout

- Only the channel dimension, C, is grouped into x channels each.
- When x = 1, each group has only one channel. Hence, the elements of one channel (that is, one group) are arranged contiguously (in the row-major order), before proceeding to the next group (that is, next channel). This is the same as NCHW format.
- When x = C, then NC/xHWx is identical to NHWC, that is, the entire channel depth C is considered as a single group. The case x = C can be thought of as vectorizing the entire C dimension as one big vector, laying out all the Cs, followed by the remaining dimen…
- The tensor format cudnnTensorFormat_t can also be interpreted in the following way: The NCHW INT8x32 format is really N x (C/32) x H x W x 32 (32 Cs for every W), just as the NCHW INT8x4 format is N x (C/4) x H x W x 4 (4 Cs for every W). Hence the VECT_C name…

#### 2.2.2.3. MatMul Layouts

- Packed Row-major: dim [B,M,N] with stride [MN, N, 1], or
- Packed Column-major: dim [B,M,N] with stride [MN, 1, M]
Unpacked layouts for 3-D tensors are supported as well, but their support surface is more ragged.

## 2.3. Tensor Core Operations

Tensor Core operations accelerate matrix math operations; cuDNN uses Tensor Core operations that accumulate into FP16, FP32, and INT32 values. Setting the math mode to CUDNN_TENSOR_OP_MATH via the cudnnMathType_t enumerator indicates that the library will use Tensor Core operations. This enumerator specifies the available options to enable the Tensor Core and should be applied…

The default math mode is CUDNN_DEFAULT_MATH, which indicates that the Tensor Core operations will be avoided by the library. Because the CUDNN_TENSOR_OP_MATH mode uses the Tensor Cores, it is possible that these two modes generate slightly different numerical results due to different sequencing of the floating-point operations.

For example, the result of multiplying two matrices using Tensor Core operations is very close, but not always identical, to the result achieved using a sequence of scalar floating-point operations. For this reason, the cuDNN library requires an explicit user opt-in before enabling the use of Tensor Core operations.

However, experiments with training common deep learning models show negligible differences between using Tensor Core operations and scalar floating point paths, as measured by both the final network accuracy and the iteration count to convergence. Consequently, the cuDNN library treats both modes of operation as functionally indistinguishable and allows for the scalar paths to…

- Convolutions
- RNNs
- Multi-Head Attention
For more information, refer to NVIDIA Training with Mixed Precision.

- Make sure that the convolution operation is eligible for Tensor Cores by avoiding any combinations of large padding and large filters.
- Transform the inputs and filters to NHWC, pre-pad channel and batch size to be a multiple of 8.
- Make sure that all user-provided tensors, workspace, and reserve space are aligned to 128-bit boundaries. Note that 1024-bit alignment may deliver better performance.

### 2.3.1. Notes on Tensor Core Precision

For an FP32 accumulation, with FP16 output, the output of the accumulator is down-converted to FP16. Generally, the accumulation type is of greater or equal precision to the output type.


---
上一章：[[cuDNN897-DG-Ch01-Overview]]｜索引：[[cuDNN/v8.9.7/DeveloperGuide/_index|索引]]｜下一章：[[cuDNN897-DG-Ch03-GraphAPI]]
