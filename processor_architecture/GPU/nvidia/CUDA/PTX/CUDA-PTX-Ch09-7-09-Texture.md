---
title: PTX ISA Ch09.7.9 - Texture 指令
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: tex、tld4、txq 等，以及 texture 查詢。多數已被 CUDA texture object 抽象取代。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - texture
---

# 9.7.9 Texture Instructions

> 官方章節：9.7.9. Texture Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`tex`、`tld4`、`txq` 等，以及 texture 查詢。多數已被 CUDA texture object 抽象取代。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.9.3 tex\|tex]] | Perform a texture memory lookup. |
| [[#9.7.9.4 tld4\|tld4]] | Perform a texture fetch of the 4-texel bilerp footprint. |
| [[#9.7.9.5 txq\|txq]] | Query texture and sampler attributes. |
| [[#9.7.9.6 istypep\|istypep]] | Query whether a register points to an opaque variable of a specified type. |

## 指令詳細

### 9.7.9.1 Texturing Modes

> 概念說明（官方節錄）：For working with textures and samplers, PTX has two modes of operation. In the unified mode, texture and sampler information is accessed through a single .texref handle. In the independent mode, texture and sampler information each have their own handle, allowing them to be defined separately and combined at the site of usage in the program. The advantage of unified mode is that it allows 256 samplers per kernel (128 for architectures prior to sm_3x), with the restriction that they correspond 1-

### 9.7.9.2 Mipmaps

> 概念說明（官方節錄）：A mipmap is a sequence of textures, each of which is a progressively lower resolution representation of the same image. The height and width of each image, or level of detail (LOD), in the mipmap is a power of two smaller than the previous level. Mipmaps are used in graphics applications to improve rendering speed and reduce aliasing artifacts. For example, a high-resolution mipmap image is used for objects that are close to the user; lower-resolution images are used as the object appears farthe

### 9.7.9.3 tex

- 官方摘要：Perform a texture memory lookup.
- 說明（官方節錄）：tex.{1d,2d,3d} Texture lookup using a texture coordinate vector. The instruction loads data from the texture named by operand a at coordinates given by operand c into destination d. Operand c is a scalar or singleton tuple for 1d textures; is a two-element vector for 2d textures; and is a four-element vector for 3d textures, where the fourth element is ignored. An optional text…
- 語法：

```ptx
tex.geom.v4.dtype.ctype  d, [a, c] {, e} {, f};
tex.geom.v4.dtype.ctype  d[|p], [a, b, c] {, e} {, f};  // explicit sampler

tex.geom.v2.f16x2.ctype  d[|p], [a, c] {, e} {, f};
tex.geom.v2.f16x2.ctype  d[|p], [a, b, c] {, e} {, f};  // explicit sampler

// mipmaps
tex.base.geom.v4.dtype.ctype   d[|p], [a, {b,} c] {, e} {, f};
tex.level.geom.v4.dtype.ctype  d[|p], [a, {b,} c], lod {, e} {, f};
tex.grad.geom.v4.dtype.ctype   d[|p], [a, {b,} c], dPdx, dPdy {, e} {, f};

tex.base.geom.v2.f16x2.ctype   d[|p], [a, {b,} c] {, e} {, f};
tex.level.geom.v2.f16x2.ctype  d[|p], [a, {b,} c], lod {, e} {, f};
tex.grad.geom.v2.f16x2.ctype   d[|p], [a, {b,} c], dPdx, dPdy {, e} {, f};

.geom  = { .1d, .2d, .3d, .a1d, .a2d, .cube, .acube, .2dms, .a2dms };
.dtype = { .u32, .s32, .f16,  .f32 };
.ctype = {       .s32, .f32 };          // .cube, .acube require .f32
                                        // .2dms, .a2dms require .s32
```

- PTX ISA 版本：Unified mode texturing introduced in PTX ISA version 1.0. Extension using opaque .texref and .samplerref types and independent mode texturing introduced in PTX ISA version 1.5. Texture arrays tex.{a1d,a2d} introduced in PTX ISA version 2.3. Cubemaps and cubemap arrays introduced in PTX ISA version 3.0. Support for mipmaps introduced in PTX ISA version 3.1. Indirect texture access introduced in PTX ISA version 3.1. Multi-sample textures and multi-sample texture arrays introduced in PTX ISA versio
- 目標架構：Supported on all target architectures. The cubemap array geometry (.acube) requires sm_20 or higher. Mipmaps require sm_20 or higher. Indirect texture access requires sm_20 or higher. Multi-sample textures and multi-sample texture arrays require sm_30 or higher. Texture fetch returning .f16 and .f16x2 data require sm_53 or higher. tex.grad.{cube, acube} requires sm_20 or higher. Offset vector operand requires sm_30 or higher. Depth compare operand requires sm_30 or higher. Support for optional d
- 範例：

```ptx
// Example of unified mode texturing
 // - f4 is required to pad four-element tuple and is ignored
 tex.3d.v4.s32.s32  {r1,r2,r3,r4}, [tex_a,{f1,f2,f3,f4}];

 // Example of independent mode texturing
 tex.1d.v4.s32.f32  {r1,r2,r3,r4}, [tex_a,smpl_x,{f1}];

 // Example of 1D texture array, independent texturing mode
 tex.a1d.v4.s32.s32 {r1,r2,r3,r4}, [tex_a,smpl_x,{idx,s1}];

 // Example of 2D texture array, unified texturing mode
 // - f3 is required to pad four-element tuple and is ignored
 tex.a2d.v4.s32.f32 {r1,r2,r3,r4}, [tex_a,{idx,f1,f2,f3}];

```

### 9.7.9.4 tld4

- 官方摘要：Perform a texture fetch of the 4-texel bilerp footprint.
- 說明（官方節錄）：Texture fetch of the 4-texel bilerp footprint using a texture coordinate vector. The instruction loads the bilerp footprint from the texture named by operand a at coordinates given by operand c into vector destination d. The texture component fetched for each texel sample is specified by .comp. The four texel samples are placed into destination vector d in counter-clockwise ord…
- 語法：

```ptx
tld4.comp.2d.v4.dtype.f32    d[|p], [a, c] {, e} {, f};
tld4.comp.geom.v4.dtype.f32  d[|p], [a, b, c] {, e} {, f};  // explicit sampler

.comp  = { .r, .g, .b, .a };
.geom  = { .2d, .a2d, .cube, .acube };
.dtype = { .u32, .s32, .f32 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.2. Indirect texture access introduced in PTX ISA version 3.1. tld4.{a2d,cube,acube} introduced in PTX ISA version 4.3. Offset vector operand introduced in PTX ISA version 4.3. Depth compare operand introduced in PTX ISA version 4.3. Support for optional destination predicate introduced in PTX ISA version 7.1.
- 目標架構：tld4 requires sm_20 or higher. Indirect texture access requires sm_20 or higher. tld4.{a2d,cube,acube} requires sm_30 or higher. Offset vector operand requires sm_30 or higher. Depth compare operand requires sm_30 or higher. Support for optional destination predicate requires sm_60 or higher.
- 範例：

```ptx
//Example of unified mode texturing
tld4.r.2d.v4.s32.f32  {r1,r2,r3,r4}, [tex_a,{f1,f2}];

// Example of independent mode texturing
tld4.r.2d.v4.u32.f32  {u1,u2,u3,u4}, [tex_a,smpl_x,{f1,f2}];

// Example of unified mode texturing using offset
tld4.r.2d.v4.s32.f32  {r1,r2,r3,r4}, [tex_a,{f1,f2}], {r5, r6};

// Example of unified mode texturing using compare
tld4.r.2d.v4.f32.f32  {f1,f2,f3,f4}, [tex_a,{f5,f6}], f7;

// Example of optional destination predicate
tld4.r.2d.v4.f32.f32 {f1,f2,f3,f4}|p, [tex_a,{f5,f6}], f7;
```

### 9.7.9.5 txq

- 官方摘要：Query texture and sampler attributes.
- 說明（官方節錄）：Query an attribute of a texture or sampler. Operand a is either a .texref or .samplerref variable, or a .u64 register. Texture attributes are queried by supplying a .texref argument to txq. In unified mode, sampler attributes are also accessed via a .texref argument, and in independent mode sampler attributes are accessed via a separate .samplerref argument. txq.level txq.level…
- 語法：

```ptx
txq.tquery.b32         d, [a];       // texture attributes
txq.level.tlquery.b32  d, [a], lod;  // texture attributes
txq.squery.b32         d, [a];       // sampler attributes

.tquery  = { .width, .height, .depth,
             .channel_data_type, .channel_order,
             .normalized_coords, .array_size,
             .num_mipmap_levels, .num_samples};

.tlquery = { .width, .height, .depth };

.squery  = { .force_unnormalized_coords, .filter_mode,
             .addr_mode_0, addr_mode_1, addr_mode_2 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.5. Channel data type and channel order queries were added in PTX ISA version 2.1. The .force_unnormalized_coords query was added in PTX ISA version 2.2. Indirect texture access introduced in PTX ISA version 3.1. .array_size, .num_mipmap_levels, .num_samples samples queries were added in PTX ISA version 4.1. txq.level introduced in PTX ISA version 4.3.
- 目標架構：Supported on all target architectures. Indirect texture access requires sm_20 or higher. Querying the number of mipmap levels requires sm_20 or higher. Querying the number of samples requires sm_30 or higher. txq.level requires sm_30 or higher.
- 範例：

```ptx
txq.width.b32       %r1, [tex_A];
txq.filter_mode.b32 %r1, [tex_A];   // unified mode
txq.addr_mode_0.b32 %r1, [smpl_B];  // independent mode
txq.level.width.b32 %r1, [tex_A], %r_lod;
```

### 9.7.9.6 istypep

- 官方摘要：Query whether a register points to an opaque variable of a specified type.
- 說明（官方節錄）：Write predicate register p with 1 if register a points to an opaque variable of the specified type, and with 0 otherwise. Destination p has type .pred; the source address operand must be of type .u64.
- 語法：

```ptx
istypep.type   p, a;  // result is .pred

.type = { .texref, .samplerref, .surfref };
```

- PTX ISA 版本：Introduced in PTX ISA version 4.0.
- 目標架構：istypep requires sm_30 or higher.
- 範例：

```ptx
istypep.texref istex, tptr;
istypep.samplerref issampler, sptr;
istypep.surfref issurface, surfptr;
```

