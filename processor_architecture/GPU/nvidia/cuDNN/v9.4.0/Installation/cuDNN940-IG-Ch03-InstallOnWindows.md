---
title: cuDNN 9.4.0 Installation 03 - Installing cuDNN on Windows
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/installation/windows.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 Installation 第 3 篇：Installing cuDNN on Windows
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/Installation
tags:
  - cuDNN
  - nvidia
  - GPU
  - install
---

# 3. Installing cuDNN on Windows

> 官方頁面：Installation › Installing cuDNN on Windows（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）



## Prerequisites

For the latest compatibility software versions of the OS, CUDA, the CUDA driver, and the NVIDIA hardware, refer to the cuDNN Support Matrix.

### Installing NVIDIA Graphic Drivers

Install up-to-date NVIDIA graphics drivers on your Windows system.

- Go to: NVIDIA drivers.
- Select the GPU and OS version from the drop-down menus.
- Download and install the NVIDIA driver as indicated on that web page. For more information, select the ADDITIONAL INFORMATION tab for step-by-step instructions on installing a driver.
- Restart your system to ensure that the graphics driver takes effect.

### Installing the CUDA Toolkit for Windows

Refer to the following instructions for installing CUDA on Windows, including the CUDA driver and toolkit: NVIDIA CUDA Installation Guide for Windows.

## Downloading cuDNN for Windows

cuDNN is available at https://developer.nvidia.com/cudnn. Click on the green buttons that describe your target platform and choose one of the following installer formats:

- Graphical Installation (executable) - the graphical installer bundles the available per-CUDA cuDNN versions in one package, where the desired CUDA version can be selected at install time through the graphical user interface.
- Tarball Installation (zip) - per-CUDA cuDNN versions are provided as separate tarballs (zip) at https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/. These .zip archives do not replace the graphical installer and…
For each release, a JSON manifest is provided such as redistrib_9.x.y.z.json, which corresponds to the cuDNN 9.x.y.z release label which includes the release date, the name of each component, license name, relative URL for each platform, and checksums.

Details on parsing these JSON files are described in Parsing Redistrib JSON.

## Installing on Windows

The following steps describe how to build a cuDNN dependent program. You must replace 9.x and 9.x.y.z with your specific cuDNN version.

Graphical Installation

Install cuDNN by executing the cuDNN installer and following the on-screen prompts.

Tarball Installation

In the following steps, the package directory path is referred to as <packagepath>.

- Navigate to your <packagepath> directory containing the cuDNN package.
- Unzip the cuDNN package. cudnn-windows-x86_64-*-archive.zip
```bash
cudnn-windows-x86_64-*-archive.zip
```

- Copy the following files from the unzipped package into the NVIDIA cuDNN directory. Copy bin\cudnn*.dll to C:\Program Files\NVIDIA\CUDNN\v9.x\bin. Copy include\cudnn*.h to C:\Program Files\NVIDIA\CUDNN\v9.x\include. Copy lib\x64\cudnn*.lib…
- Copy bin\cudnn*.dll to C:\Program Files\NVIDIA\CUDNN\v9.x\bin.
- Copy include\cudnn*.h to C:\Program Files\NVIDIA\CUDNN\v9.x\include.
- Copy lib\x64\cudnn*.lib to C:\Program Files\NVIDIA\CUDNN\v9.x\lib.
- Set the following environment variable to point to where cuDNN is located. To access the value of the $(PATH) environment variable, perform the following steps: Open a command prompt from the Start menu. Type Run and hit Enter. Issue the co…
- Open a command prompt from the Start menu.
- Type Run and hit Enter.
- Issue the control sysdm.cpl command.
- Select the Advanced tab at the top of the window.
- Click Environment Variables at the bottom of the window.
- Add the NVIDIA cuDNN bin directory path to the PATH variable: Variable Name: PATH Value to Add: C:\Program Files\NVIDIA\CUDNN\v9.x\bin
```bash
Variable Name: PATH
Value to Add: C:\Program Files\NVIDIA\CUDNN\v9.x\bin
```

- Add cuDNN to your Visual Studio project. Open the Visual Studio project, right-click on the project name in Solution Explorer, and choose Properties. Click VC++ Directories and append C:\Program Files\NVIDIA\CUDNN\v9.x\include to the Includ…
- Open the Visual Studio project, right-click on the project name in Solution Explorer, and choose Properties.
- Click VC++ Directories and append C:\Program Files\NVIDIA\CUDNN\v9.x\include to the Include Directories field.
- Click Linker > General and append C:\Program Files\NVIDIA\CUDNN\v9.x\lib\x64 to the Additional Library Directories field.
- Click Linker > Input and append cudnn.lib to the Additional Dependencies field and click OK.

## Upgrading cuDNN

Navigate to the directory containing cuDNN and delete the old cuDNN bin, lib, and header files. Remove the path to the directory containing cuDNN from the $(PATH) environment variable. Reinstall a newer cuDNN version by following the steps in Installing cuDNN On Windows.

## Python Wheels - Windows Installation

NVIDIA provides Python Wheels for installing cuDNN through pip, primarily for the use of cuDNN with Python. With this installation method, the cuDNN installation environment is managed via pip. Additional care must be taken to set up your host environment to use cuDNN outside the pip environment.

Note

Before issuing the following commands, you must replace 9.x.y.z with your respective cuDNN version. On Windows, only the x86_64 architecture is supported.

### Prerequisites

If your pip and wheel Python modules are not up-to-date, then use the following command to upgrade these Python modules. If these Python modules are out-of-date, then the commands which follow later in this section may fail.

```bash
py -m pip install --upgrade pip wheel
```

### Installing cuDNN with Pip

To install cuDNN for CUDA 12, run:

```bash
py -m pip install nvidia-cudnn-cu12
```

To install cuDNN for CUDA 11, run:

```bash
py -m pip install nvidia-cudnn-cu11
```

To install cuDNN for a specific release version, include the release version in the command. For example, to install cuDNN 9.x.y.z for CUDA 12, run:

```bash
py -m pip install nvidia-cudnn-cu12==9.x.y.z
```

To install cuDNN 9.x.y.z for CUDA 11, run:

```bash
py -m pip install nvidia-cudnn-cu11==9.x.y.z
```

Note

Only one CUDA toolkit version of cuDNN 9 can be installed at a time.

---
上一篇：[[cuDNN940-IG-Ch02-InstallOnLinux]]｜索引：[[cuDNN/v9.4.0/Installation/_index|索引]]｜下一篇：[[cuDNN940-IG-Ch04-BuildAndRunCudnnCode]]
