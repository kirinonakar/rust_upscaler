# Rust Image Upscaler

Rust Image Upscaler is a Windows app built with **Rust** and **Slint UI**. You can switch between ONNX models and [**Kandinsky ImageSR 2.0**](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) in the same **Model** dropdown.

ONNX models run through **ONNX Runtime** with **DirectML** on NVIDIA, AMD, and Intel GPUs. [Kandinsky](#kandinsky-imagesr-20) uses **CUDA** and **LibTorch** on compatible NVIDIA GPUs, including the GeForce RTX 50 series.

![Slint UI](https://img.shields.io/badge/UI-Slint-blue)
![Rust](https://img.shields.io/badge/Language-Rust-orange)
![ONNX](https://img.shields.io/badge/Inference-ONNX-blueviolet)
![DirectML](https://img.shields.io/badge/Acceleration-DirectML-green)
![CUDA](https://img.shields.io/badge/Acceleration-CUDA-76B900)
![Slint License](https://img.shields.io/badge/Slint%20License-Royalty--free%20%7C%20GPLv3%20%7C%20Commercial-blue)
[![Made with Slint](https://img.shields.io/badge/Made%20with-Slint-blueviolet)](https://slint.dev)

 <img src="screenshot.png" alt="screenshot1" width="50%">

## ✨ Key Features

- **⚡ GPU Acceleration** — The app automatically uses DirectML for ONNX models and CUDA for Kandinsky ImageSR 2.0.
- **🧩 ONNX tiling** — Each tile uses up to 32 pixels of surrounding context. The app reflects edges to reach multiples of 32 and blends across a 32-pixel band at each seam. It writes tiles directly into an RGB8 image to reduce CPU memory use. Seam visibility can vary by model.
- **🚀 Ultra-Fast File Saving**: Custom optimized PNG encoder implementation that significantly reduces CPU time during final image saving, especially for high-resolution 4x outputs.
- **🖼️ Batch Processing & Drag-n-Drop**: Easily drag and drop multiple images or folders directly onto the app window for sequential processing.
- **🎨 Modern & Responsive UI**: Built with the **Slint** framework for a sleek, lightweight, and native Windows experience.
- **📏 Flexible Output Scaling**: Supports multiple output targets (Original x2, x3, x4 or specific pixel counts like 1MP to 6MP).

---

## 🛠️ Requirements

The app runs on Windows 10 or 11. GPU and model file requirements depend on the selected model.

| Backend | GPU | Model files |
| --- | --- | --- |
| ONNX Runtime / DirectML | NVIDIA, AMD or Intel with DirectX 12 and DirectML support | One `.onnx` file per model |
| Kandinsky / CUDA | NVIDIA GPUs with [compute capability 12.0](https://developer.nvidia.com/cuda/gpus), including the GeForce RTX 50 series | `kandinsky_image_sr_2.0_fp8.safetensors` and `ae.safetensors` |

---

## 🚀 Getting Started

### 📥 Download
You can download the latest version from the [Releases Page](https://github.com/kirinonakar/rust_upscaler/releases).<br>

### 1. Install LibTorch and download models

**ONNX users can skip LibTorch.** The app starts without Torch DLLs.

1. For Kandinsky, open `rust_upscaler.exe` and choose **LibTorch → Download and install... (2 GB)**.
   If you already have LibTorch or ComfyUI Portable, choose **LibTorch → Install from folder...** instead.
2. Download the models separately and place them in the **`models` folder next to `rust_upscaler.exe`**.
   For ONNX, download a compatible `.onnx` file from [OpenModelDB](https://openmodeldb.info/).
   For Kandinsky, [download both checkpoints](#download-kandinsky-models) and rename the VAE to `ae.safetensors`.
3. Restart the app or select the folder with **Models → Browse...** to refresh the model list.

Example folder with both types of models

```text
rust_upscaler.exe
DirectML.dll
models/
    example.onnx
    kandinsky_image_sr_2.0_fp8.safetensors
    ae.safetensors
```

To use an existing model collection, choose **Models → Browse...**. The app
refreshes the list immediately and saves the folder path in `model-folder.json`
beside the executable. Choose **Default** to return to the original `models`
folder. Changing folders leaves your files in place.

#### ONNX compatibility and recommended models

- **Floating Point**: When using GPU acceleration (DirectML, CUDA), transformer models such as HAT, DAT, and SwinIR may encounter overflow (NaN errors or black images) in FP16 precision. Please use FP32 for these architectures. DRCT models may be compatible with FP16.
- **Dynamic Shapes**: Models with static input shapes are not supported. If your ONNX model has a fixed resolution, it must be re-converted to use **Dynamic Axes** to work with various image dimensions and tiling.
- **Model Conversion**: Use [Python_onnx](https://github.com/kirinonakar/Python_onnx) to convert and optimize models for compatibility with this application.
- **Tiling**: For HAT-based models, a tile size of 256x256 is recommended to stay within memory limits.

**Recommended models**
(You can download models from [OpenModelDB](https://openmodeldb.info/))

Anime
- Real-ESRGAN_x4plus_anime_6B
- Real_HAT_GAN_sharper (FP32 only, 256x256 tile recommended)

Real
- Real-ESRGAN_x4plus
- 4xNomos8kDAT (FP32 only)
- Real_HAT_GAN_SRx4 (FP32 only, 256x256 tile recommended)
- 4xNomos8kSCHAT-L (FP32 only, 256x256 tile recommended)
- 4xNomos8kSCHAT-S (FP32 only, 256x256 tile recommended)
- 4xRealWebPhoto_v4_drct-l (Dynamic Axes only)

*My favorite model is 4xNomos8kDAT.

*Real-CUGAN is not supported.

### 2. Processing Images
1.  Launch the application.
2.  Choose an ONNX model or the Kandinsky FP8 checkpoint from the **Model** dropdown. Kandinsky loads `ae.safetensors` automatically.
3.  Choose the **Output Scale** (e.g., x4).
4.  **Drag and Drop** your images or folders onto the window or use the file picker.
5.  Check the progress bar and wait for the "Processing completed!" message.
6.  **Output** — The app saves `name_upscaled.png` in the original or selected output folder. If the name is taken, it tries `name_upscaled_2.png`, `name_upscaled_3.png`, and so on. The preview is limited to 1024 pixels on its longer side. This limit only applies to the preview.

### 3. Build from source
The following command builds and runs the GUI. ONNX works out of the box. Kandinsky requires a matching `kandinsky_backend.dll` and LibTorch.

```bash
cargo run --release
```

To embed the Kandinsky backend in the same executable, follow the [build instructions below](#build-requirements).

---

<a id="kandinsky-imagesr-20-on-rtx-5090"></a>

## Kandinsky ImageSR 2.0

The current CUDA build targets `sm_120` and has been tested on the GeForce RTX 5090.
Other GPUs with the same compute capability, such as the RTX 5080 and RTX 5070,
are expected to work if they have enough free VRAM for the selected image size.
The RTX 40 series and earlier cannot run these CUDA kernels. You can still use
ONNX models with DirectML on those GPUs.

To use Kandinsky in the GUI, [install LibTorch](#install-libtorch-in-the-app),
[download both models](#download-kandinsky-models), and select the FP8 checkpoint
from the **Model** dropdown. You can switch back to an ONNX model at any time.

For source builds, the `kandinsky` feature embeds the CUDA backend in the GUI
and builds a console program. Both use Rust, LibTorch C++/ATen and native CUDA
kernels. There is no Python process, Python runtime, ComfyUI server, Triton or
SageAttention dependency.

### Build requirements

Tested on Windows x64 with the Rust MSVC toolchain, MSVC 14.44, CUDA Toolkit
12.8 (`nvcc` on PATH), and CUDA LibTorch 2.14.1+cu130. Use a CUDA-enabled
LibTorch distribution with its matching headers, import libraries and DLLs.
The CUDA kernels target `sm_120`. The build script selects MSVC 14.44 unless
already in a Visual Studio developer shell.

### Build with ComfyUI Portable's LibTorch

If ComfyUI Portable includes a CUDA-enabled PyTorch installation, you can
reuse its C++ headers, libraries and DLLs without downloading LibTorch
separately. Open PowerShell in the repository root and adjust the first
line to match your ComfyUI installation. The portable package uses the
folder name `python_embeded`.

```powershell
$comfy = "D:\ComfyUI_windows_portable"
$env:LIBTORCH = Join-Path $comfy "python_embeded\Lib\site-packages\torch"
Test-Path "$env:LIBTORCH\include\ATen\ATen.h"
Test-Path "$env:LIBTORCH\lib\torch_cuda.lib"
Test-Path "$env:LIBTORCH\lib\torch_cuda.dll"
```

If all three checks return `True`, run the build in the same window.

```powershell
.\build-kandinsky.cmd
```

If a check returns `False`, verify that `LIBTORCH` points to the `torch`
folder containing both `include` and `lib`. If the CUDA files are missing,
use the standalone option below.

To reuse the path in future PowerShell sessions, optionally save it for
your Windows user account.

```powershell
[Environment]::SetEnvironmentVariable("LIBTORCH", $env:LIBTORCH, "User")
```

### Build with standalone LibTorch

If you already have a CUDA LibTorch distribution, set its root directory
and run the same build script from the repository root.

```powershell
$env:LIBTORCH = "D:\libtorch"
.\build-kandinsky.cmd
```

### Model setup

Both options package the two executables and `DirectML.dll` in
`target\Kandinsky-5090`. Keep these files together. The app starts and runs
ONNX without LibTorch. The Kandinsky build embeds the small native backend.
The plain Cargo build requires a separate matching `kandinsky_backend.dll`
beside the executable or in an existing installed runtime for online installation.

### Install LibTorch in the app

Open `rust_upscaler.exe` from a writable directory. Choose either option in
the **LibTorch** menu.

- **Download and install** downloads the Windows PyTorch 2.14.1+cu130 wheel
  (about 2 GB) with Windows curl, checks SHA-256 and extracts the runtime DLLs.
  Allow 6 GB free during installation. Python is unnecessary.
- **Install from folder** copies DLLs from a trusted matching LibTorch root,
  Torch library directory or ComfyUI Portable root.

Both programs use the installed `kandinsky-runtime` directory beside the
executables. Legacy DLLs beside the executable also work in the Kandinsky build.
Restart before reinstalling if the runtime is already loaded. Install the
model checkpoints separately.

### Download Kandinsky models

Download both files from Hugging Face and save them together in
`target\Kandinsky-5090\models` or your selected model folder.

| Download | Size | Save as |
| --- | ---: | --- |
| [Kandinsky ImageSR 2.0 FP8](https://huggingface.co/visualbruno/Kandinsky-ImageSR-2.0/resolve/main/kandinsky_image_sr_2.0_fp8.safetensors?download=true) | 4.03 GB | `kandinsky_image_sr_2.0_fp8.safetensors` |
| [FLUX VAE (BF16, Diffusers format)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/main/vae/diffusion_pytorch_model.safetensors?download=true) | 168 MB | `ae.safetensors` |

**Rename the VAE** from `diffusion_pytorch_model.safetensors` to `ae.safetensors`
so the app can find it.

The selected folder can also contain ComfyUI's `diffusion_models` and `vae`
subdirectories. Keep the checkpoints unchanged while loading.

### Running

Select the FP8 file in `rust_upscaler.exe` or use the console program.

```powershell
.\target\Kandinsky-5090\kandinsky.exe input.png output.png 4
.\target\Kandinsky-5090\kandinsky.exe input.png output.png 2 "D:\My Models"
```

The CLI uses the GUI's saved folder by default. An optional final folder
argument takes priority over the CLI environment variable `KANDINSKY_MODELS`.
Both override the saved folder for that run only.

The CLI accepts 2 or 4. Both use one flow step at creativity 4, a 1024×1024
output tile, 25% nominal overlap, replicated borders and Hann pixel blending.
The GUI uses 4× followed by Lanczos resizing for 3×. Megapixel targets use
2× when that covers the target area and 4× otherwise, followed by resizing.
Images are converted to 8-bit RGB. A batch shares one GPU model instance.

The fast path dynamically quantizes activations for FP8 scaled matrix
multiplication, reuses the packed activation and scale buffers across
layers, and shares one quantization across Q/K/V. Attention uses ATen SDPA. Custom
CUDA kernels fuse residual updates with adaptive layer normalization and
RMS normalization with rotary embeddings. The VAE runs in BF16 and uses
a tiled transpose between convolution and group normalization. Overlapping
tiles are blended on the GPU in FP32 before rounding to RGB8. The rolling
buffer uses up to 16 MiB per 1024 pixels of output width. To retain
BF16 activations in the transformer too, set `KANDINSKY_BF16=1` before
launch. This expands the FP8 weights once and uses more VRAM. Only the
exact value `1` enables this mode. Set `0` or unset the variable to restore
FP8. Floating-point results can differ from ComfyUI.

To run the GPU smoke test, set `KANDINSKY_MODELS`, copy the installed
`kandinsky-runtime` folder under `target\release\deps` and use the same
MSVC developer shell as for the build.

```text
cargo test --release --features kandinsky --bin kandinsky -- --include-ignored
```

Architecture and tiling reference
[NidAll/ComfyUI-Kandinsky-ImageSR2](https://github.com/NidAll/ComfyUI-Kandinsky-ImageSR2/tree/9babb2e).

---

## 🔧 Technical Overview

This project is built using a modern Rust stack:
*   **[Slint](https://slint.dev/)**: Reactive UI framework for the frontend.
*   **[ort](https://github.com/pykeio/ort)**: High-performance ONNX Runtime bindings for inference.
*   **[image-rs](https://github.com/image-rs/image)**: Image decoding and encoding.
*   **[DirectML](https://docs.microsoft.com/en-us/windows/ai/directml/dml-intro)**: Windows-native machine learning acceleration.

---

## 🔦 Optimization Details

- **Memory Management**: Images are normalized and converted to tensors on the fly. Heavy tensors are kept on the GPU as much as possible to minimize data transfer latency.
- **Fast PNG Compression**: We utilize the `image` crate's `PngEncoder` with `CompressionType::Fast` and `FilterType::NoFilter` to avoid the "PNG bottleneck" common in high-resolution upscaling apps.
- **Process Decoupling**: Inference runs on a dedicated background thread to keep the Slint UI responsive and prevent "App Hangs."

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### Slint License Notice

The user interface of this application is built with **[Slint](https://slint.dev/) 1.15.1** (Copyright © SixtyFPS GmbH). Slint is triple-licensed; you may use it under any one of the following:

- **[Slint Royalty-free Desktop, Mobile and Web Applications License](https://github.com/slint-ui/slint/blob/master/LICENSES/LicenseRef-Slint-Royalty-free-2.0.md)** – free of charge for proprietary desktop, mobile, and web applications, provided the Slint attribution (the `AboutSlint` widget and the "Made with Slint" badge) is displayed.
- **[GNU General Public License v3 (GPLv3)](https://github.com/slint-ui/slint/blob/master/LICENSES/GPL-3.0-only.txt)** – free of charge for GPL-compatible open source projects, including embedded systems.
- **[Commercial License](https://slint.dev/pricing)** – for proprietary applications, including embedded systems, with no attribution obligation.

The source code of this project is released under the MIT License (see above) and uses Slint under the **Slint Royalty-free License**. The Slint attribution is provided by the "Made with Slint" badge on this page, and all Slint license notices in the source code are kept unmodified.

Slint is a trademark of SixtyFPS GmbH. Full license texts are available in the [LICENSES folder](https://github.com/slint-ui/slint/tree/master/LICENSES) of the Slint repository.

---

*Enjoy crystal-clear images with Rust! 🦀✨*
