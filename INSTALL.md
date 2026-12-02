---
title: Installation
weight: 2
---

## Build dependencies

Rust (via [rustup](https://rustup.rs/)) plus a C toolchain, cmake, pkg-config, libclang, and ALSA headers:

```bash
# Debian/Ubuntu:
sudo apt install build-essential cmake pkg-config libclang-dev libasound2-dev

# Fedora:
sudo dnf install gcc gcc-c++ cmake pkg-config clang-devel alsa-lib-devel

# Arch:
sudo pacman -S base-devel cmake pkgconf clang alsa-lib
```

For the authoritative list, see [`test-containers/Dockerfile.vulkan`](test-containers/Dockerfile.vulkan).

## Install

```bash
cargo install voicsh
```

This installs everything (Whisper and Parakeet speech recognition, microphone, portal). The build fetches a prebuilt ONNX Runtime; for offline builds see [DEVELOPMENT.md](DEVELOPMENT.md#parakeet-backend).

Error correction is experimental and opt-in:

```bash
cargo install voicsh --features error-correction,symspell
```

## GPU acceleration

By default voicsh runs on CPU. GPU feature gates are available but **untested and unverified** — expect rough edges:

| Backend | Flag | Prerequisites |
|---------|------|---------------|
| NVIDIA  | `--features cuda` | [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) ≥ 11.0 |
| Cross-platform | `--features vulkan` | [Vulkan SDK](https://vulkan.lunarg.com/) — on Ubuntu: `libvulkan-dev mesa-vulkan-drivers vulkan-tools glslc` |
| AMD (discrete) | `--features hipblas` | [ROCm](https://rocm.docs.amd.com/) |
| CPU optimized | `--features openblas` | `libopenblas-dev` / `openblas` |

Verify with `voicsh check` (shows detected GPU hardware and compiled backend).

## Runtime dependencies (mic mode only)

Text injection needs one of:
- **Nothing extra** on GNOME 45+ / KDE 6.1+ (uses xdg-desktop-portal)
- `wtype` for wlroots compositors (Sway, Hyprland)
- `ydotool` + `ydotoold` as fallback

`wl-clipboard` (`wl-copy`) is required for clipboard access.

```bash
voicsh check    # verify what's available
voicsh init     # auto-detect and configure the best backend
```

Pipe mode (`cat file.wav | voicsh`) has no runtime dependencies.
