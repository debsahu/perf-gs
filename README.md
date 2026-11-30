# PERF-GS

[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://electronicarts.github.io/perf-gs/)
[![Languages: Python and Slang](https://img.shields.io/badge/languages-Python%20%2B%20Slang-CF7434)](#architecture-from-a-high-level)
[![Backends: Vulkan and D3D12](https://img.shields.io/badge/backends-Vulkan%20%2B%20D3D12-355B3E)](#requirements)

**Efficient, extensible, dependency-free & low memory differentiable training in 10 seconds on an RTX 4090.**

Run COLMAP on a folder of photos directly in the PERF-GS standalone app, or open an existing COLMAP scene. Then train a 3D Gaussian Splatting model with Slang on Vulkan or D3D12.<br>
On an **RTX 4090**:
- *Quality* preset averages **27.90 dB PSNR in 22.68 seconds** across the nine Mip-NeRF 360 scenes.
- *Ultrafast* preset averages **27.13 dB in 10.51 seconds** on the same card.<br>

The **Quality+** preset continues training until PSNR on training views levels off. On an **RTX 4090**, it averaged **28.227 dB held-out PSNR** across the same nine scenes, with a mean training loop of **2 min 2 s**.

[RTX 4080 comparison with LiteGS, SAD-GS and FastGS](docs/benchmarks.md#rtx-4080-comparison)

As of November 2026, **perf-gs** is, to the best of our knowledge, the fastest publicly available open-source 3D Gaussian Splatting trainer, outperforming competitors such as [LiteGS](https://github.com/MooreThreads/LiteGS), [SAD-GS](https://github.com/LinjieLyu/SADGS) and [FastGS](https://github.com/fastgs/FastGS) in training speed while delivering competitive or superior reconstruction quality, with low VRAM usage.<br>

For GPUs with less VRAM, Balanced streams training images from system RAM. On the **6 GB RTX 4050 Laptop GPU** at 30 W, it averaged **139.88 s per scene** and **2.80 GiB at loop end** across the nine Mip-NeRF 360 scenes. [Laptop preset comparison](#rtx-4050-laptop-gpu) · [VRAM and system RAM breakdown](docs/benchmarks.md#where-memory-goes)

[Quickstart](#quickstart) - [Fork additions](#fork-additions) - [Benchmarks](#mip-nerf-360) - [Gallery](#reconstructions)

<div align="center">

![The Stump training timer reaches 9.21 seconds at step 3,000, then the camera orbits the reconstruction.](assets/stump-demo.webp)

*Stump - Ultrafast - RTX 4090 - real-time training* - [Open GIF](assets/stump-preview.gif) - [Full-resolution WebP](assets/stump-rtx4090-orbit.webp)

</div>

**9.21 s for 3,000 optimization steps.** Playback starts with the training loop. Before the clip, the hub spent 0.38 s loading Stump, 0.53 s waiting for Start, and 2.95 s preparing training. The result appeared **13.08 s after scene open**. The same loop took 8.96 s in a separate unrecorded hub run and 8.95 s in the original headless benchmark.



<a id="architecture-from-a-high-level"></a>

## Overview

The goal was allowing hundreds of experiments in a day on a single consumer GPU. On our RTX 4090, Ultrafast preset runs the whole nine-scene Mip-NeRF 360 dataset in 94.6 seconds. Loading the photos, initializing the splats, scoring the held-out views and exporting the model take some minimal additional time.

<details>
<summary><strong>Trainer design</strong></summary>

[Initialization](#initialization) [Forward pass](#forward-passes) [Backward passes](#backward-passes) [Densification](#densification) [Presets](#presets)

<a name="why-slangpy-and-slang"></a>

### Trainer architecture

We started with **SlangPy** so we could write the training schedule in Python and work directly on the renderer in Slang. The goal was finding a balance between efficiency and modularity, and a Python training loop frontend, with a Slangpy-based Python backend and kernels written in Slang gave us exactly what we needed.<br>
Python picks a training camera, sets the learning rates and decides when to grow the model. SlangPy compiles each shader entry point from source and caches the kernel for the session, its Python RHI allows toeasily orchestrate shader dispatches. There's no separate native extension to build.

A *primitive* supplies its projection, its coverage at a pixel, and its color. The *compositor* takes care of blending it over what's behind it. With Slang.D we can mark the projection and coverage functions as differentiable. Change the math in one of those functions and Slang generates its derivatives from the same source. For performance reasons, we still need to write the outer shell's backward passes ourselves. There's a small disk primitive in the tests that uses the same forward blend loop with its own coverage function. [Primitive interfaces](https://github.com/electronicarts/perf-gs/blob/HEAD/shaders/core/interfaces.slang) - [Disk primitive test](https://github.com/electronicarts/perf-gs/blob/HEAD/tests/test_disk_primitive.py)

Vulkan is the cross-platform target. D3D12 on Windows uses the same shader sources. Training has no CUDA or PyTorch dependency. One detail that mattered across vendors was wave size. We've run Vulkan training on Windows with the Nvidia RTX 4050 Laptop GPU, Nvidia RTX 4080, Nvidia RTX 4090 and AMD Radeon RX 7900 XT. Linux and macOS are unverified, yet.

<a name="where-the-first-splats-come-from"></a>

### Initialization

COLMAP gives us camera poses and a sparse cloud of colored points. Each point becomes a round splat. Its color initializes the constant spherical harmonic coefficient, its opacity starts at 0.1, and its initial scale comes from the root-mean-square distance to its three nearest neighbors. That lets a dense patch of points start with smaller splats than a sparse one.

We also seed geometry between those points. We take up to 28 anchor photos from the training split, rectify stereo pairs and match them in both directions. We then triangulate matches that agree left-to-right and right-to-left, then check where the 3D point lands in a third training photo. We keep it if the color agrees and this adds up to 256,000 splats in places the sparse reconstruction may barely have sampled, which helps speeding up initial convergence.

Taking inspiration from [PPISP](https://research.nvidia.com/labs/sil/projects/ppisp/), for a single-camera reconstruction we fit one radial falloff strength during setup and apply it when rendering. Otherwise the trainer uses a flat response. [Stereo initialization](https://github.com/electronicarts/perf-gs/blob/HEAD/src/trainer/data/stereo.py) - [Lens fit](https://github.com/electronicarts/perf-gs/blob/HEAD/src/trainer/data/lens_calibration.py)

<a name="drawing-one-training-view"></a>

### Forward passes

One ordinary step records the forward render, image loss, backward passes and Adam update in one GPU submission. After growth, we reorder splats along a Morton curve so nearby splats sit together in memory. At the start of a view the GPU can then cull an off-screen cluster of 128 splats with one bounding-box test. The renderer projects each surviving Gaussian to an ellipse, counts the 8 × 8 pixel tiles it overlaps, and evaluates its view-dependent color if it touches the image. We use Mip-Splatting here. The training cameras set a 3D smoothing scale for each splat, and a 2D filter widens small projected footprints while compensating their opacity.

A large splat can touch many tiles. Sorting a depth key for every copy would repeat a lot of work. We sort splats by depth **once per view**, emit the splat-tile pairs in that order, then do a stable GPU radix sort on just the tile ID. Each tile gets a front-to-back list. The blend skips alpha below 1/255 and stops a pixel once its remaining transmittance falls below 0.0001. The loss compares the render with the training photo using pixel error and SSIM. The SSIM shader filters each 11 × 11 neighborhood first along rows, then along columns. [Rasterizer](https://github.com/electronicarts/perf-gs/blob/HEAD/src/trainer/backend/render/rasterizer.py) - [SSIM shader](https://github.com/electronicarts/perf-gs/blob/HEAD/shaders/losses/ssim_loss.slang)

<a name="the-backward-passes"></a>

### Backward passes

We take inspiration from recent work on per-splat backward pass parallelization (instead of per-pixel parallelization), see [TamingGS](https://arxiv.org/abs/2406.15643), but improve much further on its design, implementation and optimization. Every 32 splats in a tile, the forward pass saves the accumulated RGB and remaining transmittance for each active pixel, which we later use to reconstruct color and transmittance during the gradient backward pass.

Indirect dispatches are used to schedule work-lists for each 32-splat-group/wave, meaning in the gradient bwd pass, each lane takes one splat, uses wave-instrinsics to reconstruct its place/factor in the localized blending, and adds up contributions from the tile's pixels in registers, which cuts the number of threads trying to add to the same gradient in memory (reducing atomic contention).

Once those contributions have been summed across tiles, a separate pass differentiates the projection once per contributing splat. Another pass handles spherical harmonic color and its dependence on view direction. Adam updates the parameters in 32-bit float (and we use int64 atomics for better cross-platform compatibility). Its two running moments are stored in bfloat16 with stochastic rounding, which halves the storage for those moments and lets small updates accumulate. [Blend backward](https://github.com/electronicarts/perf-gs/blob/HEAD/shaders/rasterize/tile_binned/backward_persplat.slang) - [Projection backward](https://github.com/electronicarts/perf-gs/blob/HEAD/shaders/rasterize/tile_binned/projection_backward.slang) - [Adam precision](https://github.com/electronicarts/perf-gs/blob/HEAD/shaders/common/adam_precision.slang)

<a name="deciding-where-to-grow"></a>

### Densification

We use a modified version of *structure-aware densification* from [SAD-GS](https://vcai.mpi-inf.mpg.de/projects/SAD-GS/). During growth, every tenth step samples a structure tensor built from RGB gradients in the training photo, this gives us an estimate of the *local image frequency*. The shader projects the splat's three axes into that view and scores each projected length against that frequency. Think of a long splat on a fence: seen end-on it might cover a couple of pixels, but from the side it might stretch across several slats. We accumulate those observations across cameras before deciding which axes to split.

Every 500 steps during growth, a splat can split if over 64% of its eligible observations vote for more detail and its screen-position loss gradient is large enough. Depending on which axes need subdivision, one parent can become two, four or eight children. On the intervening 100-step growth updates, we use an [AbsGS](https://arxiv.org/abs/2404.10484)-style update driven by accumulated screen-position gradients. Small splats with a large gradient can be cloned and larger ones can split. Growth updates can also prune splats with low opacity or little accumulated blend weight. With Quality's 4M cap, proposed splits can outnumber the free slots. We rank expansions by the parent's average screen-position gradient divided by the proposed family size and give space to whole families, strongest axis first. [Structure scoring](https://github.com/electronicarts/perf-gs/blob/HEAD/shaders/densify/score_structure_aware.slang) - [Split allocation](https://github.com/electronicarts/perf-gs/blob/HEAD/shaders/densify/rank_families.slang)

</details>

<details>
<summary><strong>Presets</strong></summary>

<a name="presets"></a>

All four presets use the renderer and growth rules above, but we change how many pixels and splats get work, where the photos live, and how long we keep refining. The timings and held-out PSNR below are means over the nine Mip-NeRF 360 scenes on the RTX 4090, with equal weight per scene.

#### Ultrafast

[A spatiotemporal blue-noise mask](https://developer.nvidia.com/blog/rendering-in-real-time-with-spatiotemporal-blue-noise-textures-part-1/) picks a quarter of the pixels for the backward pass, scales their gradients by four, and advances on the next visit to that camera, while SSIM still sees the full neighborhood. Degree-2 spherical harmonics and 3,000 steps gave **10.51 s at 27.13 dB**.

To isolate sparse pixel sampling advantages, run Ultrafast twice on the same scene and seed. Set `--stbn-pixel-fraction 1` on the second run. You get full pixel supervision with the same growth cap, color model and GPU image cache.

#### Balanced

Balanced runs for the same 3,000 steps with the same degree-2 color model, and uses every pixel for supervision. *It's the default*. It allows up to 2.6M splats and grows through step 1,900. We stream the current photo from RAM into a mapped GPU texture and compute its structure map when needed. On Bicycle alone, caching all 169 training photos takes 656 MiB of packed pixels and their structure maps add another 1,311 MiB before texture padding. Reusing those textures is how Balanced fits more splats in less VRAM than Ultrafast. It averaged **15.91 s at 27.40 dB**, with **2.81 GiB** of GPU memory at loop end versus Ultrafast's 5.29 GiB.

#### Quality

Here we still stream the photos and use every pixel. Moving from degree-2 to degree-3 spherical harmonics gives each color channel 16 coefficients instead of nine to fit changes with viewing angle. It can grow to 4M splats through step 1,900. For the next 200 steps, we sample one pixel per 4 × 4 block and estimate how much its RGB would change if a splat disappeared. The estimate accounts for the splats in front of it and the color that would show through from behind.

At step 2,100 the CPU ranks the removal costs collected on the GPU, and the GPU compacts the surviving splats. We aim to keep 75% of the live population and always keep splats we didn't observe during scoring. The final 1,400 steps refine the survivors. That gave **22.68 s at 27.90 dB** and 2.10M final splats on average. We tried the same 75% trim on Bicycle and Kitchen with the two faster presets. SSIM and LPIPS got worse in all four runs, so we left it out of those presets.

#### Quality+

This runs Quality's 3,500 steps and continues with the model it just trained. The splat count stays fixed and we keep the Adam state, final learning rates and loss weights. To decide when to stop, we render up to eight fixed training views every four passes' worth of updates (at least 100 steps). A cumulative gain of 0.05 dB in mean PSNR resets the counter. Three checks without that gain end the run. The held-out views are used for reporting. On the 4090 that bought another 0.33 dB on average, reaching **28.227 dB in 122.66 s** including the convergence checks. The four indoor scenes gained 0.69 dB on average and the five outdoor scenes gained 0.04 dB. [Preset settings and stopping rule](https://github.com/electronicarts/perf-gs/blob/HEAD/docs/usage.md#training) - [Benchmark results](#mip-nerf-360)

</details>

## Requirements

- **OS and Python.** Python 3.10+. Tested on Windows 11 and macOS (Apple Silicon via Vulkan / MoltenVK, with main-thread live viewer compatibility). Linux is unverified.
- **GPU.** Tested on Apple Silicon (MoltenVK), NVIDIA RTX 4050 Laptop GPU (6 GB), RTX 4080 (16 GB), RTX 4090 (24 GB) and AMD Radeon RX 7900 XT (20 GB). The rasterizer supports 32- and 64-lane waves and uses 64-bit integer buffer atomics (with split 2×32-bit carry emulation on MoltenVK) through Vulkan (default) or Direct3D 12 (Windows).
- **VRAM.** On Mip-NeRF 360, Balanced used 2.72-2.90 GiB at loop end on the RTX 4080 and 4090 and 2.76-2.95 GiB on the RX 7900 XT. Peak and viewer usage can be higher. [GPU memory measurements](docs/benchmarks.md)

## Quickstart
Perf-gs was designed to be extremely simple to setup and install.

1. Get **perf-gs.** You can:

   - **Clone with Git.**:
   ```powershell
   git clone https://github.com/electronicarts/perf-gs.git
   ```
   - Or **download a release.**: Open **Releases**, choose a version, then under **Assets** click **Source code (zip)**.
   - Or **download the latest source.**: Click **Code -> Download ZIP**.

2. **Open PowerShell in the project folder.**
3. **Setup venv and install PERF-GS (once)**: In PowerShell, run `py -3.11 --version`.

   - If you see `Python 3.11` followed by a patch number (for example, `Python 3.11.9`), Python is ready.
   - If you get an error, download and open the **Python install manager** from the [Python for Windows page](https://www.python.org/downloads/windows/). After installing it, reopen PowerShell in the project folder and run `pymanager install 3.11` to download and install Python 3.11.

   Once Python is ready, run these two commands, one at a time, to setup a virtual environemnt and install PERF-GS.

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -e .
   ```

4. **Open the training window.**  

   ```powershell
   .\.venv\Scripts\python.exe -m trainer.frontend.app --hub
   ```

5. **Open your photos or scene.** Click **Open dataset folder...**. For a folder of photos, click **Install reconstruction tools** if prompted, then **Reconstruct to COLMAP**. The hub estimates the camera poses and builds a sparse point cloud. An existing COLMAP scene opens directly.
6. **Train and save.** Once the point cloud appears, click **Start Training**. When training finishes, click **Export PLY...** to save your model.

<p align="center">
  <a href="assets/train_hub.png"><img src="assets/train_hub.png" width="49%" alt="Train scene in the hub after 3,000 steps, with the Export PLY button visible"></a>
  <a href="assets/room_hub.png"><img src="assets/room_hub.png" width="49%" alt="Room scene in the hub before training, with the Balanced preset selected"></a>
</p>

### Train from the command line

After step 3, you can train directly from PowerShell. From the project folder, run these commands to download the Truck sample (about 650 MB) and train it without opening a window.

```powershell
.\.venv\Scripts\python.exe scripts/data/download_tandt_db.py --set tandt
.\.venv\Scripts\python.exe -m trainer.frontend.app --scene "datasets/tandt/truck" --no-viewer --save-ply
```

For your own COLMAP scene, skip the download and replace `"datasets/tandt/truck"` with your folder path in quotes. The default is Balanced at 3,000 steps. With `--save-ply`, the model is saved in a timestamped folder under `outputs/train/` as `output.ply`.

Run `.\.venv\Scripts\python.exe -m trainer.frontend.app --help` to see every flag. If you already installed PERF-GS in an active Python environment, use `python` in place of `.\.venv\Scripts\python.exe`. [Presets and training settings](docs/usage.md#training) - [Evaluation and export flags](docs/usage.md#evaluation-and-ply-export)

[Hub walkthrough](docs/usage.md#interactive-hub) - [Datasets](docs/usage.md#datasets) - [First-run help](docs/usage.md#first-run-help)

Select **Quality+** in the hub or add `--preset quality+` to the training command. It starts with Quality’s 3,500 steps, then refines the same splats. [How Quality+ decides when to stop](docs/usage.md#quality-convergence)

<a id="rtx-4050-laptop-gpu-on-truck"></a>

## Fork additions

This fork extends upstream `perf-gs` with full blend-weight geometry backpropagation, native 3DGUT fisheye cameras with automatic circle/oval masking, custom PLY seeding (`--init-ply`), photometric appearance compensation (`--appearance-mode`), `--floater-suppression` presets and geometric floater pruning, FP32 regularization, high-resolution virtual crops, per-image loss masks, deterministic densification, large-scene memory guards, and Apple Silicon / MoltenVK support.

### Photometric appearance compensation

Per-view and per-lens photometric compensation during training (`--appearance-mode`), keeping exported `output.ply` files and standard raw evaluations neutral:

| flag | default | what it does |
|---|---|---|
| `--appearance-mode` | `none` | photometric appearance model: `none`, `ppisp`, `bilateral_grid`, `bilateral_ppisp`, or `ppisp_bilateral` |
| `--appearance-start-iter` | `500` | first training step to enable photometric appearance |
| `--bilateral-delay-iters` | `500` | delay after `--appearance-start-iter` before Stage 2 residual bilateral grid activates in `ppisp_bilateral` |
| `--appearance-lr` | auto | learning rate for appearance parameters (defaults to model-specific schedule) |
| `--bilateral-grid-shape` | `16,16,8` | 3D bilateral grid dimensions `W,H,L` (each `> 1`) |
| `--bilateral-tv-weight` | `0.05` | 3D total-variation smoothness regularization weight (`bilateral_*`) |
| `--bilateral-id-weight` | `0.01` | identity regularization weight (`bilateral_*`) |
| `--ppisp-reg-weight` | `0.01` | parameter regularization weight (`ppisp` / `ppisp_bilateral`) |
| `--eval-fit-appearance` | `false` | during `--run-report`, fit per-frame appearance on held-out views (splats & lens frozen) and report `*_appearance_fitted` alongside raw metrics |
| `--eval-fit-iters` | `100` | optimization steps per held-out view when `--eval-fit-appearance` is enabled |

- **`ppisp`** models per-frame exposure + `3×3` white balance and per-COLMAP-`camera_id` radial vignetting + C1 monotonic CRF in linear light with zero-mean anchoring, using a zero-atomic 2-pass FP32 workgroup reduction (`shaders/appearance/ppisp.slang`). Parameter and active-gradient buffers stay under `2 MiB` even across thousands of views.
- **`bilateral_grid`** fits per-frame `W×H×L` `3×4` RGB affine grids indexed by `(u, v, luma)` with exact luminance-guidance backward derivatives, 3D TV + identity regularization, and `groupshared` tile reduction + lock-free 32-bit FP32 CAS (`InterlockedCompareExchange`) into an `O(1)` active-frame gradient buffer (`shaders/appearance/bilateral_grid.slang`).
- **`bilateral_ppisp`** fits per-frame `W×H×L` **9-channel** linear-light PPISP grids (exposure + traceless `3×3` white balance per voxel, `shaders/appearance/bilateral_ppisp.slang`) — guaranteeing strict `0 → 0` black preservation with 25% less grid memory than 12-channel affine grids.
- **`ppisp_bilateral`** chains global zero-mean `ppisp` (exposure + WB only, warming up at `--appearance-start-iter`) into a residual 9-channel `bilateral_ppisp` grid (`bilateral_delay_iters` later) to prevent global-vs-local gauge fighting.

```bash
python -m trainer.frontend.app --scene SCENE --appearance-mode ppisp_bilateral --appearance-start-iter 500
```

### In-loop geometric floater pruning & presets

Opt-in `--floater-suppression {none,med,strong}` presets plus fine-grained post-densify and final floater removal (all `none`/`0` by default):

| flag | default | what it does |
|---|---|---|
| `--floater-suppression` | `none` | preset bundle: `none` (all off), `med` (balanced haze/near-camera removal preserving fine structure), or `strong` (aggressive cleanup). Automatically adds matched `--normal-loss-weight` and `--depth-normal-weight` when `--normal-dir` is supplied; explicit flags always override. |
| `--prune-cam-clearance` | `0.0` | prune splats closer than `fraction * scene_extent` to any training camera |
| `--prune-min-views` | `0` | prune splats visible in fewer than `N` training views |
| `--prune-haze-ang` | `0.0` | prune translucent haze splats with `s_max / min_cam_dist` above threshold |
| `--prune-haze-opacity` | `0.35` | opacity ceiling for `--prune-haze-ang` haze removal |
| `--prune-max-ang` | `0.0` | prune any splat with `s_max / min_cam_dist` above threshold regardless of opacity |
| `--floater-prune-min-opacity` | `0.0` | in-loop floater prune opacity floor while healing steps remain |
| `--final-prune-opacity` | `0.0` | final opacity floor prune after training before eval and PLY export |

### FP32 regularization and 48 MP virtual crops

Per-splat-mean FP32 weight decay inside `adamStep` plus multi-scale native-resolution virtual crops:

| flag | default | what it does |
|---|---|---|
| `--opacity-reg` | `0.0` | FP32 per-splat-mean opacity regularization in `adamStep` (typical `0.05–0.25`) |
| `--scale-reg` | `0.0` | FP32 per-splat-mean scale regularization in `adamStep` |
| `--needle-reg` | `0.0` | 1D needle aspect-ratio hinge weight on `s_max / s_mid > --needle-ratio` |
| `--needle-ratio` | `10.0` | aspect-ratio threshold above which `--needle-reg` activates |
| `--sh-rest-reg` | `0.0` | FP32 L2 decay weight on higher-order SH bands (1–3) |
| `--crop-scales` | `""` | comma-separated virtual crop zooms from native high-res photos (e.g. `1,2`) |
| `--crop-from` | `0` | first step to sample zoomed (`> 1x`) virtual crops |
| `--crop-center-bias` | `0.5` | center-biased vs uniform virtual crop placement probability in `[0, 1]` |
| `--mip-max-focal` | `0.0` | focal length cap for Mip-Splatting 3D filter (`0` = auto) |

Note: `--crop-scales > 1` is mutually exclusive with `--masks` (when combined with `--depth-dir` or `--normal-dir`, priors are sub-sampled to each crop rectangle and automatically skipped on zoomed crops where the cropped prior sub-grid is coarser than `0.5×` the render size, while `depth-normal` and `flatten` stay active).

### Per-image loss masks

| flag | default | what it does |
|---|---|---|
| `--masks` | none | folder of per-image loss masks (`<dir>/<image name>.png` or `<stem>.png`, `255` = keep) |
| `--invert-masks` | `false` | treat `255` as drop (`0` = keep) |

Masked-out pixels contribute no color/SSIM gradient and do not drive densification or pruning. Mutually exclusive with `--w-alpha > 0` and `--crop-scales > 1`.

### Apple Silicon / MoltenVK, deterministic densification & memory guards

- **Apple Silicon / MoltenVK & live viewer:** Emulates full-range `I64Atomic` with split `2×32`-bit carry adds (avoiding 32-bit fixed-point saturation) and runs the live viewer on the main thread with training on a worker thread for macOS AppKit compatibility.
- **Interactive Hub GUI (`--hub`):** Exposes `--appearance-mode` (including `ppisp_bilateral` and `bilateral_ppisp`), `--floater-suppression`, and `Downsample` directly beside `Preset` and `Iterations`, with full controls for resolution overrides (`--width` / `--height`), regularization, geometric floater pruning, fisheye auto-masking, geometry priors, eval appearance fitting, and file/folder pickers for optional `--init-ply`, `--masks`, `--normal-dir`, and `--depth-dir` inputs under *Advanced training settings*.
- **Deterministic densification:** Prefix-sum child slot allocation replaces atomic reservations, and `--cap-order {hash,index}` (`hash` default) picks a spatially uniform parent subset when hitting `--max-splats`.
- **Large-scene memory & dispatch guards:** `--image-residency compressed` keeps encoded image files in host RAM (`--target-prefetch`, default `4`), training targets stay `uint8`, storage buffers stay within 4 GiB, raster checkpoints split into 4 GiB chunks (and the viewer writes none), and `--max-sort-pairs` is bounded by device dispatch width.

### Native fisheye cameras (3DGUT) & custom PLY initialization

Supports COLMAP `THIN_PRISM_FISHEYE`, `OPENCV_FISHEYE`, `RADIAL_FISHEYE`, and `SIMPLE_RADIAL_FISHEYE` cameras natively without pinhole undistortion, while keeping pinhole (`camera_model == 0`) execution bit-identical:

| flag | default | what it does |
|---|---|---|
| `--init-ply` | none | external PLY (`x,y,z` + `red,green,blue` or `f_dc_0..2`) used instead of `sparse/0/points3D` |
| `--auto-fisheye-mask` / `--no-auto-fisheye-mask` | `true` | fits a clean geometric circle/oval mask per fisheye lens from sampled frames when `--masks` is omitted and routes it into `LOSS_MASK` |
| `--fisheye-mask-margin` | `0.09` | inward radial trim fraction from the detected dark border to exclude camera bezel/rim halo (e.g. `0.04–0.05` for wider outer FoV, `0.09` default) |
| `--fisheye-mask-fov` | `0.0` | optional full-FoV angular cutoff in degrees (`0` = geometric/detected limit) |

- **Differentiable 3DGUT projection:** Uses a 7-sigma-point Unscented Transform (`shaders/primitives/gaussian/project.slang`) for fields of view past 180° (`z <= 0`), view-cone cluster culling, Mip-Splatting 3D filter computation, structure-aware densification scoring, and geometry-prior ray unprojection.
- **Fisheye guards:** Automatically skips `--stereo-init` and `--auto-lens` on fisheye views, and rejects `--crop-scales > 1`. Note: captures with an operator/monopod inside the lens circle still need explicit `--masks`.

```bash
# Operator-free 360 capture (e.g. DJI Avata 360) — auto circle/oval masking needs no --masks folder
python -m trainer.frontend.app --scene SCENE --init-ply dense/seed.ply \
    --width 1280 --height 1280 --mip-splatting

# Dual-fisheye rig with operator/monopod & Spirula normals (e.g. Osmo 360 v1)
python -m trainer.frontend.app --scene SCENE --init-ply dense/seed.ply \
    --width 1280 --height 1280 --masks masks/ --normal-dir normals/ \
    --normal-encoding spirula --normal-loss-weight 0.1 --depth-normal-weight 0.05 \
    --flatten-loss-weight 1.0 --mip-splatting
```

Tests: `tests/test_fisheye.py` (COLMAP fisheye loading, `--init-ply`, round-trip unprojection, >90° GPU forward pass, 3DGUT finite-difference gradients with/without Mip-Splatting, `GEOM_PRIORS`, and auto-masking).

### Combined normals + anti-floater example

```bash
python -m trainer.frontend.app --scene SCENE --preset quality \
    --iters 8000 --densify-to 2900 --mip-max-focal 2000 \
    --normal-dir NORMALS --normal-loss-weight 0.2 \
    --depth-normal-weight 0.05 --flatten-loss-weight 1.0 \
    --opacity-reg 0.15 --scale-reg 0.015 --needle-reg 2.0 --needle-ratio 4.0 \
    --z-near-cull 0.20 --prune-scale3d 0.15 --prune-blend-weight 0.5 \
    --prune-cam-clearance 0.20 --prune-min-views 3 \
    --prune-haze-ang 0.035 --prune-haze-opacity 0.35 --prune-max-ang 0.08 \
    --final-prune-opacity 0.01 --image-residency stream
```

## Depth and normal priors

Optional geometry losses, all off by default. Without these flags training is unchanged.

```bash
python -m trainer.frontend.app --scene SCENE --preset quality \
    --normal-dir NORMALS --normal-loss-weight 0.2 \
    --depth-dir DEPTH --depth-loss-weight 1.0 \
    --depth-normal-weight 0.05 --flatten-loss-weight 1.0
```

| flag | default | what it does |
|---|---|---|
| `--depth-dir`, `--normal-dir` | none | prior folders, `<dir>/<image name>.<ext>` or `<dir>/<stem>.<ext>` |
| `--depth-loss-weight` | 0 | depth prior term (needs `--depth-dir`) |
| `--normal-loss-weight` | 0 | normal prior term (needs `--normal-dir`) |
| `--depth-normal-weight` | 0 | rendered normal vs the normal of the rendered depth; no prior |
| `--flatten-loss-weight` | 0 | mean of each splat's smallest scale; no prior |
| `--depth-source` | `center` | `center`: blended z of the means. `plane`: the pixel ray meets the blended splat plane |
| `--depth-loss-space` | `disparity` | `disparity` 1/D - 1/Dg, `metric` D - Dg, `ssi` 1/D - (a/Dg + b) with a per-frame fit |
| `--normal-loss` | `l1` | `l1` over components, or `cos` (1 - cos) |
| `--normal-encoding` | `gray128` | 8-bit normal PNGs: `gray128` code 128 is 0 and (128,128,128) is invalid; `spirula` black is invalid |
| `--geom-min-alpha` | 0.5 | pixels with less rendered alpha get no image term |
| `--geom-from` | 0 | first step of the three image terms; before it nothing is composited, decoded or uploaded |
| `--geom-units-per-meter` | 1 | for scenes not in metres |

**How it works.** A per-splat pass computes each splat's camera-frame normal (its smallest-scale axis, turned to
face the camera along the splat's own view ray) and its depth. The forward composites both with the color's blend
weights. Reverse-bucket `geomBlendBackward` (`shaders/rasterize/tile_binned/geom_blend_backward.slang`) reuses the
forward pass's raster checkpoints (with no extra checkpoint buffers) to backpropagate full blend-weight gradients
(`dL/dalpha`, `dL/dA`) through transmittance and alpha to opacity, 2D covariance/scales, rotations, and means in
addition to the per-splat feature gradients. The image terms are means over their supervised pixels, scaled by 3WH, so a weight means what
it means beside a per-pixel-mean L1 (this trainer sums its photometric loss over pixels). Flatten is a mean over live
splats with the same scale. Counts and sums are exact integers or 64-bit fixed point, so they do not depend on
thread order. A rendered depth under 1 mm is invalid (that bounds every disparity sum), and a plane depth over 10 km
too; both limits are in metres, through `--geom-units-per-meter`. Only training views' priors are loaded. The live
viewer binds a one-element stub for the geometry buffers and composites nothing; the trainer's geometry buffers are
counted in the VRAM plan and the run report.

**Priors.** Depth: 16-bit PNG in millimetres or float32 TIFF in metres, 0 = invalid. A saturated code 65535 is
skipped as invalid. Normals: 8-bit RGB PNG or float32 3-channel TIFF, OpenCV camera frame, facing the camera. A
prior keeps its own grid, which must have its image's aspect, and is sampled nearest at the pixel center. Bilinear
would smear the invalid code into valid pixels. Priors are held in host RAM as PNG bytes and decoded a few views
ahead, in every image residency.

**Load check.** On up to 8 views, at least 99% of valid normals must face the camera (dot with the pixel's own view
ray below 0, never a test of n.z), the 1st and 99th percentile of |n| must be within 0.02 of 1, and no |n| may
exceed 1.1. A map that points away from the camera, or is read with the wrong encoding, stops the run. A map with no
valid pixel stops it too; one under half valid only warns (partial maps are legitimate). A float TIFF with an
orientation tag other than 1 is refused: the decoder would turn its pixels but not its normal vectors.

**Not supported with these terms:** the per-pixel reference backward and STBN. Both are refused. When combined with `--crop-scales > 1`, priors are sub-sampled to each virtual crop rectangle and skipped on zoomed crops where the cropped prior sub-grid is coarser than `0.5×` the render size (while `depth-normal` and `flatten` stay active).

Tests: `tests/test_geometry_priors.py` (GPU: loss gradients against central differences of a float64 reference,
the backward against weights read back from the forward, the feature chain against host differences, flatten,
resolution independence, forward and no-flag identity) and `tests/test_geometry_loader.py` (formats, encodings,
the load check, the grid, the streamed cache).

## RTX 4050 Laptop GPU

On a Dell XPS 14 9440 with a 6 GB RTX 4050 Laptop GPU and a 30 W enforced power limit, we tested the three presets at seed 42. The three datasets contributed 246 held-out views from nine Mip-NeRF 360 scenes, 70 from Train and Truck, and 62 from DrJohnson and Playroom. Each row gives equal weight to its completed scenes.

| Dataset | Preset | Scenes | Steps | Train loop | PSNR ↑ | SSIM ↑ | VGG LPIPS ↓ | Final splats | End VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mip-NeRF 360 | Ultrafast | 5/9 | 3,000 | 69.54 s | 24.575 dB | 0.6957 | 0.3031 | 1.59M | 3.86 GiB |
| Mip-NeRF 360 | Ultrafast (stream where required) | 9/9 | 3,000 | 90.50 s | 27.112 dB | 0.7935 | 0.2566 | 1.43M | 3.20 GiB |
| Mip-NeRF 360 | Balanced | 9/9 | 3,000 | 139.88 s | 27.395 dB | 0.8143 | 0.2228 | 2.07M | 2.80 GiB |
| Mip-NeRF 360 | Quality | 9/9 | 3,500 | 191.41 s | 27.893 dB | 0.8285 | 0.1996 | 2.10M | 4.77 GiB |
| Tanks & Temples | Ultrafast | 2/2 | 3,000 | 73.91 s | 23.921 dB | 0.8379 | 0.1954 | 1.37M | 3.71 GiB |
| Tanks & Temples | Balanced | 2/2 | 3,000 | 105.40 s | 24.104 dB | 0.8507 | 0.1748 | 1.73M | 2.60 GiB |
| Tanks & Temples | Quality | 2/2 | 3,500 | 123.24 s | 24.466 dB | 0.8579 | 0.1660 | 1.30M | 4.60 GiB |
| Deep Blending | Ultrafast | 2/2 | 3,000 | 51.04 s | 29.890 dB | 0.9036 | 0.2741 | 1.02M | 4.60 GiB |
| Deep Blending | Balanced | 2/2 | 3,000 | 84.99 s | 29.914 dB | 0.9078 | 0.2585 | 1.70M | 2.73 GiB |
| Deep Blending | Quality | 2/2 | 3,500 | 115.19 s | 30.191 dB | 0.9114 | 0.2458 | 1.83M | 4.72 GiB |

Ultrafast exceeded the GPU memory budget during setup on Bonsai, Counter, Kitchen and Room. The stock row averages the scenes that completed with the preset defaults. The “stream where required” row adds the affected scenes, rerun with training images streamed from system RAM. The per-scene CSV records each override and the original capacity error. The trainer also reduces the splat capacity automatically when needed. The CSV lists the requested and effective capacities for each run.

Training used headless Vulkan. Loop time excludes setup, held-out evaluation and export. VRAM is process-local GPU memory at loop end. Graphdeco scored RGB8 renders and averaged each metric over held-out views within a scene. Mip-NeRF 360 used quarter resolution outdoors and half indoors, Tanks & Temples used half resolution and Deep Blending used full resolution. [All 39 measurements](docs/NVIDIA_GeForce_RTX_4050_Laptop_GPU_benchmarks.csv) · [Laptop and software versions](docs/NVIDIA_GeForce_RTX_4050_Laptop_GPU_system.txt) · [Reproduce the laptop benchmark](docs/benchmark-rtx4050.md) · [Truck timing investigation](docs/benchmarks.md#truck-timing-and-memory)

## Mip-NeRF 360

The following benchmark tables give equal weight to the nine Mip-NeRF 360 scenes. On the RTX 4080, Quality+ averaged **28.225 dB across all nine** and **29.834 dB across the seven scenes used by gsplat and LichtFeld**, which exclude *Flowers* and *Treehill*. [Per-scene results](docs/NVIDIA_GeForce_RTX_4080_qualityplus.csv) - [gsplat benchmark](https://github.com/nerfstudio-project/gsplat/blob/main/docs/source/tests/eval.rst) - [LichtFeld benchmark](https://lichtfeld.io/bounty/bounty4/)

### RTX 4090

| Preset | Steps | Training loop | PSNR ↑ | SSIM ↑ | VGG LPIPS ↓ | Final splats | VRAM at loop end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ultrafast | 3,000 | 10.51 s | 27.13 dB | 0.7935 | 0.2564 | 1.43M | 5.29 GiB |
| Balanced (default) | 3,000 | 15.91 s | 27.40 dB | 0.8141 | 0.2228 | 2.07M | 2.81 GiB |
| **Quality** | 3,500 | 22.68 s | 27.90 dB | 0.8285 | 0.1996 | 2.10M | 4.81 GiB |
| **[Quality+](docs/NVIDIA_GeForce_RTX_4090_qualityplus.csv)** | [17,044 avg.](docs/assets/qualityplus-convergence-4090.png) | 122.66 s | 28.227 dB | 0.8317 | 0.1909 | 2.10M | 4.81 GiB |

Compared with the previous 3,000-step Quality preset on this 4090, the 3,500-step preset gained **0.11 dB** on average and improved PSNR on **all nine scenes**. Mean final splat count fell **31.6%**, from 3.07M to 2.10M. Mean loop time went from 23.24 s to 22.68 s. [Current 4090 CSV](docs/NVIDIA_GeForce_RTX_4090_presets_current.csv) - [Previous 4090 CSV](docs/NVIDIA_GeForce_RTX_4090_presets.csv)

Each row averages nine scenes equally, with one headless Vulkan run per scene at seed 42. Graphdeco scored 246 held-out views per preset at quarter resolution outdoors and half resolution indoors. Training-loop times exclude COLMAP reconstruction, loading, initialization, held-out evaluation and export. VRAM is process-local GPU memory sampled at loop end. [Reproduce the benchmark](docs/benchmark-rtx4090.md)

Ultrafast and Balanced keep their 3,000-step settings. Applying Quality’s 75% post-growth retention produced about 25% fewer final splats on Bicycle and Kitchen. SSIM and VGG LPIPS worsened in all four runs. [Pruning comparison](docs/benchmarks.md#pruning-in-ultrafast-and-balanced)

![RTX 4090 training-loop time, PSNR, SSIM and VGG LPIPS by scene for the three fixed-budget presets](assets/mipnerf360-rtx4090-presets.png)

### Radeon RX 7900 XT

| Preset | Steps | Training loop | PSNR ↑ | SSIM ↑ | VGG LPIPS ↓ | Final splats | VRAM at loop end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ultrafast | 3,000 | 16.44 s | 27.125 dB | 0.7936 | 0.2569 | 1.43M | 5.41 GiB |
| Balanced (default) | 3,000 | 27.02 s | 27.391 dB | 0.8143 | 0.2229 | 2.07M | 2.85 GiB |
| **Quality** | 3,500 | 39.47 s | 27.898 dB | 0.8286 | 0.1997 | 2.10M | 4.85 GiB |
| **Quality+** | 17,189 avg. | 202.04 s | 28.210 dB | 0.8316 | 0.1909 | 2.10M | 4.85 GiB |

Each row averages nine headless Vulkan runs at seed 42. Graphdeco scored all 246 held-out views per preset on the CPU. Training and held-out rendering recorded zero sort overflows. [AMD fixed-budget results](docs/AMD_Radeon_RX_7900_XT_presets.csv) - [AMD Quality+ results](docs/AMD_Radeon_RX_7900_XT_qualityplus.csv) - [Benchmark details and per-view differences](docs/benchmarks.md#radeon-rx-7900-xt)

Replaying the same Stump and Kitchen models on the RX 7900 XT and RTX 4080 gave **83.86 dB** and **82.53 dB** between their rendered images. Across 51 views, 712 of 219,272,010 RGB8 channel values differed by more than one level. [Cross-vendor rendering measurements](docs/benchmarks.md#cross-vendor-rendering-checks)

Independently trained models showed larger local differences. The median absolute gap against the RTX 4080 was **0.052 dB** across 984 matched camera/preset comparisons. One Room view at Quality+ was **4.26 dB lower** on AMD and showed visible haze. On a second AMD run with the same seed and step count, the haze cleared and the gap fell to **0.35 dB**. [Side-by-side Room image](docs/assets/rx7900xt-room-qualityplus-heldout.png) - [All per-view differences](docs/AMD_Radeon_RX_7900_XT_vs_RTX_4080_views.csv)

<details>
<summary>RTX 4080 results</summary>

| Preset | Steps | Training loop | PSNR ↑ | SSIM ↑ | VGG LPIPS ↓ | Final splats | VRAM at loop end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ultrafast | 3,000 | 17.62 s | 27.13 dB | 0.7936 | 0.2567 | 1.43M | 5.29 GiB |
| Balanced (default) | 3,000 | 25.97 s | 27.39 dB | 0.8143 | 0.2229 | 2.07M | 2.80 GiB |
| **Quality** | 3,500 | 32.44 s | 27.90 dB | 0.8286 | 0.1997 | 2.11M | 4.80 GiB |
| **Quality+** | 17,536 avg. | 216.40 s | 28.225 dB | 0.8316 | 0.1907 | 2.11M | 4.80 GiB |

Quality+ stopped between 8,652 and 21,996 steps. Compared with Quality, it gained 0.33 dB on average and improved VGG LPIPS on all nine scenes. Its loop time includes training-view convergence checks. [Quality+ per-scene results](docs/NVIDIA_GeForce_RTX_4080_qualityplus.csv) - [Convergence plot](assets/qualityplus-convergence-4080.png) - [Fixed-budget results](docs/NVIDIA_GeForce_RTX_4080_presets.csv)

![RTX 4080 training-loop time, PSNR, SSIM and VGG LPIPS by scene for the three fixed-budget presets](assets/mipnerf360-rtx4080-presets.png)

</details>


## Reconstructions

Ultrafast and Balanced ran for 3,000 steps and Quality for 3,500, all at seed 42. [All-view benchmark results](#mip-nerf-360)

<table>
  <thead>
    <tr>
      <th scope="col" width="25%">Reference photo</th>
      <th scope="col" width="25%">Ultrafast</th>
      <th scope="col" width="25%">Balanced</th>
      <th scope="col" width="25%">Quality</th>
    </tr>
  </thead>
  <tbody>
    <tr><th scope="rowgroup" colspan="4" align="left">Kitchen - DSCF0912.JPG - Quality 34.99 dB</th></tr>
    <tr>
      <td><a href="docs/assets/reconstructions/kitchen-reference.webp"><img src="docs/assets/reconstructions/kitchen-reference.webp" width="216" alt="Kitchen reference photograph and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/kitchen-ultrafast.webp"><img src="docs/assets/reconstructions/kitchen-ultrafast.webp" width="216" alt="Kitchen Ultrafast render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/kitchen-balanced.webp"><img src="docs/assets/reconstructions/kitchen-balanced.webp" width="216" alt="Kitchen Balanced render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/kitchen-quality.webp"><img src="docs/assets/reconstructions/kitchen-quality.webp" width="216" alt="Kitchen Quality render and detail crop"></a></td>
    </tr>
  </tbody>
  <tbody>
    <tr><th scope="rowgroup" colspan="4" align="left">Bicycle - _DSC8824.JPG - Quality 29.74 dB</th></tr>
    <tr>
      <td><a href="docs/assets/reconstructions/bicycle-reference.webp"><img src="docs/assets/reconstructions/bicycle-reference.webp" width="216" alt="Bicycle reference photograph and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/bicycle-ultrafast.webp"><img src="docs/assets/reconstructions/bicycle-ultrafast.webp" width="216" alt="Bicycle Ultrafast render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/bicycle-balanced.webp"><img src="docs/assets/reconstructions/bicycle-balanced.webp" width="216" alt="Bicycle Balanced render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/bicycle-quality.webp"><img src="docs/assets/reconstructions/bicycle-quality.webp" width="216" alt="Bicycle Quality render and detail crop"></a></td>
    </tr>
  </tbody>
  <tbody>
    <tr><th scope="rowgroup" colspan="4" align="left">Stump - _DSC9277.JPG - Quality 30.65 dB</th></tr>
    <tr>
      <td><a href="docs/assets/reconstructions/stump-reference.webp"><img src="docs/assets/reconstructions/stump-reference.webp" width="216" alt="Stump reference photograph and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/stump-ultrafast.webp"><img src="docs/assets/reconstructions/stump-ultrafast.webp" width="216" alt="Stump Ultrafast render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/stump-balanced.webp"><img src="docs/assets/reconstructions/stump-balanced.webp" width="216" alt="Stump Balanced render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/stump-quality.webp"><img src="docs/assets/reconstructions/stump-quality.webp" width="216" alt="Stump Quality render and detail crop"></a></td>
    </tr>
  </tbody>
  <tbody>
    <tr><th scope="rowgroup" colspan="4" align="left">Room - DSCF4763.JPG - Quality 36.30 dB</th></tr>
    <tr>
      <td><a href="docs/assets/reconstructions/room-reference.webp"><img src="docs/assets/reconstructions/room-reference.webp" width="216" alt="Room reference photograph and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/room-ultrafast.webp"><img src="docs/assets/reconstructions/room-ultrafast.webp" width="216" alt="Room Ultrafast render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/room-balanced.webp"><img src="docs/assets/reconstructions/room-balanced.webp" width="216" alt="Room Balanced render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/room-quality.webp"><img src="docs/assets/reconstructions/room-quality.webp" width="216" alt="Room Quality render and detail crop"></a></td>
    </tr>
  </tbody>
  <tbody>
    <tr><th scope="rowgroup" colspan="4" align="left">Bonsai - DSCF5725.JPG - Quality 35.45 dB</th></tr>
    <tr>
      <td><a href="docs/assets/reconstructions/bonsai-reference.webp"><img src="docs/assets/reconstructions/bonsai-reference.webp" width="216" alt="Bonsai reference photograph and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/bonsai-ultrafast.webp"><img src="docs/assets/reconstructions/bonsai-ultrafast.webp" width="216" alt="Bonsai Ultrafast render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/bonsai-balanced.webp"><img src="docs/assets/reconstructions/bonsai-balanced.webp" width="216" alt="Bonsai Balanced render and detail crop"></a></td>
      <td><a href="docs/assets/reconstructions/bonsai-quality.webp"><img src="docs/assets/reconstructions/bonsai-quality.webp" width="216" alt="Bonsai Quality render and detail crop"></a></td>
    </tr>
  </tbody>
</table>

Scenes and reference photography from Barron et al., CVPR 2022. [Mip-NeRF 360 dataset](https://jonbarron.info/mipnerf360/)

## Datasets

The download helpers link to three datasets that can be obtained separately by users - [Download instructions](docs/usage.md#datasets)

| Dataset | Project / attribution | Included scene selection |
| --- | --- | --- |
| Mip-NeRF 360 | [Barron et al., CVPR 2022](https://jonbarron.info/mipnerf360/) | bicycle, bonsai, counter, garden, kitchen, room, stump (plus optional flowers and treehill) |
| Tanks & Temples | [Knapitsch et al., ACM TOG 2017](https://www.tanksandtemples.org/) | train, truck |
| Deep Blending | [Hedman et al., ACM TOG 2018](https://repo-sam.inria.fr/fungraph/deep-blending/) | drjohnson, playroom |

## License

This project is provided under the BSD 3-Clause License, see [LICENSE](LICENSE) for details. See [NOTICE](NOTICE.md) for licensing details on other software and data.

## Contributing

Before you can contribute, EA must have a Contributor License Agreement (CLA) on file that has been signed by each contributor. You can sign [here](https://electronicarts.na1.echosign.com/public/esignWidget?wid=CBFCIBAA3AAABLblqZhByHRvZqmltGtliuExmuV-WNzlaJGPhbSRg2ufuPsM3P0QmILZjLpkGslg24-UJtek*).

## How to Cite

Scolari, S. (2026). *PERF-GS*. Electronic Arts. <https://github.com/electronicarts/perf-gs>

```bibtex
@software{scolari2026perfgs,
  author    = {Scolari, Stefano},
  title     = {{PERF-GS}},
  year      = {2026},
  publisher = {Electronic Arts},
  url       = {https://github.com/electronicarts/perf-gs}
}
```

## SEED

<p align="center"><a href="https://seed.ea.com"><img src="assets/SEED.jpg" width="150px"></a><br>
<b>Search for Extraordinary Experiences Division (SEED) - Electronic Arts <br> http://seed.ea.com</b><br>
We are a cross-disciplinary team within EA Worldwide Studios.<br>
Our mission is to explore, build and help define the future of interactive entertainment.<br>
PERF-GS was created by <a href="https://stefanoscolapasta.github.io/nozbufferallowed/about.html">Stefano Scolari</a>.</p>
