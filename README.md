<a name="top"></a>
<h1 align="center">
  <picture>
    <source media="(max-width: 620px)" srcset="assets/teaser-mobile.webp">
    <img src="assets/teaser.webp" width="100%" alt="Humaniom-Motion · Logos Intelligence Lab">
  </picture>
</h1>

<p align="center">
  <a href="#quick-start"><img src="assets/play.svg" alt="" width="19"><strong>Start</strong></a>&nbsp;
  <a href="https://huggingface.co/DS-Zeng/Humaniom-motion"><img src="assets/cube.svg" alt="" width="19">Model</a>&nbsp;
  <a href="https://huggingface.co/DS-Zeng/Humaniom-motion/tree/main"><img src="assets/code.svg" alt="" width="19">Code</a>&nbsp;
  <a href="https://logosintelligence.ai/research/openhumaniom/?lang=en#data-pipeline-1">Blog</a>&nbsp;
  <a href="#bibtex">Cite</a>
</p>

**Humaniom-Motion** estimates the camera wearer's **3D body and hand motion** from a single first-person RGB video. It predicts the positions of 22 body joints and 21 joints per hand in meters, along with the camera trajectory and intrinsics. Inspect the motion in a browser or export it for robot learning.

## <img src="assets/pipeline.svg" alt="" width="30">Model Pipeline

The motion expert estimates body, hand and camera poses. The wrist expert uses 2D joint estimates to refine each wrist’s 3D position while keeping hand orientation and finger poses fixed.

<p align="center">
  <picture>
    <source media="(max-width: 620px)" srcset="assets/pipeline-mobile.webp">
    <img src="assets/pipeline.webp" width="100%" alt="A video encoder and an RGB detail encoder process the same first-person clip. The motion expert predicts poses and camera parameters. The wrist expert combines heatmaps and amodal joint estimates to refine wrist positions.">
  </picture>
</p>

[Interactive pipeline](https://logosintelligence.ai/research/openhumaniom/?lang=en#motion-architecture) · [Motion tracks](#motion-tracks) · [Performance](#performance) · [Limitations](#limitations)

## <img src="assets/terminal.svg" alt="" width="30">Quick Start

[Download](#1-download-the-model) · [Install](#2-install-dependencies) · [Run inference](#3-run-inference) · [Configuration](#configuration)

### 1. Download the Model

Download the complete [DS-Zeng/Humaniom-motion](https://huggingface.co/DS-Zeng/Humaniom-motion) package (about 11.1 GB) into `./weights/`. Keep both Safetensors files, the index, the configuration, and the Python modules together. The model loader checks the size and SHA-256 digest of each weight file.

```bash
python -m pip install huggingface_hub  # Skip if hf is already installed
hf download DS-Zeng/Humaniom-motion --local-dir weights
```

### 2. Install Dependencies

**PyTorch.** Use Python 3.10+ and a PyTorch build that matches your hardware. We tested the following build on Linux with an NVIDIA GPU and CUDA 12.8. Skip this command if you already have a compatible build (`torch>=2.6,<3`).

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

For a different CUDA version or CPU-only inference, choose the matching build from the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

**Remaining dependencies.** Run the following command from the directory containing `weights/`. It installs Transformers for model loading, Diffusers for the video backbone, and the libraries for video decoding and motion processing.

```bash
python -m pip install -r weights/requirements.txt
```

We verified inference with Diffusers 0.35.2 and both Transformers 4.57.1 and 5.14.1.

### 3. Run Inference

Run Python from the directory containing `weights/` and `video.mp4`. The example imports the [inference entry point](https://huggingface.co/DS-Zeng/Humaniom-motion/blob/main/modeling_humaniom.py) from the downloaded package and runs offline. Review the Python files before running them. Walking and running clips can produce a body track even when both hands are out of view.

```python
from weights.modeling_humaniom import HumaniomMotionModel

model = HumaniomMotionModel.from_pretrained("./weights", local_files_only=True)
result = model.infer("video.mp4")
print(result)

if result:
    result.visualize("motion.html")
    result.save("motion.npz")
else:
    print(result.info["rejected"])
```

Open **`motion.html`** in a browser. Drag to rotate, scroll to zoom, press **Space** to play or pause, and use **← / →** to step through retained frames.

![Offline viewer showing a 3D body, two wrist-relative hand poses, and three timelines with gaps in the right-hand track.](assets/viewer.png)

*Example from a 158-frame EgoDex clip. The body and left hand pass the checks in all 158 frames. The right hand passes in 129. Gaps in the orange timeline mark the 29 frames with weak visual evidence.*

<details>
<summary><strong>Export video overlays or read the saved arrays</strong></summary>

The default HTML and NPZ contain no source images. Pass the original video to embed a synchronized overlay in HTML or render a silent MP4. Both options require an H.264 encoder available to PyAV.

```python
if result:
    result.visualize("review.html", video="video.mp4")
    result.visualize("overlay.mp4", video="video.mp4")
```

The viewer displays each hand relative to its wrist. **Score** measures image evidence. The pixel value is the mean reprojection error over supported joints. Review the embedded footage before sharing the paired HTML.

The compressed NPZ uses `body_`, `left_`, and `right_` prefixes. You can read it with NumPy in a separate process without loading the model.

```python
import json
import numpy as np

with np.load("motion.npz", allow_pickle=False) as data:
    info = json.loads(data["metadata"].item())
    print(info["source_frames"], data["body_joints"].shape)
    print(data["right_frame_index"])
```

Existing files are protected. Pass `overwrite=True` to `save` or `visualize` to replace an output. If every track is empty, both methods return `None` without writing a file.

</details>

## <img src="assets/tune.svg" alt="" width="30">Configuration

### Model Loading

Pass these options to `HumaniomMotionModel.from_pretrained(...)` in the [quick start](#quick-start). The [Transformers AutoModel example](https://huggingface.co/DS-Zeng/Humaniom-motion) uses the same loader. Choose the device and precision when loading. The pipeline allocates device-specific buffers, so avoid moving or casting it afterward with `.to()` or `.half()`. Reuse one loaded model for multiple clips.

| Option | Default | When to change it |
| --- | --- | --- |
| `device` | `"auto"` | Uses CUDA when available, otherwise CPU. Select `"cuda:0"`, `"cpu"`, or a list of local GPU indices such as `[0, 1]`. |
| `dtype` | Automatic | Uses native BF16 on supported CUDA devices, FP16 on other CUDA devices, and FP32 on CPU. To override, pass a supported PyTorch dtype such as `torch.float32`. |
| `batch_size` | `1` | Number of video windows per device. Larger batches use more GPU memory. Start with one on an RTX 4090. |
| `stride` | `52` | Step between 61-frame windows, from 1 to 60. Smaller steps increase overlap and computation. |
| `offload` | `None` | Automatically streams blocks if memory is tight. Use `True` to stream from host RAM, `"pinned"` to prefetch, or `False` to keep blocks on the GPU. |
| `fused` | `None` | Enables Triton kernels on supported NVIDIA BF16 setups. Set `False` to use standard PyTorch operations. |
| `compile` | `False` | Set `True` on CUDA for repeated or long runs. The first call and new input shapes can incur compilation time. |

<details>
<summary><strong>Choose a configuration for your hardware</strong></summary>

| Workload | Additional arguments | Trade-off |
| --- | --- | --- |
| One short clip | Use the defaults | Avoids compilation overhead. |
| Long recordings on H100 | `batch_size=4, compile=True` | Higher measured throughput after warm-up. |
| Limited GPU memory | `offload=True` | Lower GPU memory use at the cost of host transfers. |
| Limited GPU memory with ample host RAM | `offload="pinned"` | Overlaps transfers with computation. Reserves about 7 GiB of locked host RAM per BF16 replica. |
| Two local GPUs | `device=[0, 1]` | Each GPU holds a complete replica. The scheduler restores window order before alignment. |
| CPU diagnostics | `device="cpu"` | Uses FP32. Leave CUDA offload and compilation disabled. |

If a batch exceeds GPU memory, the scheduler retries with smaller batches. With `offload=None` it can also switch to streaming after a single-window allocation fails. With `offload=False` that failure raises an error.

</details>

### Video and Camera Inputs

| Input | Call | Requirements |
| --- | --- | --- |
| Video file | `model.infer("video.mp4")` | Uses the video's presentation timestamps. Omit `fps`. |
| Decoded frames | `model.infer(rgb, fps=30)` | NumPy `uint8` array shaped `[T, H, W, 3]` in RGB order. Supply the actual frame rate. |
| Pinhole camera | `model.infer("video.mp4", calibration=K)` | A 3 × 3 intrinsic matrix in decoded image pixels. |
| Calibrated camera | `model.infer("video.mp4", calibration="camera.json")` | A pinhole or fisheye calibration file. A dictionary also works. |

Use one camera and a fixed resolution per clip. Both dimensions must be at least 32 pixels, with an aspect ratio between 1:3 and 3:1. The model estimates intrinsics when you omit `calibration`.

<details>
<summary><strong>Camera calibration example</strong></summary>

Replace the example values with measurements for your lens. Width, height, and intrinsics must match the decoded frames after display rotation.

```json
{
  "model": "fisheye",
  "image_width": 1280,
  "image_height": 720,
  "fx": 500.0,
  "fy": 500.0,
  "cx": 639.5,
  "cy": 359.5,
  "k1": 0.01,
  "k2": -0.002,
  "k3": 0.0,
  "k4": 0.0
}
```

For rectified footage, set `"model"` to `"pinhole"` and omit `k1` through `k4`. Fisheye inputs use OpenCV's four-coefficient model. The pipeline rectifies the frames, uses the supplied intrinsics for wrist fitting, and maps overlays back to the original image. Reported intrinsics use rectified pixel coordinates.

</details>

## <img src="assets/book.svg" alt="" width="30">Motion Tracks

`result.body`, `result.left`, and `result.right` each have their own length `N`. The body has `J = 22` joints. Each hand has `J = 21`.

**Match tracks by source frame index.** If the right hand disappears for a few frames, its next row can correspond to a later frame than the same row in the body track. This example extracts the body and right wrist at shared frames.

```python
import numpy as np

frames, body_rows, hand_rows = np.intersect1d(
    result.body.frame_index,
    result.right.frame_index,
    return_indices=True,
)
body = result.body.joints[body_rows]              # [N_shared, 22, 3]
right_wrist = result.right.joints[hand_rows, 0]   # [N_shared, 3]
```

| Field | Shape | Meaning |
| --- | --- | --- |
| `frame_index`, `time_s`, `shot` | `[N]` each | Zero-based decoded frame index, seconds from the first frame, and zero-based shot ID. |
| `joints` | `[N, J, 3]` | Camera-space positions in meters. X points right, Y down, Z forward. |
| `world` | `[N, J, 3]` | Positions in meters relative to the shot. Each cut resets the reference frame. |
| `rotations` | `[N, J, 3, 3]` | Root rotation in camera space and local rotations for the other joints. |
| `offsets` | `[N, J-1, 3]` | Bone offsets in meters. |
| `camera_to_world` | `[N, 4, 4]` | Estimated transform from the camera to the shot reference frame. |
| `intrinsics` | `[N, 3, 3]` | Camera matrix in rectified pixels at the decoded resolution. |
| `confidence`, `residual_px` | `[N]` each | Hands only. Mean image evidence and reprojection error in pixels. |

<details>
<summary><strong>Joint order and coordinate conventions</strong></summary>

- **Body** follows SMPL22 order. Joint 0 is the pelvis. Paired entries run left then right. The sequence is hips, spine 1, knees, spine 2, ankles, spine 3, feet, neck, collars, head, shoulders, elbows, and wrists.
- **Hands** start at the wrist, followed by four joints per finger from base to tip, ordered little, ring, middle, index, thumb. The hand track's wrist can differ slightly from the wrist in the body track.
- **World coordinates** are computed from `joints` and `camera_to_world`. They are local to each shot and have no external gravity or geographic reference. The viewer's level view is a display adjustment.

</details>

<details>
<summary><strong>Why are some frames missing?</strong></summary>

The model samples at 30 Hz. The default stride gives nine frames of overlap between full windows. The final window can shift to cover the end of a shot. Hard cuts, missing frames, and gaps longer than 140 ms start a new shot.

Body checks use image quality, camera motion, wearer geometry, and pose continuity. They allow fast, consistent travel without requiring visible hands. If a wrist correction would make the arm motion implausible, the body can retain its original arm pose. A valid hand needs evidence for at least six joints across at least three fingers. Runs shorter than five hand samples or eight body samples are removed on the model clock. Rejected poses have no coordinate row.

A body-only result is valid. If all three tracks are empty, no files are written.

- `result.info["rejected"]` counts the first rejection reason for each track at 30 Hz.
- `blank_frames` and `frozen_frames` count discarded input frames. `unsampled` lists source frames skipped by temporal sampling.
- Use `len(result.left)`, `len(result.right)`, and `len(result.body)` to measure retained coverage. Treat hand confidence as an image evidence score.

</details>

## <img src="assets/chart.svg" alt="" width="30">Performance

The following reference measurements predate the current image preprocessing and body checks. They cover **48,575 input frames** from nine Egocentric-100K factory recordings at 456 × 256. Both runs used BF16, fisheye calibration, 61-frame windows, and stride 52.

| GPU | Batch | Compiled | Input frames/s | Peak GPU allocation |
| --- | ---: | :---: | ---: | ---: |
| RTX 4090 (48 GB) | 1 | No | 147.9 | 10.27 GiB |
| H100 HBM3 (80 GB) | 4 | Yes | 373.5 | 14.53 GiB |

Timing covers `model.infer` after warm-up, including decoding, rectification, both networks, alignment, and filtering. It counts all input frames, including rejected ones. It excludes loading, compilation, saving, and rendering. Peak allocation is measured by PyTorch. Allow extra space for the driver and reserved memory.

<details>
<summary><strong>Memory and speed with CPU offloading</strong></summary>

A separate 270-frame RGB test used five windows, batch size one, BF16, and no compilation. The three modes produced identical track arrays on each device.

| Mode | RTX 4090 FPS | RTX 4090 peak | H100 FPS | H100 peak |
| --- | ---: | ---: | ---: | ---: |
| Resident | 155.3 | 10.27 GiB | 311.0 | 10.32 GiB |
| `offload=True` | 37.4 | 3.47 GiB | 50.8 | 3.52 GiB |
| `offload="pinned"` | 97.0 | 3.71 GiB | 198.7 | 3.75 GiB |

The offload tests limited the PyTorch allocator to 5 GiB on the GPUs above. Physical 5 GiB cards were not tested. Host memory and transfer bandwidth affect speed.

</details>

## <img src="assets/limits.svg" alt="" width="30">Limitations

The model estimates the motion of the person wearing the camera. Occlusion, blur, other people's hands, and unusual lenses can affect even retained poses. Check out-of-view joints, absolute depth, and long camera trajectories before relying on them. Filtering uses future frames, so this pipeline is intended for offline use.

## <img src="assets/quote.svg" alt="" width="30">BibTeX

If you find Humaniom-Motion useful in your research, please cite the technical blog or the relevant papers.

```bibtex
@misc{zeng_humaniom_motion,
  title  = {Uncovering Human Motion from Egocentric Video for Robot Learning},
  author = {Zixuan Zeng and Jiahui Zhang and Ze Huang and Bozhou Zhang and
            Chun Gu and Hongyang Li and Li Zhang}
}
```

[↑ Back to top](#top)
