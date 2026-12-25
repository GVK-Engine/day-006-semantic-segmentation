# Semantic Segmentation as a ROS2 Node

**Vamshikrishna Gadde | MS Robotics and Autonomous Systems, ASU, Dec 2026**

---

## The Problem

The earlier projects put boxes around objects. Boxes work for cars and people. But you cannot put a box around road. You cannot box sky or driveable space. Those are not objects. They are the scene itself.

Semantic segmentation labels every single pixel with a class. 465,750 labels from one image. The planning module finally sees the full picture.

```
Raw camera image  →  DeepLabV3 on RTX 4050  →  Per-pixel labels  →  ROS2 topic
```

---

## Results: Germany Road Segmentation

![Segmentation Frame 0001](segmentation_frame0001.png)

![Segmentation Frame 0005](segmentation_frame0005.png)

![Segmentation Frame 0010](segmentation_frame0010.png)

---

## Benchmark: RTX 4050 GPU

![Segmentation Benchmark](segmentation_benchmark.png)

![Evaluation Chart](evaluation_chart.png)

```
GPU:                  NVIDIA RTX 4050 Laptop, 6GB VRAM
CUDA:                 13.0, PyTorch 2.6.0+cu124
Avg FPS (stable):     52.6 FPS
Max FPS:              79.6 FPS
Avg latency:          17ms per frame
Frames processed:     20 real KITTI frames
ROS2 messages:        60 total (3 topics x 20 frames)
```

FPS vs resolution:

| Resolution | FPS | Latency |
|------------|-----|---------|
| 310x93 | 104.3 | 9.6ms |
| 621x187 | 95.7 | 10.4ms |
| 931x281 | 74.2 | 13.5ms |
| **1242x375** | **44.6** | **22.4ms** |
| 1552x468 | 30.1 | 33.2ms |

Every resolution exceeds the 30 FPS real-time threshold.

---

## Class Detection on Real KITTI Data

| Class | Detection Rate | Avg Coverage |
|-------|---------------|-------------|
| car | 9/9 frames, 100% | 2.7% |
| train/tram | 8/9 frames, 89% | 0.1% |
| person | 3/9 frames, 33% | 0.1% |
| background | 9/9 frames, 100% | 96.5% |

The tram running alongside the German road is correctly classified as train. Background (96.5%) includes road surface, sky, and buildings since COCO does not separate these. A Cityscapes fine-tuned model would label each separately with the same architecture.

---

## Architecture

```
INPUT (1242 x 375 x 3)
    |
    v
MobileNetV3 Encoder
    Multi-scale feature extraction
    Shrinks to 78 x 24 dense feature map
    |
    v
Atrous (Dilated) Convolutions
    Larger receptive field with no resolution loss
    Pixel surrounded by road pixels = road
    |
    v
DeepLabV3 Decoder
    Upsample back to 1242 x 375
    Combine multi-scale features
    |
    v
OUTPUT (1242 x 375 x 21)
    21 class scores per pixel
    argmax → class label → color

Parameters:   11,029,328
Pretrained:   COCO (330k images, 80 classes)
Training:     none required, weights loaded directly
```

---

## ROS2 Node Architecture

```
Camera Node
    publishes /camera/image_raw
        |
        v
segmentation_node
    DeepLabV3 on GPU, 52.6 FPS, 17ms latency
        |
        v
    /segmentation/mask      colorized RGB mask
    /segmentation/labels    per-pixel class IDs (uint8)
    /segmentation/stats     JSON: fps, latency, classes
        |
        v
Navigation Node
```

Any ROS2 robot drops this node in and immediately has real-time segmentation. Running a model standalone is a tutorial. Running it as a subscriber-publisher node that integrates into a robot stack is production engineering.

---

## Three Findings

**GPU warmup is real and must be accounted for.** Frame 1 runs at 4.5 FPS (220ms). Frame 2 onwards runs at 33-79 FPS. The first inference triggers CUDA JIT kernel compilation. Production systems always run a warmup pass on startup. I measured and reported it explicitly rather than hiding it.

**FPS scales predictably with resolution.** Halving resolution (1242 to 621) gives roughly 2x FPS despite 4x fewer pixels. GPU operations have fixed overhead per call regardless of image size. For a system running 8 cameras simultaneously, resolution selection directly determines whether the full stack meets its latency budget.

**Atrous convolutions give context-awareness without extra parameters.** Standard convolutions have a fixed receptive field. Dilated convolutions look at a wider area without adding parameters. A pixel surrounded by road pixels gets labeled road. That spatial reasoning is the foundation of scene understanding.

---

## Connection to the Series

Depth completion adds LiDAR depth to this segmentation pipeline. Every pixel then has a class (what is it?) and a distance (how far?). That combination is what a complete AV perception stack requires.

---

## Run It

```bash
git clone https://github.com/GVK-Engine/day-006-semantic-segmentation
cd day-006-semantic-segmentation
pip install -r requirements.txt

py -3.11 segmentation.py    # full pipeline on KITTI
py -3.11 ros2_node.py       # ROS2 node simulation
py -3.11 evaluate.py        # FPS vs resolution benchmark
```

KITTI download (free): https://www.cvlibs.net/datasets/kitti/raw_data.php

---

## Stack

`Python 3.11` `PyTorch 2.6+CUDA12.4` `torchvision` `OpenCV` `NumPy` `Matplotlib` `KITTI`
