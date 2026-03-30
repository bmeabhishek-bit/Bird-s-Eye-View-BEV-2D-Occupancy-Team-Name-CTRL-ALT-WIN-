# Temporal BEV Occupancy Network

A high-performance system for multi-camera 3D environment perception, generating real-time Birds-Eye-View (BEV) occupancy maps with temporal persistence.

## 🚀 Key Features

- **Multi-Camera Integration**: Synchronized processing of 6 camera streams (Front, Front-Left, Front-Right, Back, Back-Left, Back-Right) for 360-degree coverage.
- **Temporal Self-Attention (TSA)**: Advanced attention mechanism that correlates current frames with historical features to eliminate object flickering and ensure stable occupancy detection.
- **"No-Stretch" View Transformation**: Implements a physics-based projection system (Lift-Splat-Shoot style) that maintains correct object geometry in the BEV plane, avoiding the distortions typical of simple homography.
- **Real-Time Efficiency**: Optimized architecture designed to meet a <50ms inference constraint per frame across all 6 high-resolution camera inputs.
- **Occupancy Mapping**: Generation of 200x200 metric occupancy heatmaps with weighted error penalties (3x higher penalty for Near-Field false negatives 0-15m).

## 🛠️ Implementation Details

### Core Infrastructure
- **Backbone**: Lightweight shared convolutional encoder with aggressive downsampling to prevent memory overflows during high-dimensional attention tasks.
- **Occupancy Head**: Purpose-built decoder for binary grid prediction and continuous probability heatmap generation.
- **Coordinate System**: Ego-Vehicle Centric (EVC) center-point alignment for seamless integration with downstream path planners.

### Tools & Scripts
- `tools/model.py`: Core architecture with Temporal Self-Attention and BEV projection layers.
- `tools/data_loader.py`: Handles complex multi-sensor tensor ingestion and calibration extrinsics.
- `tools/metrics.py`: Industrial-grade evaluation script featuring mIoU and Distance-Weighted Error metrics.
- `tools/visualize.py`: Utilities for generating deterministic BEV heatmaps and `FINAL_OUTPUT.gif` previews.

## 📊 Outputs & UI
The system includes a dedicated dashboard (inside `ui/`) to visualize:
1. **Raw Multi-Camera Feeds**: The 6 input perspective views.
2. **BEV Occupancy Heatmap**: Real-time top-down view of surrounding obstacles.
3. **Binary Probability Grid**: Cleaned-up 0/1 occupancy mask for rapid collisions checks.

---
*Developed for high-fidelity microscopic resolution analysis and autonomous navigation.*
