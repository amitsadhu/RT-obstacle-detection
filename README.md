# Real-Time Redundant Obstacle Detection in E-V Systems

**Optimizing Multi-Model Ensembles on Edge Hardware (Raspberry Pi 5)**

> Status Report: Benchmarking & Optimization

## Authors

| Name | ID |
|------|-----|
| Hassan Rauf | 1542011 |
| Mohd Tariq Khan | 1581681 |
| Amit Ephraim Sadhu | 1582448 |

## Problem Statement

Single-point optical failure is a safety-critical risk in autonomous systems. A single detection model that fails to identify an obstacle leads to critical failure. A redundant ensemble provides a real-time "second opinion" by running two independent models through a fusion layer — if one model misses a detection, the other can still confirm it, engaging safety systems.

However, running dual models on embedded CPUs creates a latency bottleneck. Two unoptimized models running sequentially at ~200ms each result in ~400ms total latency — at 60 mph, the vehicle travels ~11 meters in that window, well beyond safe braking distance. The target is to bring combined ensemble latency below 300ms through quantization.

## Methodology

### Model Selection

Two lightweight "nano" YOLO architectures were selected for parameter efficiency on edge hardware:

| | Baseline Model A | Baseline Model B |
|---|---|---|
| **Architecture** | YOLOv11n (Ultralytics) | YOLOv8n (Ultralytics) |
| **Parameters** | 2.6 Million | 3.2 Million |
| **Focus** | Speed / Efficiency | Robustness |
| **Role** | Primary Detection | Redundant Validator |

**Combined footprint: ~5.8M parameters** (target for quantization)

### Post-Training Quantization (PTQ)

Model weights are compressed from FP32 (32-bit floating point) to INT8 (8-bit integer) using OpenVINO NNCF calibration with a COCO dataset subset of 128 images:

- **FP32**: ~12MB per model (high precision, heavy compute)
- **INT8**: ~3MB per model (4x reduction, NEON accelerated, low latency)

Quantization allows the ARM CPU to process two inference streams simultaneously by simplifying the arithmetic precision.

### Ensemble Fusion Strategy — Weighted Box Fusion (WBF)

Both quantized models run inference on each input frame. Their predictions are fused using **Weighted Box Fusion (WBF)** with an IoU threshold of **0.45**.

**Voting Logic:**
1. Overlapping boxes (IoU > 0.45) are treated as one object
2. Highest confidence score wins
3. Disjoint boxes must pass strict confidence thresholds

WBF averages confidence scores rather than discarding disagreement (as strict NMS does), recovering valid detections that would otherwise be lost. In testing, WBF recovered 96 detections that strict NMS had filtered out (113 vs 17 confirmed detections).

## Hardware & Software Stack

| Component | Specification |
|---|---|
| **SoC** | Broadcom BCM2712 (Quad-core ARM Cortex-A76 @ 2.4GHz) |
| **RAM** | 8GB LPDDR4X |
| **Camera** | Pi Camera V3 (Wide) — 640x480 YUV420 |
| **Cooling** | Active Cooler (Fan + Heatsink) — 27W PSU |
| **OS** | Debian 12 (Bookworm/Trixie) |
| **Runtime** | Python 3.11, OpenVINO 2024 |
| **Connectivity** | PCIe 2.0, Dual 4K HDMI, USB 3.0 |

Thermal management with active cooling (27W PSU) is mandatory to prevent thermal throttling during dual-model inference.

## Results

### Benchmarking FPS and Latency (Raspberry Pi 5)

| Mode | FPS | Latency |
|---|---|---|
| Baseline 1 (FP32) | 4.67 | 204ms |
| Baseline 2 (FP32) | 5.09 | 187ms |
| **Ensemble (INT8)** | **3.37** | **284ms** |

The INT8 ensemble runs two models at ~3.4 FPS. While slower than a single FP32 model, it successfully doubles the intelligence per millisecond without crashing the hardware — and meets the <300ms target latency.

### Hardware Stability

- **Memory**: No swap — 8GB RAM sufficient for dual models
- **Thermal**: Stable — active cooling managed 27W load
- **Pipeline**: Nominal — OpenVINO efficient memory management

### Precision Over Recall

The ensemble acts as a safety filter against hallucinations. In safety-critical EV systems, a false positive (phantom braking) is dangerous. The system creates a conservative, trustworthy detection stream — the ensemble refuses to guess.

## Hypothesis Validation

> *Model compression achieves 3-4x speedup with <3% accuracy loss, making redundant execution feasible.*

- **Feasibility Confirmed** — Achieved ~3.4 FPS on edge hardware using INT8 quantization
- **Robustness Verified** — Ensemble successfully filtered high-variance noise (hallucinations) from single-model baselines
- **Acceptable Trade-off** — The 30% reduction in throughput (4.9 FPS to 3.4 FPS) is a viable cost for the gain in validation reliability

## Usage

### Installation

```bash
pip install -r requirements.txt
```

### Configuration

Update the model paths at the top of `wbf_ensemble_benchmark.py` to point to your INT8 OpenVINO IR models:

```python
MODEL_A_XML = "~/ensemble/models/yolov11n_int8/yolov11n_int8.xml"
MODEL_B_XML = "~/ensemble/models/yolov8n_int8/yolov8n_int8.xml"
```

### Run

```bash
python3 wbf_ensemble_benchmark.py
```

### Sample Output

```
====================================================
     YOLO WBF ENSEMBLE EXPERIMENT REPORT
====================================================

Hardware: Raspberry Pi 5
Models: Baseline 1 (v11n), Baseline 2 (v8n), Ensemble (WBF Fusion)

MODE                  | FPS         | AVG CONFIDENCE   | TOTAL DETECTIONS
----------------------------------------------------------------------

BASELINE1             | 4.35       | 0.55             | 292
BASELINE2             | 5.04       | 0.56             | 453
ENSEMBLE_OPTIMIZED    | 3.16       | 0.53             | 153
```

Results are saved to a timestamped directory: `~/ensemble/experiment_results_WBF_<timestamp>/`

## Future Roadmap

1. **Proof of Concept** (Current) — Static benchmarking, Pi 5 implementation, INT8 quantization
2. **Fusion Tuning** (Next) — Refining WBF parameters to optimize confidence penalty logic
3. **Dynamic Testing** (Future) — Real-road video datasets, high-speed scenario validation
4. **Architectural Expansion** (Horizon) — Testing heterogeneous ensembles (YOLO + MobileNet)

## References

1. **NVIDIA: Small Language Models (2025)** — Small models are "sufficiently powerful, inherently more suitable, and necessarily more economical" for narrow tasks
2. **Quantizing YOLOv7 (2024)** — INT8 quantization: <1% accuracy loss, 4-bit: 3.92x memory saving, 3-4x inference speedup on embedded platforms
3. **QARGS-YOLO for Autonomous Driving** — FP16: ~0.1% accuracy loss, INT8: minimal degradation in autonomous driving scenarios
