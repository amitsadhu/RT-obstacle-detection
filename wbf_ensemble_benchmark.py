#!/usr/bin/env python3
"""
YOLO WBF Ensemble Experiment - Benchmark Script
Real-Time Redundant Obstacle Detection in E-V Systems
Hardware: Raspberry Pi 5 (8GB) | OpenVINO 2024 | Pi Camera V3

Runs YOLOv11n and YOLOv8n (INT8 OpenVINO) individually and as a
WBF-fused ensemble, measuring FPS, average confidence, and total detections
over a fixed number of live camera frames.
"""

import os
import sys
import time
import datetime
import numpy as np
from pathlib import Path

import openvino as ov
from picamera2 import Picamera2
from ensemble_boxes import weighted_boxes_fusion

# ── Configuration ────────────────────────────────────────────────────────────
NUM_FRAMES = 128
INPUT_WIDTH = 640
INPUT_HEIGHT = 480
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
WBF_IOU_THRESHOLD = 0.45

# Model paths (INT8 OpenVINO IR) — update these to match your file locations
MODEL_A_XML = os.path.expanduser("~/ensemble/models/yolov11n_int8/yolov11n_int8.xml")
MODEL_B_XML = os.path.expanduser("~/ensemble/models/yolov8n_int8/yolov8n_int8.xml")


# ── Model Loading ────────────────────────────────────────────────────────────
def load_model(xml_path):
    """Load an OpenVINO IR model and compile for CPU."""
    core = ov.Core()
    model = core.read_model(xml_path)
    compiled = core.compile_model(model, "CPU")
    return compiled


# ── Preprocessing ────────────────────────────────────────────────────────────
def preprocess_frame(frame, input_shape):
    """Resize, normalize, and transpose a camera frame for YOLO input."""
    import cv2
    h, w = input_shape
    img = frame[:, :, :3]  # ensure 3-channel
    resized = cv2.resize(img, (w, h))
    blob = resized.astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)  # HWC -> CHW
    blob = np.expand_dims(blob, axis=0)  # add batch dim
    return blob


# ── Postprocessing ───────────────────────────────────────────────────────────
def postprocess_yolo(output, conf_threshold, img_w, img_h):
    """
    Parse raw YOLO OpenVINO output [1, 84, N] into lists of
    normalised boxes, scores, and labels for ensemble_boxes.

    Returns:
        boxes:  list of [x1, y1, x2, y2] normalised to [0, 1]
        scores: list of float confidence values
        labels: list of int class IDs
    """
    # Output shape: [1, 4+num_classes, num_detections] e.g. [1, 84, 8400]
    predictions = np.squeeze(output)  # [84, N]
    predictions = predictions.T       # [N, 84]

    boxes_out = []
    scores_out = []
    labels_out = []

    for det in predictions:
        cx, cy, w, h = det[0], det[1], det[2], det[3]
        class_scores = det[4:]
        max_score = float(np.max(class_scores))

        if max_score < conf_threshold:
            continue

        class_id = int(np.argmax(class_scores))

        # Convert centre-xywh to corner-xyxy, normalised to [0, 1]
        x1 = (cx - w / 2) / img_w
        y1 = (cy - h / 2) / img_h
        x2 = (cx + w / 2) / img_w
        y2 = (cy + h / 2) / img_h

        # Clamp to [0, 1]
        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))

        boxes_out.append([x1, y1, x2, y2])
        scores_out.append(max_score)
        labels_out.append(class_id)

    return boxes_out, scores_out, labels_out


# ── Single-Model Benchmark ──────────────────────────────────────────────────
def benchmark_single(model, camera, num_frames, input_shape):
    """Run a single model over num_frames and collect metrics."""
    total_detections = 0
    all_confidences = []
    infer_req = model.create_infer_request()
    input_layer = model.input(0)
    output_layer = model.output(0)

    # Warm-up (discard first 5 frames)
    for _ in range(5):
        frame = camera.capture_array()
        blob = preprocess_frame(frame, input_shape)
        infer_req.infer({input_layer: blob})

    start = time.perf_counter()
    for _ in range(num_frames):
        frame = camera.capture_array()
        blob = preprocess_frame(frame, input_shape)
        result = infer_req.infer({input_layer: blob})
        output = result[output_layer]

        boxes, scores, labels = postprocess_yolo(
            output, CONF_THRESHOLD, input_shape[1], input_shape[0]
        )
        total_detections += len(scores)
        all_confidences.extend(scores)

    elapsed = time.perf_counter() - start
    fps = num_frames / elapsed
    avg_conf = float(np.mean(all_confidences)) if all_confidences else 0.0

    return fps, avg_conf, total_detections


# ── Ensemble (WBF) Benchmark ────────────────────────────────────────────────
def benchmark_ensemble(model_a, model_b, camera, num_frames, input_shape):
    """Run both models per frame, fuse with WBF, and collect metrics."""
    total_detections = 0
    all_confidences = []

    infer_req_a = model_a.create_infer_request()
    infer_req_b = model_b.create_infer_request()
    input_a = model_a.input(0)
    output_a = model_a.output(0)
    input_b = model_b.input(0)
    output_b = model_b.output(0)

    # Warm-up
    for _ in range(5):
        frame = camera.capture_array()
        blob = preprocess_frame(frame, input_shape)
        infer_req_a.infer({input_a: blob})
        infer_req_b.infer({input_b: blob})

    start = time.perf_counter()
    for _ in range(num_frames):
        frame = camera.capture_array()
        blob = preprocess_frame(frame, input_shape)

        res_a = infer_req_a.infer({input_a: blob})
        res_b = infer_req_b.infer({input_b: blob})

        boxes_a, scores_a, labels_a = postprocess_yolo(
            res_a[output_a], CONF_THRESHOLD, input_shape[1], input_shape[0]
        )
        boxes_b, scores_b, labels_b = postprocess_yolo(
            res_b[output_b], CONF_THRESHOLD, input_shape[1], input_shape[0]
        )

        # Weighted Box Fusion
        if boxes_a or boxes_b:
            boxes_list = [
                boxes_a if boxes_a else [],
                boxes_b if boxes_b else [],
            ]
            scores_list = [
                scores_a if scores_a else [],
                scores_b if scores_b else [],
            ]
            labels_list = [
                labels_a if labels_a else [],
                labels_b if labels_b else [],
            ]

            fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
                boxes_list,
                scores_list,
                labels_list,
                iou_thr=WBF_IOU_THRESHOLD,
                skip_box_thr=CONF_THRESHOLD,
            )

            total_detections += len(fused_scores)
            all_confidences.extend(fused_scores.tolist())

    elapsed = time.perf_counter() - start
    fps = num_frames / elapsed
    avg_conf = float(np.mean(all_confidences)) if all_confidences else 0.0

    return fps, avg_conf, total_detections


# ── Report Formatting ────────────────────────────────────────────────────────
def print_report(results):
    """Print the experiment report matching the expected output format."""
    sep = "=" * 52
    print(f"\n{sep}")
    print(f"     YOLO WBF ENSEMBLE EXPERIMENT REPORT")
    print(f"{sep}\n")
    print(f"Hardware: Raspberry Pi 5")
    print(f"Models: Baseline 1 (v11n), Baseline 2 (v8n), Ensemble (WBF Fusion)\n")

    header = (
        f"{'MODE':<22}| {'FPS':<11}| {'AVG CONFIDENCE':<17}| TOTAL DETECTIONS"
    )
    print(header)
    print("-" * len(header))
    print()

    for mode, fps, avg_conf, total_det in results:
        print(
            f"{mode:<22}| {fps:<11.2f}| {avg_conf:<17.2f}| {total_det}"
        )


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    # Resolve model paths
    if not os.path.isfile(MODEL_A_XML):
        print(f"ERROR: Model A not found at {MODEL_A_XML}")
        sys.exit(1)
    if not os.path.isfile(MODEL_B_XML):
        print(f"ERROR: Model B not found at {MODEL_B_XML}")
        sys.exit(1)

    # Determine input shape from Model A
    core = ov.Core()
    model_meta = core.read_model(MODEL_A_XML)
    input_shape_ov = model_meta.input(0).shape  # e.g. [1, 3, 640, 640]
    input_h, input_w = int(input_shape_ov[2]), int(input_shape_ov[3])

    print("Loading models...")
    compiled_a = load_model(MODEL_A_XML)
    compiled_b = load_model(MODEL_B_XML)
    print("Models loaded.\n")

    # Initialise Pi Camera V3
    print("Initialising Pi Camera V3...")
    camera = Picamera2()
    config = camera.create_still_configuration(
        main={"size": (INPUT_WIDTH, INPUT_HEIGHT), "format": "RGB888"}
    )
    camera.configure(config)
    camera.start()
    # Allow auto-exposure to settle
    time.sleep(2)
    print(f"Camera ready ({INPUT_WIDTH}x{INPUT_HEIGHT}).\n")

    print(f"Benchmarking over {NUM_FRAMES} frames...\n")

    # --- Baseline 1 (YOLOv11n) ---
    print("  Running BASELINE1 (YOLOv11n)...")
    fps1, conf1, det1 = benchmark_single(
        compiled_a, camera, NUM_FRAMES, (input_h, input_w)
    )
    print(f"  Done. FPS={fps1:.2f}\n")

    # --- Baseline 2 (YOLOv8n) ---
    print("  Running BASELINE2 (YOLOv8n)...")
    fps2, conf2, det2 = benchmark_single(
        compiled_b, camera, NUM_FRAMES, (input_h, input_w)
    )
    print(f"  Done. FPS={fps2:.2f}\n")

    # --- Ensemble (WBF) ---
    print("  Running ENSEMBLE_OPTIMIZED (WBF Fusion)...")
    fps_e, conf_e, det_e = benchmark_ensemble(
        compiled_a, compiled_b, camera, NUM_FRAMES, (input_h, input_w)
    )
    print(f"  Done. FPS={fps_e:.2f}\n")

    # Stop camera
    camera.stop()

    # Save results to timestamped directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.expanduser(f"~/ensemble/experiment_results_WBF_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)

    results = [
        ("BASELINE1", fps1, conf1, det1),
        ("BASELINE2", fps2, conf2, det2),
        ("ENSEMBLE_OPTIMIZED", fps_e, conf_e, det_e),
    ]

    # Print report to terminal
    print_report(results)

    # Also save report to file
    report_path = os.path.join(results_dir, "report.txt")
    import io
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()
    print_report(results)
    sys.stdout = old_stdout
    report_text = buffer.getvalue()
    with open(report_path, "w") as f:
        f.write(report_text)

    print(f"\nResults saved to: {results_dir}")


if __name__ == "__main__":
    main()
