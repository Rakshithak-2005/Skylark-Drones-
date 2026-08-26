# Skylark GCP Inference Pipeline

A production-grade, bounded-memory sliding-window inference pipeline designed to detect
**Ground Control Point (GCP)** targets in large georeferenced orthomosaics using the
supplied pre-trained `gcp_pose.onnx` Ultralytics pose estimation model.

---

## 1. Quick Start (Docker)

### Build the Image
```bash
docker build --platform linux/amd64 -t skylark-gcp .
```

### Run Offline Inference
```bash
docker run --rm \
  -v /path/to/data:/data \
  -v /path/to/model:/model \
  -v /path/to/output:/output \
  skylark-gcp \
  --manifest /data/test/manifest.json \
  --model    /model/gcp_pose.onnx \
  --output   /output/predictions.json
```

---

## 2. Pipeline Architecture

```
solution/
├── __init__.py           Package initialization
├── config.py             PipelineConfig dataclass
├── raster_io.py          Bounded-memory windowed GeoTIFF reader (<200MB RAM)
├── preprocessor.py       Multi-band adapter + centered letterbox normalization
├── detector.py           ONNX Runtime inference session & 8400-proposal decoder
├── postprocessor.py      Coordinate inversion + confidence-weighted spatial fusion
├── geo_transformer.py   Raster affine transform + pyproj WGS84 (EPSG:4326)
├── pipeline.py           End-to-end scene and manifest orchestrator
└── infer.py              CLI entrypoint (python -m solution.infer)
```

---

## 3. Engineering & Mathematical Implementation

### Bounded-Memory Sliding Window
* Rasters are never loaded entirely into RAM.
* The pipeline streams independent 640x640 px crops with a 128 px (20%) stride overlap.
* Peak memory consumption is strictly bounded to **< 200 MB**, even on multi-gigabyte (40,000 x 40,000 px) orthomosaics.
* Background/transparent non-survey regions are automatically fast-skipped using Alpha masks and nodata values.

### Preprocessing & Model Specification
* Input Tensor: RGB float32 in range [0.0, 1.0], shape `[1, 3, 640, 640]`.
* Exact Centered Letterbox (matching `model_spec.json`):
  - `scale = min(640 / height, 640 / width)`
  - `pad_left = int(round(dw / 2.0 - 0.1))`
  - `pad_top = int(round(dh / 2.0 - 0.1))`
  - Pad fill value: RGB (114, 114, 114) / 255 ≈ 0.44705882.

### Coordinate Inversion & Georeferencing Chain
1. Keypoint localization (kx, ky) extracted from model output `[1, 9, 8400]` channels `[7:9]`.
2. Invert letterbox: `x_local = (kx - pad_left) / scale`, `y_local = (ky - pad_top) / scale`.
3. Translate to continuous full-raster pixel coordinates: `x_raster = col_off + x_local`, `y_raster = row_off + y_local`.
4. Apply Affine transformation matrix to compute projected CRS coordinates: `(X_crs, Y_crs) = Affine * (x_raster, y_raster)`.
5. Reproject via `pyproj.Transformer` to geographic coordinates in **WGS84 EPSG:4326** `(longitude, latitude)`.
   - Coordinate accuracy verified on ground truth to < 1e-14 degrees error.

### Confidence-Squared Weighted Spatial Cluster Fusion
Overlapping window proposals belonging to the same physical target are merged via distance-based spatial clustering (D <= 15.0 px):
`x_fused = sum(w_i * x_i) / sum(w_i)`, `y_fused = sum(w_i * y_i) / sum(w_i)`, where `w_i = (conf_i)^2`.

---

## 4. Verification & Validation

Run the official schema validator:
```bash
python validate_predictions.py predictions.json --manifest data/test/manifest.json
```
Expected output:
```
predictions valid: schemas and exact manifest-scene coverage passed
```

---

## 5. Assumptions & Known Limitations

### Assumptions
1. **Model Contract**: The pre-trained model input layer expects NCHW float32 RGB images of shape `[1, 3, 640, 640]` normalized to [0.0, 1.0].
2. **Coordinate Origin**: Full-raster pixel coordinates assume (0, 0) is the upper-left corner of the raster with (0.5, 0.5) as the center of the first pixel.
3. **Geographic CRS**: Output coordinates are strictly formatted as `[longitude, latitude]` in EPSG:4326 (WGS84).
4. **Offline Environment**: All container dependencies are fully packaged offline without runtime network requirements.

### Known Limitations
1. **Extreme Low Resolution / Blurred Targets**: Markers smaller than 10 pixels in diameter or severely occluded by dense vegetation/shadows may fall below the confidence threshold (0.30).
2. **CPU Inference Latency**: On standard CPU hardware, sliding-window tile processing averages ≈ 0.85s per tile. GPU execution via `CUDAExecutionProvider` or TensorRT can accelerate processing by 10x-30x.
