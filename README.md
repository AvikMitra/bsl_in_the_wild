# BSL in the Wild

Real-time British Sign Language (BSL) recognition from webcam or video. Detects
and tracks people in the frame, extracts per-person ViT-B/16 features, and
classifies BSL glosses using a contrastive transformer trained on the BOBSL
dataset.

---

## Requirements

- Python 3.9+
- CUDA-capable GPU recommended (CPU works but is slow for the full model)

Install dependencies:

```bash
pip install -r requirements.txt
```

Additionally, `lmdb` and `tqdm` are needed for training:

```bash
pip install lmdb tqdm
```

---

## External files you need to download

Several large files are not included in the repository and must be obtained
separately.

### 1. YOLOv8n person detector

```bash
python - <<'EOF'
from ultralytics import YOLO
YOLO("yolov8n.pt")   # downloads automatically on first use
EOF
```

Or download manually from [ultralytics/assets](https://github.com/ultralytics/assets/releases) and place `yolov8n.pt` in the repo root. Update `person_model` in `config.yaml` if you put it elsewhere.

### 2. Contrastive sign recognition model checkpoint

The sign encoder must be trained on the
[BOBSL dataset](https://www.robots.ox.ac.uk/~vgg/data/bobsl/).
**There is no pre-trained checkpoint available for download** — you need to
train it yourself using the steps in the [Training](#training-from-scratch)
section below.

Getting the checkpoint requires:

1. **Apply for BOBSL access** — submit a data agreement to the BBC/Oxford VGG
   group via the link above. Approval typically takes a few days.
2. **Pre-extract ViT-B/16 features** from the BOBSL video at 25 fps and store
   them in LMDB format (see [Training](#training-from-scratch) for the exact
   format).
3. **Run `train_contrastive.py`** — training is expected to take multiple hours on a single GPU.
   The best checkpoint is saved as `model_best.pth`.

Once you have `model_best.pth`, update `config.yaml`:

```yaml
sign_detector:
  cslr2:
    checkpoint: /path/to/model_best.pth
```

### 3. Vocabulary and word embeddings

Two pickle files are required, both produced from the BOBSL annotation files
during dataset preparation:

**Vocabulary** — included in the BOBSL release as a JSON file:

```
bobsl_vocab_2281.json 
```

**Word embeddings** — pre-computed embeddings are available for download from
the BOBSL dataset page (requires data agreement). Look for the
*LiTFiE Embeddings* entry. If the file is absent, the embeddings are computed
automatically on first run using T5-large (~30 s) and cached next to the
checkpoint.


Update `config.yaml`:

```yaml
sign_detector:
  cslr2:
    vocab_path:       /path/to/bobsl_vocab_2281.json
    word_embds_path:  /path/to/word_embds.pkl   # optional
```

### 4. MediaPipe hand model (optional)

Only needed if you want to use the MediaPipe activity-detection baseline:

```bash
mkdir -p models
curl -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

---

## Configuration

All runtime settings live in `config.yaml`. Key fields:

```yaml
detector: cslr2          # cslr2 | mediapipe | generic

person_model: yolov8n.pt
confidence_threshold: 0.5
iou_threshold: 0.4
device: cuda             # cuda | cpu | mps (Apple Silicon)

input:
  source: 0              # webcam index, or path to a video file
  width:  1280
  height: 720

sign_detector:
  cslr2:
    checkpoint:      /path/to/model_best.pth
    vocab_path:      /path/to/vocab.pkl
    word_embds_path: /path/to/word_embds.pkl
    buffer_size:     32   # frames to accumulate before predicting
    predict_interval: 1   # run encoder every N frames (raise to reduce GPU load)
```

---

## Running inference

### Webcam

```bash
python run.py
```

Press `q` to quit.

### Video file

Set `source` in `config.yaml` to the video path, then:

```bash
python run.py --config config.yaml
```

### Simpler detectors (no checkpoint required)

```yaml
detector: generic     # always returns a placeholder — useful for testing the pipeline
detector: mediapipe   # hand-presence activity detection, no gloss classification
```

---

## Benchmarking (per-stage latency)

Runs 300 frames and reports mean/p95 latency broken down by pipeline stage:

```bash
python run.py --benchmark
```

Results are printed to the terminal and saved to `results/benchmark.json`.

---

## Evaluation

Evaluates signing activity detection and gloss retrieval against an annotated
test CSV.

**CSV format:**

```
video_path,start_sec,end_sec,gloss,is_signing
/data/bobsl/clip01.mp4,0.0,2.4,HELLO,1
/data/bobsl/clip02.mp4,0.0,1.8,THANK-YOU,1
```

```bash
python eval_baselines.py \
    --config config.yaml \
    --annotations test.csv \
    --output eval_results.json
```

Flags:

| Flag | Effect |
|---|---|
| `--skip-activity` | Skip signing activity detection |
| `--skip-retrieval` | Skip gloss retrieval |
| `--skip-mediapipe` | Skip MediaPipe baseline (requires `.task` file) |
| `--device cuda` | Override device |

---

## Buffer size ablation

Sweeps buffer sizes `{8, 16, 32, 64}` and reports Top-1, Top-5 retrieval
accuracy and encoder latency for each. ViT features are extracted once and
reused across all buffer sizes.

```bash
python ablation_buffer_size.py \
    --config config.yaml \
    --annotations test.csv \
    --output ablation_results.json
```

Pass `--buffer-sizes 8 16 32 64` to customise the sweep.

---

## Training (from scratch)

### 1. Prepare LMDB feature store

Download features from BOBSL dataset in
LMDB with keys `{clip_id}_{frame_idx:06d}` (values: raw `float32` bytes, length
768).

### 2. Prepare manifest JSON

```json
[
  {"clip_id": "ep01_000042", "num_frames": 32, "subtitle": "thank you very much"},
  ...
]
```

### 3. Run training

```bash
python train_contrastive.py \
    --manifest-train data/train.json \
    --manifest-val   data/val.json \
    --lmdb-train     data/train_feats.lmdb \
    --lmdb-val       data/val_feats.lmdb \
    --output-dir     runs/contrastive_001 \
    --epochs 20 \
    --batch-size 64 \
    --lr 5e-5 \
    --device cuda
```

Checkpoints are saved to `--output-dir` as `model_best.pth` (lowest validation
loss) and `model_last.pth`.

To resume from a checkpoint:

```bash
python train_contrastive.py ... --checkpoint runs/contrastive_001/model_last.pth
```

---

## Repository structure

```
run.py                   # main inference entry point
train_contrastive.py     # training script
eval_baselines.py        # evaluation for Tables 1 & 2
ablation_buffer_size.py  # buffer size ablation for Table 4
benchmark_runner.py      # per-stage latency profiler for Table 3
person_detector.py       # YOLOv8n person detection
crop_tracker.py          # IoU-based multi-person tracking
renderer.py              # overlay drawing
config.yaml              # runtime configuration

sign_detector/
  __init__.py            # detector factory (load_detector)
  base.py                # SignDetectorBase interface
  cslr2_detector.py      # full contrastive model (ViT + transformer + NN retrieval)
  mediapipe_detector.py  # MediaPipe hand-presence baseline
  generic.py             # placeholder detector
```

---


## Contributors

Jeffrin and Avik Mitra.
