# Multimodal Emotion Recognition for Enhanced HCI
A clean, production-ready PyTorch starter that performs **multimodal emotion recognition** by fusing features from:
- **Video** (facial expression frames → small ResNet-like CNN)
- **Audio** (waveform → log-mel spectrogram → Audio-CNN)
- **Text** (utterance → BiLSTM encoder)
- **Fusion** (gated attention + late concatenation)

The project runs end-to-end on a **tiny synthetic dataset** (auto-generated) so you can verify training/inference immediately. Replace the dataset with your own later using the same folder schema.

## Features
- Modular, well-documented code with type hints.
- Deterministic training by default.
- Robust config via `config.yaml`.
- Clear separation of concerns: data → encoders → fusion → head.
- Minimal dependencies; no external pretrained downloads required.
- CPU-friendly shapes; can scale to GPU easily.

## Quick Start
```bash
# 1) Create and activate a virtual environment (conda or venv)
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install requirements
pip install -r requirements.txt

# 3) Generate a tiny synthetic dataset (3 classes, 60 samples)
python scripts/generate_tiny_dataset.py --out data/tiny --samples 60 --classes neutral,happy,angry

# 4) Train (uses CPU by default)
python -m mmemo.train --config config.yaml --data_root data/tiny --epochs 5

# 5) Inference on a single sample folder
python -m mmemo.infer --checkpoint runs/last.ckpt --sample_dir data/tiny/val/neutral/sample_000
```

## Data Layout (per sample)
Each sample is a **folder** containing three files/dirs and a `label.json`:
```
sample_xxx/
  frames/          # several .png frames of the face (e.g., 8 frames)
  audio.wav        # mono 16kHz PCM WAV
  text.txt         # transcript text
  label.json       # { "label": "happy" }
```

## Config
Edit `config.yaml` for encoders, fusion, and training hyperparams. CLI args override config.

## Replace the Dataset
- Put your real data into the same structure under `data/your_dataset/{train,val,test}`.
- Map your emotion strings in `config.yaml: data.class_names`.

## License
MIT – do anything; attribution appreciated.
