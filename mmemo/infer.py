# mmemo/infer.py
from __future__ import annotations
import os, argparse, json
import torch
from PIL import Image
import numpy as np
from .models.vision_cnn import TinyResNet
from .models.audio_cnn import AudioCNN
from .models.text_rnn import TextBiLSTM
from .models.fusion import GatedFusion
from .utils.audio import read_wav_mono_16k
from .utils.spectrogram import log_mel_spectrogram

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--sample_dir", type=str, required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    class_names = ckpt["class_names"]
    vocab = ckpt["vocab"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build models
    v_enc = TinyResNet(out_dim=cfg["model"]["vision"]["out_dim"]).to(device)
    a_enc = AudioCNN(out_dim=cfg["model"]["audio"]["out_dim"]).to(device)
    t_enc = TextBiLSTM(
        vocab_size=cfg["model"]["text"]["vocab_size"],
        embed_dim=cfg["model"]["text"]["embed_dim"],
        hidden_dim=cfg["model"]["text"]["hidden_dim"],
        num_layers=cfg["model"]["text"]["num_layers"],
        bidirectional=cfg["model"]["text"]["bidirectional"],
        dropout=cfg["model"]["text"]["dropout"],
        out_dim=cfg["model"]["text"]["out_dim"]
    ).to(device)

    fusion = GatedFusion(
        d_v=cfg["model"]["vision"]["out_dim"],
        d_a=cfg["model"]["audio"]["out_dim"],
        d_t=cfg["model"]["text"]["out_dim"],
        hidden=cfg["model"]["fusion"]["hidden"],
        n_classes=len(class_names),
        dropout=cfg["model"]["fusion"]["dropout"]
    ).to(device)

    v_enc.load_state_dict(ckpt["v_enc"]); v_enc.eval()
    a_enc.load_state_dict(ckpt["a_enc"]); a_enc.eval()
    t_enc.load_state_dict(ckpt["t_enc"]); t_enc.eval()
    fusion.load_state_dict(ckpt["fusion"]); fusion.eval()

    # Load sample
    frames_dir = os.path.join(args.sample_dir, "frames")
    frame_paths = sorted([os.path.join(frames_dir, f) for f in os.listdir(frames_dir) if f.endswith(".png")])
    imgs = []
    size = cfg["data"]["frame_size"]
    for p in frame_paths[:cfg["data"]["frames"]]:
        img = Image.open(p).convert("RGB").resize((size, size))
        arr = np.asarray(img).astype(np.float32)/255.0
        arr = np.transpose(arr, (2,0,1))
        imgs.append(arr)
    x = np.stack(imgs, axis=0)
    if x.shape[0] < cfg["data"]["frames"]:
        pad = np.repeat(x[-1:], cfg["data"]["frames"] - x.shape[0], axis=0)
        x = np.concatenate([x, pad], axis=0)
    frames = torch.from_numpy(x).unsqueeze(0)  # (1,T,C,H,W)

    audio_path = os.path.join(args.sample_dir, "audio.wav")
    wav, sr = read_wav_mono_16k(audio_path, cfg["data"]["audio_sr"])
    target_len = int(cfg["data"]["audio_sr"] * cfg["data"]["audio_sec"])
    if len(wav) < target_len:
        import numpy as np
        pad = np.zeros(target_len - len(wav), dtype=np.float32)
        wav = np.concatenate([wav, pad], axis=0)
    else:
        wav = wav[:target_len]
    wav_t = torch.from_numpy(wav)
    logmel = log_mel_spectrogram(wav_t, sr=cfg["data"]["audio_sr"], n_fft=512, hop_length=160, win_length=400, n_mels=cfg["data"]["n_mels"]).unsqueeze(0).unsqueeze(0)  # (1,1,M,T)

    with open(os.path.join(args.sample_dir, "text.txt"), "r", encoding="utf-8") as f:
        words = f.read().lower().strip().split()
    ids = [vocab.get(w, 1) for w in words[:cfg["data"]["text_max_len"]]]
    length = len(ids)
    if length < cfg["data"]["text_max_len"]:
        ids.extend([0] * (cfg["data"]["text_max_len"] - length))
    tokens = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    lengths = torch.tensor([length], dtype=torch.long)

    # Forward
    B,T,C,H,W = frames.shape
    v_feat = v_enc(frames.reshape(B*T, C, H, W).to(device)).reshape(B, T, -1).mean(dim=1)
    a_feat = a_enc(logmel.to(device))
    t_feat = t_enc(tokens.to(device), lengths.to(device))
    logits = fusion(v_feat, a_feat, t_feat)
    prob = torch.softmax(logits, dim=-1)[0]
    idx = int(torch.argmax(prob).item())
    print("Prediction:", class_names[idx])
    print("Probabilities:", {class_names[i]: float(prob[i].item()) for i in range(len(class_names))})

if __name__ == "__main__":
    main()
