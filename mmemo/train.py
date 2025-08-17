# mmemo/train.py
from __future__ import annotations
import os, argparse, yaml
from typing import List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

from .utils.train_utils import set_seed, get_device, save_ckpt
from .data.dataset import MultiModalDataset
from .models.vision_cnn import TinyResNet
from .models.audio_cnn import AudioCNN
from .models.text_rnn import TextBiLSTM
from .models.fusion import GatedFusion

def collate(batch):
    # Simple collate since items are already tensors with consistent shapes
    out = {}
    for k in batch[0].keys():
        out[k] = torch.stack([b[k] for b in batch], dim=0) if k not in ["length"] else torch.stack([b[k] for b in batch], dim=0).squeeze(-1)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config.yaml")
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r"))
    if args.epochs is not None: cfg["train"]["epochs"] = args.epochs

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])

    class_names: List[str] = cfg["data"]["class_names"]
    # Build train dataset (also builds vocab)
    train_ds = MultiModalDataset(args.data_root, "train", class_names,
        frames=cfg["data"]["frames"], frame_size=cfg["data"]["frame_size"],
        audio_sr=cfg["data"]["audio_sr"], audio_sec=cfg["data"]["audio_sec"],
        n_mels=cfg["data"]["n_mels"], text_max_len=cfg["data"]["text_max_len"]
    )
    # Share vocab with val
    val_ds = MultiModalDataset(args.data_root, "val", class_names,
        frames=cfg["data"]["frames"], frame_size=cfg["data"]["frame_size"],
        audio_sr=cfg["data"]["audio_sr"], audio_sec=cfg["data"]["audio_sec"],
        n_mels=cfg["data"]["n_mels"], text_max_len=cfg["data"]["text_max_len"],
        vocab=train_ds.vocab
    )

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"], collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"], collate_fn=collate)

    # Models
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

    params = list(v_enc.parameters()) + list(a_enc.parameters()) + list(t_enc.parameters()) + list(fusion.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"])
    criterion = nn.CrossEntropyLoss()

    best_val = 0.0
    out_dir = cfg["train"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        v_enc.train(); a_enc.train(); t_enc.train(); fusion.train()
        total, correct, loss_sum = 0, 0, 0.0
        for batch in train_loader:
            frames = batch["frames"].to(device)      # (B,T,C,H,W)
            audio = batch["audio"].to(device)        # (B,1,M,T)
            tokens = batch["tokens"].to(device)      # (B,L)
            lengths = batch["length"].to(device)     # (B,)
            labels = batch["label"].to(device)

            # Vision: process each frame then mean-pool over time
            B,T,C,H,W = frames.shape
            v_feat = v_enc(frames.reshape(B*T, C, H, W)).reshape(B, T, -1).mean(dim=1)

            # Audio
            a_feat = a_enc(audio)

            # Text
            t_feat = t_enc(tokens, lengths)

            logits = fusion(v_feat, a_feat, t_feat)
            loss = criterion(logits, labels)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            opt.step()

            loss_sum += float(loss.item()) * B
            pred = logits.argmax(dim=1)
            correct += int((pred == labels).sum().item())
            total += B

        train_acc = correct / max(1,total)
        train_loss = loss_sum / max(1,total)

        # Validation
        v_enc.eval(); a_enc.eval(); t_enc.eval(); fusion.eval()
        v_total, v_correct = 0, 0
        all_y, all_p = [], []
        with torch.no_grad():
            for batch in val_loader:
                frames = batch["frames"].to(device)
                audio = batch["audio"].to(device)
                tokens = batch["tokens"].to(device)
                lengths = batch["length"].to(device)
                labels = batch["label"].to(device)

                B,T,C,H,W = frames.shape
                v_feat = v_enc(frames.reshape(B*T, C, H, W)).reshape(B, T, -1).mean(dim=1)
                a_feat = a_enc(audio)
                t_feat = t_enc(tokens, lengths)

                logits = fusion(v_feat, a_feat, t_feat)
                pred = logits.argmax(dim=1)
                v_correct += int((pred == labels).sum().item())
                v_total += labels.size(0)
                all_y.extend(labels.cpu().tolist())
                all_p.extend(pred.cpu().tolist())

        val_acc = v_correct / max(1,v_total)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.3f} val_acc={val_acc:.3f}")

        if val_acc >= best_val:
            best_val = val_acc
            save_ckpt({
                "v_enc": v_enc.state_dict(),
                "a_enc": a_enc.state_dict(),
                "t_enc": t_enc.state_dict(),
                "fusion": fusion.state_dict(),
                "vocab": train_ds.vocab,
                "class_names": class_names,
                "config": cfg,
                "epoch": epoch
            }, os.path.join(out_dir, "best.ckpt"))
        save_ckpt({
            "v_enc": v_enc.state_dict(),
            "a_enc": a_enc.state_dict(),
            "t_enc": t_enc.state_dict(),
            "fusion": fusion.state_dict(),
            "vocab": train_ds.vocab,
            "class_names": class_names,
            "config": cfg,
            "epoch": epoch
        }, os.path.join(out_dir, "last.ckpt"))

    # Final report on val
    y_true = torch.tensor(all_y)
    y_pred = torch.tensor(all_p)
    print("Validation classification report:")
    try:
        from sklearn.metrics import classification_report
        print(classification_report(y_true, y_pred, target_names=class_names))
    except Exception as e:
        print("Install scikit-learn for detailed metrics:", e)

if __name__ == "__main__":
    main()
