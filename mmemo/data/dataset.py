# mmemo/data/dataset.py
from __future__ import annotations
import os, json, math, glob
from typing import List, Tuple, Dict
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from ..utils.audio import read_wav_mono_16k
from ..utils.spectrogram import log_mel_spectrogram

class MultiModalSample:
    def __init__(self, frames: List[str], audio_path: str, text_path: str, label: int):
        self.frames = frames
        self.audio_path = audio_path
        self.text_path = text_path
        self.label = label

class MultiModalDataset(Dataset):
    def __init__(self, root: str, split: str, class_names: List[str], frames: int = 8, frame_size: int = 96, audio_sr: int = 16000, audio_sec: float = 2.0, n_mels: int = 64, text_max_len: int = 64, vocab: Dict[str, int] | None = None):
        self.root = root
        self.split = split
        self.class_names = class_names
        self.frames = frames
        self.frame_size = frame_size
        self.audio_sr = audio_sr
        self.audio_sec = audio_sec
        self.n_mels = n_mels
        self.text_max_len = text_max_len
        self.vocab = vocab or {}

        self.samples: List[MultiModalSample] = []
        for cls in class_names:
            cdir = os.path.join(root, split, cls)
            if not os.path.isdir(cdir): 
                continue
            for sample_dir in sorted(glob.glob(os.path.join(cdir, "sample_*"))):
                frames_dir = os.path.join(sample_dir, "frames")
                frames = sorted(glob.glob(os.path.join(frames_dir, "*.png")))[:frames]
                audio_path = os.path.join(sample_dir, "audio.wav")
                text_path = os.path.join(sample_dir, "text.txt")
                with open(os.path.join(sample_dir, "label.json"), "r") as f:
                    label_str = json.load(f)["label"]
                label = class_names.index(label_str)
                if len(frames) == 0 or not os.path.exists(audio_path) or not os.path.exists(text_path):
                    continue
                self.samples.append(MultiModalSample(frames, audio_path, text_path, label))

        # Build minimal vocab if not provided (train split only in typical usage)
        if not self.vocab and split == "train":
            words = {}
            for s in self.samples:
                with open(s.text_path, "r", encoding="utf-8") as f:
                    for w in f.read().lower().strip().split():
                        words[w] = words.get(w, 0) + 1
            # reserve 0 for PAD, 1 for UNK
            self.vocab = {"<pad>": 0, "<unk>": 1}
            for w, _ in sorted(words.items(), key=lambda x: -x[1]):
                if len(self.vocab) >= 20000: break
                self.vocab[w] = len(self.vocab)

    def __len__(self):
        return len(self.samples)

    def _load_frames(self, paths: List[str]) -> torch.Tensor:
        imgs = []
        for p in paths:
            img = Image.open(p).convert("RGB").resize((self.frame_size, self.frame_size))
            arr = np.asarray(img).astype(np.float32) / 255.0
            arr = np.transpose(arr, (2,0,1))  # C,H,W
            imgs.append(arr)
        x = np.stack(imgs, axis=0)  # T,C,H,W
        # Uniform temporal sampling/pad
        if x.shape[0] < self.frames:
            pad = np.repeat(x[-1:], self.frames - x.shape[0], axis=0)
            x = np.concatenate([x, pad], axis=0)
        elif x.shape[0] > self.frames:
            idx = np.linspace(0, x.shape[0]-1, self.frames).round().astype(int)
            x = x[idx]
        return torch.from_numpy(x)  # (T,C,H,W)

    def _load_audio_logmel(self, path: str) -> torch.Tensor:
        wav, sr = read_wav_mono_16k(path, target_sr=self.audio_sr)
        # crop/pad
        target_len = int(self.audio_sr * self.audio_sec)
        if len(wav) < target_len:
            pad = np.zeros(target_len - len(wav), dtype=np.float32)
            wav = np.concatenate([wav, pad], axis=0)
        else:
            wav = wav[:target_len]
        wav_t = torch.from_numpy(wav)
        logmel = log_mel_spectrogram(wav_t, sr=self.audio_sr, n_fft=512, hop_length=160, win_length=400, n_mels=self.n_mels)  # (M,T)
        return logmel.unsqueeze(0)  # (1,M,T)

    def _tokenize(self, path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        with open(path, "r", encoding="utf-8") as f:
            words = f.read().lower().strip().split()
        ids = []
        for w in words[:self.text_max_len]:
            ids.append(self.vocab.get(w, 1))  # 1 is <unk>
        length = len(ids)
        if length < self.text_max_len:
            ids.extend([0] * (self.text_max_len - length))  # pad
        return torch.tensor(ids, dtype=torch.long), torch.tensor(length, dtype=torch.long)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        frames = self._load_frames(s.frames)    # (T,C,H,W)
        audio = self._load_audio_logmel(s.audio_path)  # (1,M,T)
        tokens, length = self._tokenize(s.text_path)
        label = torch.tensor(s.label, dtype=torch.long)
        return {
            "frames": frames,
            "audio": audio,
            "tokens": tokens,
            "length": length,
            "label": label
        }
