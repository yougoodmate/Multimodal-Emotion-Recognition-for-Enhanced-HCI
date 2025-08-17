# scripts/generate_tiny_dataset.py
from __future__ import annotations
import os, argparse, random, json, math
from typing import List
import numpy as np
from PIL import Image, ImageDraw
from mmemo.utils.audio import write_wav_mono_16k

def make_face(frame_size: int, emotion: str, seed: int) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", (frame_size, frame_size), (20, 20, 26))
    d = ImageDraw.Draw(img)
    # Face circle
    cx, cy = frame_size//2, frame_size//2
    r = frame_size//2 - 6
    d.ellipse((cx-r, cy-r, cx+r, cy+r), fill=(220, 200, 120))
    # Eyes
    eye_dx = int(r*0.4)
    eye_y = cy - int(r*0.2)
    d.ellipse((cx-eye_dx-10, eye_y-10, cx-eye_dx+10, eye_y+10), fill=(0,0,0))
    d.ellipse((cx+eye_dx-10, eye_y-10, cx+eye_dx+10, eye_y+10), fill=(0,0,0))
    # Mouth by emotion
    if emotion == "happy":
        d.arc((cx-int(r*0.5), cy, cx+int(r*0.5), cy+int(r*0.8)), start=0, end=180, fill=(0,0,0), width=4)
    elif emotion == "angry":
        d.line((cx-int(r*0.4), cy+int(r*0.2), cx+int(r*0.4), cy+int(r*0.2)), fill=(0,0,0), width=4)
        # eyebrows
        d.line((cx-eye_dx-12, eye_y-18, cx-eye_dx+2, eye_y-6), fill=(0,0,0), width=5)
        d.line((cx+eye_dx+12, eye_y-18, cx+eye_dx-2, eye_y-6), fill=(0,0,0), width=5)
    else: # neutral
        d.line((cx-int(r*0.4), cy+int(r*0.2), cx+int(r*0.4), cy+int(r*0.2)), fill=(0,0,0), width=4)
    return img

def synth_audio(sr: int, sec: float, emotion: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, sec, int(sr*sec), endpoint=False)
    base_freq = 180 if emotion=="happy" else (120 if emotion=="neutral" else 100)
    wav = 0.2*np.sin(2*np.pi*base_freq*t)
    # jitter and noise
    wav += 0.03 * rng.standard_normal(size=t.shape)
    # amplitude envelope per emotion
    if emotion == "angry":
        env = np.clip(1.5*np.sin(2*np.pi*2*t) + 0.5, 0, 1)
        wav *= env
    elif emotion == "happy":
        env = 0.5*(1+np.sin(2*np.pi*1.2*t))
        wav *= env
    return wav.astype(np.float32)

def synth_text(emotion: str, seed: int) -> str:
    rng = random.Random(seed)
    neutral = ["Okay", "I see", "Let me think", "Hmm", "That is fine"]
    happy = ["Great!", "Awesome", "I am excited", "This is wonderful", "So happy"]
    angry = ["No!", "This is bad", "I am upset", "Why now", "Stop it"]
    pool = {"neutral": neutral, "happy": happy, "angry": angry}[emotion]
    words = [rng.choice(pool) for _ in range(rng.randint(4,10))]
    return " ".join(words)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--samples", type=int, default=60)
    ap.add_argument("--classes", type=str, default="neutral,happy,angry")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--frame_size", type=int, default=96)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--sec", type=float, default=2.0)
    args = ap.parse_args()

    classes: List[str] = [c.strip() for c in args.classes.split(",")]
    rng = random.Random(1234)

    for split in ["train", "val"]:
        for cls in classes:
            for i in range(args.samples//2 if split=="train" else max(1,args.samples//10)):
                sdir = os.path.join(args.out, split, cls, f"sample_{i:03d}")
                os.makedirs(os.path.join(sdir, "frames"), exist_ok=True)
                # frames
                for f in range(args.frames):
                    img = make_face(args.frame_size, cls, seed= rng.randint(0, 10_000) + f)
                    img.save(os.path.join(sdir, "frames", f"{f:03d}.png"))
                # audio
                audio = synth_audio(args.sr, args.sec, cls, seed=rng.randint(0,10_000))
                write_wav_mono_16k(os.path.join(sdir, "audio.wav"), audio, sr=args.sr)
                # text
                text = synth_text(cls, seed=rng.randint(0,10_000))
                with open(os.path.join(sdir, "text.txt"), "w", encoding="utf-8") as tf:
                    tf.write(text)
                # label
                with open(os.path.join(sdir, "label.json"), "w") as jf:
                    json.dump({"label": cls}, jf)

    print(f"Generated tiny dataset at: {args.out}")

if __name__ == "__main__":
    main()
