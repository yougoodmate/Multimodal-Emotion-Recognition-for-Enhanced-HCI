import argparse
import os
from pathlib import Path
import numpy as np
import soundfile as sf
from imageio import imwrite
import json


def create_tiny_dataset(output_dir: Path):
    emotions = ["neutral", "happy", "angry"]
    splits = ["train", "val"]

    for split in splits:
        for emotion in emotions:
            sample_dir = output_dir / split / emotion / "sample_000"
            sample_dir.mkdir(parents=True, exist_ok=True)

            # Frames (3 random images)
            frames_dir = sample_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            for f in range(3):
                img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
                imwrite(frames_dir / f"frame_{f:03d}.png", img)

            # Audio (random noise wav)
            sr = 16000
            audio = np.random.randn(sr).astype(np.float32)
            sf.write(sample_dir / "audio.wav", audio, sr)

            # Text
            text = f"This is a {emotion} text sample."
            (sample_dir / "text.txt").write_text(text)

            # Label
            with open(sample_dir / "label.json", "w") as f:
                json.dump({"label": emotion}, f)

    print(f"Tiny dataset generated at {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a tiny synthetic dataset for multimodal emotion recognition.")
    parser.add_argument("--output", type=str, default="data/tiny", help="Output directory for dataset")
    args = parser.parse_args()

    output_path = Path(args.output)
    create_tiny_dataset(output_path)
