"""Download an English Whisper model for local, offline use."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


MODELS_DIR = Path(__file__).parent / "models"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download an English speech model for offline use.")
    parser.add_argument(
        "--model",
        choices=("base.en", "small.en", "medium.en"),
        default="base.en",
        help="base.en is faster for live captions; medium.en is more accurate for sentence correction.",
    )
    model_name = parser.parse_args().model
    model_dir = MODELS_DIR / f"faster-whisper-{model_name}"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=f"Systran/faster-whisper-{model_name}",
        local_dir=model_dir,
    )
    print(f"Model ready at: {model_dir}")


if __name__ == "__main__":
    main()
