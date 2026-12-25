from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample.txt"
LEGACY = ROOT / "checkpoints" / "best_transformer_2blocks.pt"
