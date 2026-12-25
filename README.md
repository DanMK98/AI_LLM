# Transformer experiments

Train a small language model and sample text from it. Both training commands use
[data/sample.txt](data/sample.txt) by default. This short story is for testing the
workflow. For full runs, supply your own UTF-8 file with `--input data/input.txt`.

## Quick start on Windows

Run from the repository root with Python, PyTorch and Hugging Face `tokenizers`.
If you already have the project environment, skip the setup commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch tokenizers
```

For GPU training, select a CUDA build of PyTorch compatible with your GPU.
Run a single training step and generate a few characters using the new checkpoint:

```powershell
.\.venv\Scripts\python.exe train_transformer.py --scratch --steps 1 --batch-size 2 --eval-batches 1 --output-dir experiments/sample
.\.venv\Scripts\python.exe generate_transformer.py --checkpoint experiments/sample/latest.pt --prompt "The" --length 20
```

Use a new output directory for each fresh run. See [training instructions](TRAINING.md)
for BPE, resuming, context extension and older checkpoints.

## Layout

| Path | Purpose |
| --- | --- |
| Root scripts | Train a tokenizer or model, generate text, extend context and convert or check QKV weights |
| `llm/` | Attention, transformer model, text tokenizers, training loop, checkpoint helpers and project paths |
| `tests/` | Tests that build temporary models and tokenizers |
| `data/` | Tracked sample and local corpora |
| `experiments/` | Local run folders with checkpoints and generated tokenizers |
| `checkpoints/` | Optional legacy weights for the trainer |
| `legacy_archive/` | Historical scripts with older import paths and data requirements |

## Tests

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -v
```

The suite runs without saved experiments. To check a historical attention run,
see [QKV conversion](TRAINING.md#qkv-conversion).
