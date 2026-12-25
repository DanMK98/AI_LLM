# Transformer training

Run these PowerShell examples from the project root. Choose unused output
directories for new runs. Both trainers default to `data/sample.txt`. A fresh
checkout includes the sample and source code. Supply checkpoints locally for
generation or resume, or create one with the [quick start](README.md#quick-start-on-windows).

## Train a byte-level BPE tokenizer and model

The first command learns a tokenizer on the first 80% of the sample. The second
starts a transformer with that tokenizer. Omit `--tokenizer` for character training.

```powershell
.\.venv\Scripts\python.exe train_tokenizer.py --vocab-size 320 --output-dir experiments/sample_bpe
.\.venv\Scripts\python.exe train_transformer.py --scratch --tokenizer experiments/sample_bpe/tokenizer.json --batch-size 2 --steps 1 --eval-batches 1 --output-dir experiments/sample_bpe
.\.venv\Scripts\python.exe generate_transformer.py --checkpoint experiments/sample_bpe/latest.pt --prompt "The" --length 20
```

The default model uses 6 blocks, 8 heads, 256 embedding dimensions and a context
of 256 tokens. Each part of the 80/20 split needs more tokens than the context
size. A larger vocabulary can shorten the encoded sample too much. Use a smaller
vocabulary or a larger corpus in that case. Generation length counts new tokens.
The trainer selects CUDA when available. Use `--device cpu` to force CPU.

## Full corpus

Keep your full UTF-8 corpus at `data/input.txt` locally. Pass the same input to
both trainers and to every resume command for that run.

```powershell
.\.venv\Scripts\python.exe train_tokenizer.py --input data/input.txt --vocab-size 2048 --output-dir experiments/full_bpe
.\.venv\Scripts\python.exe train_transformer.py --scratch --input data/input.txt --tokenizer experiments/full_bpe/tokenizer.json --batch-size 32 --steps 1000 --eval-every 200 --output-dir experiments/full_bpe
.\.venv\Scripts\python.exe train_transformer.py --resume experiments/full_bpe/latest.pt --input data/input.txt --steps 1000 --output-dir experiments/full_bpe
```

Save the original text, tokenizer.json and tokenizer_metadata.json together for
reproducibility. The trainer checks the text fingerprint, split and tokenizer
fingerprint when metadata is present. For older runs such as
`experiments/finance_bpe_2048`, the current local input may differ from the
original. Restore the matching corpus before resuming. Generation only needs
the checkpoint, which carries its own tokenizer.

## Checkpoints

- `--scratch` initializes new weights. With no source flag the trainer expects
  `checkpoints/best_transformer_2blocks.pt`, a local legacy file.
- `--weights PATH` starts with saved weights and a fresh AdamW optimizer. Use it
  for a deliberate change of corpus with a compatible vocabulary.
- `--resume PATH` restores the optimizer, step, evaluation settings and random
  streams. A changed corpus triggers an error for checkpoints with a text hash.
  Older checkpoints without a hash cannot detect a change.
- `--steps` counts additional updates. Override saved settings with
  `--batch-size`, `--learning-rate` or `--eval-every`. Training batch size
  changes leave the evaluation batch size alone.

The trainer saves `latest.pt` at each evaluation and at the final step. It saves
`best.pt` when validation loss improves, including the initial baseline. A new
run refuses to overwrite these files. The default output directory is
`experiments/transformer_checkpoints`. The tokenizer trainer defaults to
`experiments/finance_bpe_2048`, so use an explicit output directory for demos.
Generation defaults to that finance directory's local `best.pt`.

## Extend context

Use a separate empty directory and a target larger than the source context.
This example continues the sample run from the README.

```powershell
.\.venv\Scripts\python.exe prepare_context.py --source experiments/sample/latest.pt --context-size 512 --output-dir experiments/sample_extended
.\.venv\Scripts\python.exe train_transformer.py --resume experiments/sample_extended/initial.pt --steps 1 --batch-size 2 --output-dir experiments/sample_extended
```

Preparation copies the old position rows and initializes new rows using the seed.
It resets the optimizer and step. Train the new positions before judging output.
For a full corpus run, add the matching input flag when resuming.

## QKV conversion

These optional commands need the original local `experiments/attention_experiment/best.pt`.
Conversion combines separate attention projections and writes `best_qkv_weights.pt`
once. It drops incompatible optimizer state. If the converted file already exists,
run only the comparison. Use `--weights` to train from converted weights.

```powershell
.\.venv\Scripts\python.exe convert_qkv.py
.\.venv\Scripts\python.exe check_qkv.py --device cpu
```

## Local files and Git

Git tracks only the sample under data. Generated tokenizer pairs, checkpoints
and temporary checkpoint files stay local. Keep run folders and their metadata
together. Back up the full corpus and any valuable runs outside the repository
before switching to a branch that tracks those paths. Untracking keeps files
on the current machine but leaves earlier versions in Git history.
