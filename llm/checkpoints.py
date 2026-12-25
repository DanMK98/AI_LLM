import random

import torch


def capture_rng(train_rng):
    return dict(
        python=random.getstate(),
        torch_cpu=torch.get_rng_state(),
        torch_cuda=(
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
        train=train_rng.get_state(),
    )


def restore_rng(states, train_rng):
    random.setstate(states["python"])
    torch.set_rng_state(states["torch_cpu"])
    train_rng.set_state(states["train"])
    if torch.cuda.is_available() and len(states["torch_cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(states["torch_cuda"])
    elif states["torch_cuda"] or torch.cuda.is_available():
        print("CUDA topology changed; CUDA random streams cannot be restored exactly.")


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
