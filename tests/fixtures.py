"""Build small, disposable checkpoints using the same code as the CLI."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

# Direct execution starts with tests/ on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm import training


def make_checkpoint(test, context_size):
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    output = Path(directory.name)
    with patch.object(training, "DEFAULT_ARCHITECTURE", dict(
        context_size=context_size, embedding_size=32, num_heads=4, num_layers=2,
    )):
        training.main([
            "--scratch", "--device", "cpu", "--steps", "1",
            "--batch-size", "2", "--eval-batches", "1", "--output-dir", str(output),
        ])
    return output / "latest.pt"
