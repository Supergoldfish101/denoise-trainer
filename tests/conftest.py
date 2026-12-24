import os
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
os.environ["DENOISE_TRAINER_DATA"] = tempfile.mkdtemp(prefix="denoise-trainer-tests-")  # never the user's own data


@pytest.fixture(scope="session")
def photo_set(tmp_path_factory):
    """A folder of generated raws of every kind, and what each should be sorted as."""
    import scenes

    root = tmp_path_factory.mktemp("photos")
    return root, scenes.make_set(root)
