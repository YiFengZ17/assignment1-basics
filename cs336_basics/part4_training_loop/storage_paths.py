"""Storage defaults shared by CLI tools; overrides are optional."""
import os
from pathlib import Path
DATA_ROOT = Path(os.environ.get("CS336_DATA_ROOT", str(Path.home()/"datasets/CS336"))).expanduser()
RUN_ROOT = Path(os.environ.get("CS336_RUN_ROOT", str(Path.home()/"experiments/CS336"))).expanduser()
MODEL_ROOT = Path(os.environ.get("CS336_MODEL_ROOT", str(Path.home()/"models/CS336"))).expanduser()

def dataset_directory(value, workspace):
    if value.startswith("datasets:"):
        return DATA_ROOT / value.removeprefix("datasets:")
    return workspace / Path(os.path.expandvars(value)).expanduser()
