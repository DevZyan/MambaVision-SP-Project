import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "MambaVision"))

import ssm_ref  # noqa: E402

# Must run before anything imports mambavision: registers the PyTorch scan as `mamba_ssm`
# when the CUDA package is missing, and allowlists argparse.Namespace for checkpoint loading.
ssm_ref.install()

CKPT = Path(os.environ.get("MAMBAVISION_CKPT", Path(tempfile.gettempdir()) / "mamba_vision_T.pth.tar"))


@pytest.fixture(scope="session")
def mamba_t():
    """Pretrained MambaVision-T on CPU. Downloads the checkpoint (~130 MB) on first use."""
    from mambavision.models.mamba_vision import mamba_vision_T
    try:
        return mamba_vision_T(pretrained=True, model_path=str(CKPT)).eval()
    except Exception as e:  # no network, no checkpoint
        pytest.skip(f"MambaVision-T checkpoint unavailable: {e}")
