# okc: problem=muse_bf16_proj
"""High-batch experiment: expose the existing lossless compressed WGMMA path."""

from pathlib import Path as _Path
import importlib.util as _importlib_util

_source = _Path(__file__).with_name("submission.py")
_spec = _importlib_util.spec_from_file_location("okc_pilot_wide_parent", _source)
_parent = _importlib_util.module_from_spec(_spec)
_spec.loader.exec_module(_parent)

# Include the lossless compressed WGMMA route in prepare-time route selection
# for BF16 shapes above 32 tokens. Existing cuBLAS/GQ/GQX candidates remain.
_parent.WIDE_BF16 = True
prepare = _parent.prepare
kernel_fn = _parent.kernel_fn
