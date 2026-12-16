"""Pure-PyTorch stand-ins for the compiled packages TRELLIS imports (spconv, xformers, kaolin).

This directory is put on ``sys.path`` by :func:`ultraedit.threed.backbone.import_trellis` (backend ``"torch"``), so
TRELLIS's own ``import spconv.pytorch`` / ``import xformers.ops`` / ``import kaolin`` resolve to these modules. They cover
only what TRELLIS inference uses and run on any GPU PyTorch supports (ROCm or CUDA).
"""
