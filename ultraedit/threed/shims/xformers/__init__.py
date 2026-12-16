"""Stand-in for xformers: ``memory_efficient_attention`` with ``fmha.BlockDiagonalMask``, computed with PyTorch's
scaled_dot_product_attention (q, k, v made contiguous first; see ``ultraedit.threed.backbone``)."""
__version__ = "0.0.0+shim"
