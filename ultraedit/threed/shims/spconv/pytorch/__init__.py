"""Minimal stand-in for ``spconv.pytorch``: ``SparseConvTensor`` (a data container) and ``SubMConv3d``.

TRELLIS (``SPARSE_BACKEND=spconv``) uses only stride-1 submanifold convolutions with kernel 3 or 1: the output
coordinates are the input coordinates, and ``out[p] = sum_k W[k] x[p + k - c] + b`` (cross-correlation, as a dense
Conv3d; ``c`` is the kernel center). Weight layout follows spconv 2.x (``FILTER_HWIO = False``):
``(Cout, kD, kH, kW, Cin)``, the spatial axes matching ``indices[:, 1:4]``. Neighbor tables are cached in
``indice_dict`` (TRELLIS's ``replace()`` passes it on to the new tensor).
"""
import enum

import torch
import torch.nn as nn

from ultraedit.threed.voxels import neighbor_table


class ConvAlgo(enum.Enum):
    Native = 0
    MaskImplicitGemm = 1
    MaskSplitImplicitGemm = 2


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, grid=None, voxel_num=None, indice_dict=None,
                 benchmark=False, permanent_thrust_allocator=False, enable_timer=False, force_algo=None):
        self._features = features
        self.indices = indices
        self.spatial_shape = [int(s) for s in spatial_shape]
        self.batch_size = int(batch_size)
        self.grid = grid
        self.voxel_num = voxel_num
        self.indice_dict = {} if indice_dict is None else indice_dict
        self.benchmark = benchmark
        self.benchmark_record = {}
        self.thrust_allocator = None
        self._timer = None
        self.force_algo = force_algo
        self.int8_scale = None

    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, value):
        self._features = value

    def replace_feature(self, feature):
        return SparseConvTensor(feature, self.indices, self.spatial_shape, self.batch_size, self.grid, self.voxel_num,
                                self.indice_dict)

    def dense(self, channels_first=True):
        f = self._features.reshape(self._features.shape[0], -1)
        out = torch.zeros(self.batch_size, *self.spatial_shape, f.shape[1], dtype=f.dtype, device=f.device)
        idx = self.indices.long()
        out[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]] = f
        return out.permute(0, 4, 1, 2, 3).contiguous() if channels_first else out


class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True,
                 indice_key=None, algo=None, fp32_accum=None, name=None):
        super().__init__()
        k = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        assert dilation in (1, (1, 1, 1), [1, 1, 1]) and groups == 1
        self.in_channels, self.out_channels, self.k = in_channels, out_channels, k
        self.weight = nn.Parameter(torch.empty(out_channels, k, k, k, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.indice_key = indice_key
        nn.init.kaiming_uniform_(self.weight.view(out_channels, -1), a=5 ** 0.5)

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        f = x.features
        f2 = f.reshape(f.shape[0], -1)
        W = self.weight.reshape(self.out_channels, self.k ** 3, self.in_channels).to(f2.dtype)
        if self.k == 1:
            out = f2 @ W[:, 0].t()
        else:
            table = neighbor_table(x.indices, self.k, x.indice_dict)
            out = torch.zeros(f2.shape[0], self.out_channels, dtype=torch.float32, device=f2.device)
            fz = torch.cat([f2, torch.zeros(1, f2.shape[1], dtype=f2.dtype, device=f2.device)], 0)
            for j in range(self.k ** 3):
                nb = table[j]
                g = fz[torch.where(nb >= 0, nb, torch.full_like(nb, f2.shape[0]))]
                out += (g @ W[:, j].t()).float()
            out = out.to(f2.dtype)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return SparseConvTensor(out, x.indices, x.spatial_shape, x.batch_size, x.grid, x.voxel_num, x.indice_dict)


class SparseConv3d(SubMConv3d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True,
                 indice_key=None, algo=None, fp32_accum=None, name=None):
        s = stride if isinstance(stride, int) else max(stride)
        if s != 1 or (padding not in (0, None, (0, 0, 0))):
            raise NotImplementedError("spconv stand-in: only stride-1 submanifold convolution is implemented")
        super().__init__(in_channels, out_channels, kernel_size, bias=bias, indice_key=indice_key)


class SparseInverseConv3d(nn.Module):
    def __init__(self, *a, **kw):
        raise NotImplementedError("spconv stand-in: SparseInverseConv3d is not used by TRELLIS inference")
