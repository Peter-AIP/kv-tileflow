"""Checked CPU bridge for contiguous immutable tiles produced by Layer."""
import ctypes as ct
import sys
from functools import lru_cache
from pathlib import Path

import torch


class Tile(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("key", "value", "ks", "kb", "vs", "vb")]


@lru_cache(maxsize=1)
def kernel():
    import numpy as np
    features = np._core._multiarray_umath.__cpu_features__
    if not all(features.get(f) for f in ("AVX2", "F16C", "FMA3")):
        raise ValueError("native requires AVX2, F16C and FMA3")
    ext = ".dll" if sys.platform == "win32" else ".so"
    path = Path(__file__).resolve().parent / "build" / ("kv_decode" + ext)
    if not path.is_file():
        raise ValueError("run python build_cpu.py before selecting native")
    fn = ct.CDLL(str(path)).decode64
    ptr, num = ct.c_void_p, ct.c_int
    fn.argtypes = [ptr, ptr, num, num, ct.c_float, ct.POINTER(Tile), num,
                   ptr, ptr, num, ptr, ptr, num]
    fn.restype = None
    return fn


def address(t, shape, dtype=torch.float16):
    if (t.device.type != "cpu" or tuple(t.shape) != shape or t.dtype != dtype
            or not t.is_contiguous()):
        raise ValueError("unexpected native tensor layout")
    return t.data_ptr()


class Decoder:
    def __init__(self, heads):
        self.fn = kernel()
        self.heads = heads
        self.refs = []
        self.tiles = (Tile * 0)()

    def sync(self, layer):
        # Retain ownership alongside the descriptor table across decoding steps.
        h = self.heads
        if len(layer.tiles) == len(self.refs):
            return
        new = []
        for k, v in layer.tiles[len(self.refs):]:
            new.append(Tile(address(k.data, (1,h,64,32), torch.uint8),
                            address(v.data, (1,h,64,16), torch.uint8),
                            address(k.scale, (1,h,1,64)), address(k.bias, (1,h,1,64)),
                            address(v.scale, (1,h,64,1)), address(v.bias, (1,h,64,1))))
        self.tiles = (Tile * len(layer.tiles))(*self.tiles, *new)
        self.refs.extend(layer.tiles[len(self.refs):])

    def __call__(self, layer, query, scale):
        h = self.heads
        q = query.float().contiguous()
        heads = q.size(1)
        if heads % h or max(heads, layer.length) > 1048576 or h*layer.length > 16777216:
            raise ValueError("unsupported native attention dimensions")
        self.sync(layer)
        out = torch.empty_like(q)
        arrays = [x.contiguous() for pair in (layer.prefix, layer.tail) for x in pair]
        args = []
        for k, v in (arrays[:2], arrays[2:]):
            shape = (1, h, k.size(2), 64)
            args.extend((address(k, shape), address(v, shape), k.size(2)))
        self.fn(address(q, (1, heads, 1, 64), torch.float32), out.data_ptr(),
                heads, heads//h, scale, self.tiles, len(self.tiles), *args)
        return out.to(query.dtype)
