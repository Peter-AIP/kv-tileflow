import os
import unittest

import torch

from native_cpu import kernel
from tileflow import Cache, Layer


class BackendValidation(unittest.TestCase):
    def test_unsupported_modes(self):
        for kwargs in (dict(mode="adaptive"), dict(tile=32), dict(mode="k2v4")):
            with self.assertRaises(ValueError):
                Cache(backend="native", **kwargs)
        x = torch.zeros(1, 3, 2, 32)
        with self.assertRaisesRegex(ValueError, "head dimension"):
            Layer("k4v2", 64, 32, 4, "native").append(x, x, x, 0.1)


class NativeAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            kernel()
        except (OSError, ValueError) as exc:
            if os.environ.get("TILEFLOW_REQUIRE_NATIVE"):
                raise
            raise unittest.SkipTest(str(exc)) from exc

    def setUp(self):
        torch.manual_seed(871)
        torch.set_num_threads(2)

    def compare(self, mode, prefix, recent, length, groups, steps):
        native = Layer(mode, 64, recent, prefix, "native")
        reference = Layer(mode, 64, recent, prefix)
        for n in [length]+[1]*steps:
            query = torch.randn(1, groups*2, n, 64)
            # As in a real attention projection, token precedes head in storage.
            k, v = torch.randn(2, 1, n, 2, 64).transpose(2, 3)
            for layer in (native, reference):
                layer.append(query, k, v, 0.125)
            q = query[:, :, -1:]
            expected = reference.attend(q, 0.125)
            actual = native.attend(q, 0.125)
            torch.testing.assert_close(actual, expected, atol=6e-6, rtol=2e-5)
            self.assertEqual(native.stats(), reference.stats())

    def test_rollover_and_empty_edges(self):
        self.compare("k4v2", 0, 0, 63, 1, 67)
        self.compare("k4v2", 4, 32, 1, 3, 102)

    def test_uneven_long_context(self):
        for mode in ("fp16", "k4v2"):
            self.compare(mode, 67, 32, 4129, 3, 2)

    def test_extreme_tile_mass(self):
        q = torch.full((1, 2, 128, 64), 16.0)
        k = torch.full((1, 1, 128, 64), -10.0)
        k[:, :, 64:] = 10
        v = torch.ones_like(k)
        v[:, :, :64] = -1
        layer = Layer("k4v2", 64, 0, 0, "native")
        layer.append(q, k, v, 0.125)
        torch.testing.assert_close(layer.attend(q[:, :, -1:], 0.125),
                                   torch.ones_like(q[:, :, -1:]))

    def test_bad_layout_rejected(self):
        layer = Layer("k4v2", 64, 0, 0, "native")
        x = torch.randn(1, 2, 64, 64)
        layer.append(x, x, x, 0.125)
        layer.tiles[0][0].data = torch.empty(0)
        with self.assertRaisesRegex(ValueError, "layout"):
            layer.attend(x[:, :, :1], 0.125)
