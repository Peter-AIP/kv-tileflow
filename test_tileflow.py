import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import AttentionInterface, LlamaConfig, LlamaForCausalLM

from run import step
from tileflow import MODES, Cache, Layer, Packed, attention

torch.set_num_threads(2)


def dense(layer, q):
    blocks = list(layer.blocks())
    k, v = [torch.cat([x.unpack() if isinstance(x, Packed) else x.float()
                       for x in tensors], 2) for tensors in zip(*blocks)]
    return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


class TileTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)

    def test_code_order_and_constant_groups(self):
        for bits in (2, 4):
            values = torch.arange(2**bits).view(1, 1, 1, -1).float()
            compressed = Packed.make(values, bits, -1)
            torch.testing.assert_close(compressed.unpack(), values)
            self.assertEqual(compressed.data.numel(), values.numel()*bits//8)
            for dim in (-1, -2):
                x = torch.full((1, 2, 13, 64), -2.5)
                torch.testing.assert_close(Packed.make(x, bits, dim).unpack(), x)

    def test_attention_matches_materialized_oracle(self):
        for mode in MODES:
            layer = Layer(mode, 8, 3, 2)
            for n in (150, 1, 1, 1, 1, 1):
                q = torch.randn(1, 6, n, 16)
                k, v = torch.randn(2, 1, 2, n, 16)
                layer.append(q, k, v, 0.25)
                last = q[:, :, -1:]
                ref = dense(layer, last)
                with patch.object(Packed, "unpack", side_effect=AssertionError):
                    actual = layer.attend(last, 0.25)
                torch.testing.assert_close(actual, ref, atol=3e-6, rtol=1e-5)

    def test_unequal_tile_mass(self):
        q = torch.full((1, 2, 33, 8), 20.0)
        k = torch.full((1, 1, 33, 8), -4.0)
        k[:, :, -5:] = 4
        v = torch.randn_like(k)
        layer = Layer("k4v2", 4, 0, 0)
        layer.append(q, k, v, 8**-0.5)
        torch.testing.assert_close(layer.attend(q[:, :, -1:], 8**-0.5),
                                   dense(layer, q[:, :, -1:]), atol=2e-5, rtol=1e-4)

    def test_storage_is_owned_and_counted(self):
        for mode in MODES:
            layer = Layer(mode, 16, 4, 2)
            x = torch.randn(1, 2, 71, 32)
            layer.append(x, x, x, 32**-0.5)
            tensors = []
            for pair in layer.blocks():
                for x in pair:
                    tensors.extend([x.data, x.scale, x.bias] if isinstance(x, Packed) else [x])
            stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
            stats = layer.stats()
            self.assertEqual(sum(stores.values()), stats["bytes"])
            if mode in ("adaptive", "k4v2", "k2v4"):
                self.assertEqual(stats["codes"], 64*2*32*6//8)
                self.assertEqual(stats["metadata"], 4*2*(16+32)*4)
                self.assertEqual(stats["fp16"], 7*2*32*4)

    def test_short_prefill_and_rollover(self):
        layer = Layer("adaptive", 4, 1, 3)
        for length in range(1, 14):
            x = torch.randn(1, 2, 1, 8)
            layer.append(x, x, x, 8**-0.5)
            self.assertEqual(len(layer.tiles), max(0, (length-4)//4))
            torch.testing.assert_close(layer.attend(x, 8**-0.5), dense(layer, x))

    def test_chunked_prefill_is_causal(self):
        q = torch.randn(1, 2, 1027, 8)
        k, v = torch.randn(2, 1, 1, 1027, 8)
        result, _ = attention(SimpleNamespace(training=False), q, Layer("k4v4", 32, 4, 2),
                              (k, v), None, 8**-0.5)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.testing.assert_close(result.transpose(1, 2), ref, atol=1e-5, rtol=1e-5)

    def test_reject_unsupported_inputs(self):
        for bad in (dict(mode="fake"), dict(tile=0), dict(recent=-1)):
            with self.assertRaises(ValueError):
                Cache(**bad)
        layer = Layer("k4v2", 4, 1, 0)
        x = torch.ones(1, 2, 2, 8)
        layer.append(x, x, x, 0.1)
        with self.assertRaises(ValueError):
            layer.append(x, x, x, 0.1)

    def test_llama_gqa_matches_standard_forward(self):
        AttentionInterface.register("tileflow", attention)
        config = LlamaConfig(vocab_size=128, num_hidden_layers=2, hidden_size=64,
                             intermediate_size=80, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=128)
        model = LlamaForCausalLM(config).eval()
        tokens = torch.randint(0, 128, (1, 41))
        with torch.inference_mode():
            expected = model(tokens, use_cache=False).logits
        model.config._attn_implementation = "tileflow"
        for mode in MODES:
            cache = Cache(mode, 8, 0, 0)
            start = step(model, cache, tokens[:, :-1])
            torch.testing.assert_close(start, expected[0, -2], atol=1e-5, rtol=1e-4)
            nxt = step(model, cache, tokens[:, -1:])
            self.assertEqual(cache.get_seq_length(), 41)
            self.assertTrue(nxt.isfinite().all())
            if mode == "fp16":
                torch.testing.assert_close(nxt, expected[0, -1], atol=2e-4, rtol=2e-4)
