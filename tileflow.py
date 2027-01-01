"""Single-stream causal GQA with immutable, packed history tiles."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

MODES = ("fp16", "k4v4", "k4v2", "k2v4", "adaptive")


@dataclass
class Packed:
    data: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor
    bits: int

    @classmethod
    def make(cls, x, bits, axis):
        if bits not in (2, 4) or x.shape[-1] % 4:
            raise ValueError("use 2 or 4 bits and a head dimension divisible by four")
        x = x.float()
        low, high = torch.aminmax(x, dim=axis, keepdim=True)
        levels = (1 << bits) - 1
        scale = (high - low) / levels
        codes = ((x - low) / scale.clamp_min(1e-12)).round().clamp_(0, levels).byte()
        stride = 8 // bits
        data = codes[..., ::stride].contiguous()
        for i in range(1, stride):
            data.bitwise_or_(codes[..., i::stride] << (i * bits))
        return cls(data, scale.half(), low.half(), bits)

    def codes(self):
        mask = (1 << self.bits) - 1
        parts = [(self.data >> i) & mask for i in range(0, 8, self.bits)]
        return torch.stack(parts, dim=-1).flatten(-2).float()

    def unpack(self):
        return self.codes() * self.scale.float() + self.bias.float()


def grouped(q, heads):
    return q.float().reshape(1, heads, -1, q.size(-1))


def probe(q, k, scale):
    return grouped(q, k.size(1)) @ k.float().transpose(-1, -2) * scale


def seal(k, v, q, scale, mode):
    if mode != "adaptive":
        return Packed.make(k, int(mode[1]), -2), Packed.make(v, int(mode[3]), -1)
    logits = probe(q, k, scale)
    normalizer = logits.logsumexp(-1, keepdim=True)
    ref = (logits - normalizer).exp() @ v.float()
    best, loss = None, None
    for candidate in ("k4v2", "k2v4"):
        pair = seal(k, v, q, scale, candidate)
        # Renormalizing each candidate independently hides shifts in a tile's
        # contribution relative to the rest of the sequence.
        shifted = probe(q, pair[0].unpack(), scale) - normalizer
        weights = shifted.clamp_max(30).exp()
        pred = weights @ pair[1].unpack()
        output_error = (ref - pred).square().mean()
        mass_error = (weights.sum(-1) - 1).square().mean()
        mse = (output_error + mass_error * v.float().square().mean()).item()
        if best is None or mse < loss:
            best, loss = pair, mse
    return best


class Layer:
    def __init__(self, mode, tile, recent, sink, backend="torch"):
        self.backend = backend
        self.decoder = None
        self.mode, self.tile, self.recent, self.sink = mode, tile, recent, sink
        self.tiles = []
        self.prefix = self.tail = None
        self.length = 0

    def append(self, q, k, v, scale):
        if q.size(0) != 1 or k.shape != v.shape or q.size(1) % k.size(1):
            raise ValueError("expected one stream with matching K/V and grouped heads")
        first = not self.length
        if first and self.backend == "native":
            from native_cpu import Decoder
            if k.size(-1) != 64:
                raise ValueError("native requires a head dimension of 64")
            self.decoder = Decoder(k.size(1))
        if not first and q.size(2) != 1:
            raise ValueError("after prefill, submit one token at a time")
        self.length += k.size(2)
        if first:
            self.prefix = tuple(x[:, :, :self.sink].half().clone() for x in (k, v))
            k, v = k[:, :, self.sink:], v[:, :, self.sink:]
        elif self.prefix[0].size(2) < self.sink:
            self.prefix = tuple(torch.cat((a, b.half()), 2) for a, b in zip(self.prefix, (k, v)))
            return
        k, v = k.half(), v.half()
        if self.tail is not None:
            k, v = (torch.cat((a, b), 2) for a, b in zip(self.tail, (k, v)))
        if self.mode != "fp16":
            while k.size(2) >= self.tile + self.recent:
                end = self.tile
                # Only use queries at or after this tile's final position.
                count = min(4, q.size(2), k.size(2) - end + 1)
                self.tiles.append(seal(k[:, :, :end], v[:, :, :end],
                                       q[:, :, -count:], scale, self.mode))
                k, v = k[:, :, end:], v[:, :, end:]
        # A view would pin every old projection in the prefill allocation.
        self.tail = (k.clone(), v.clone())

    def blocks(self):
        if self.prefix[0].size(2):
            yield self.prefix
        yield from self.tiles
        if self.tail[0].size(2):
            yield self.tail

    def batches(self):
        # Tile order does not affect a one-token causal query. Group matching
        # layouts to amortize CPU dispatch while bounding the scratch space.
        groups = {}
        for key, value in self.blocks():
            if not isinstance(key, Packed):
                yield key, value
                continue
            group = groups.setdefault((key.bits, value.bits), [])
            group.append((key, value))
            if len(group) == 8:
                yield stack_tiles(group)
                group.clear()
        for group in groups.values():
            if group:
                yield stack_tiles(group)

    def attend(self, query, scale):
        if query.size(2) != 1:
            raise ValueError("decode requires one query")
        if self.decoder is not None:
            return self.decoder(self, query, scale)
        q = grouped(query, self.prefix[0].size(1))
        peak, total, numerator = None, None, None
        for key, value in self.batches():
            packed = isinstance(key, Packed)
            if packed:
                # Move the per-channel K affine transform onto the query.
                logits = (q * key.scale.float()) @ key.codes().transpose(-1, -2)
                logits += (q * key.bias.float()).sum(-1, keepdim=True)
                logits = logits.permute(1, 2, 0, 3).reshape(*q.shape[:-1], -1)
            else:
                logits = q @ key.float().transpose(-1, -2)
            logits *= scale
            maximum = logits.amax(-1, keepdim=True)
            if peak is not None:
                maximum = torch.maximum(peak, maximum)
            weights = (logits - maximum).exp()
            mass = weights.sum(-1, keepdim=True)
            if packed:
                # Move per-token V scales onto weights and add the shared bias.
                w = weights.view(*weights.shape[1:3], -1, self.tile).permute(2, 0, 1, 3)
                part = (w * value.scale.float().transpose(-1, -2)) @ value.codes()
                part += w @ value.bias.float()
                part = part.sum(0, keepdim=True)
            else:
                part = weights @ value.float()
            if peak is not None:
                adjust = (peak - maximum).exp()
                part += numerator * adjust
                mass += total * adjust
            peak, total, numerator = maximum, mass, part
        return (numerator / total).reshape_as(query).to(query.dtype)

    def stats(self):
        payload = metadata = residual = k4 = v4 = 0
        for k, v in self.blocks():
            if isinstance(k, Packed):
                payload += k.data.nbytes + v.data.nbytes
                metadata += sum(a.scale.nbytes + a.bias.nbytes for a in (k, v))
                k4 += int(k.bits == 4)
                v4 += int(v.bits == 4)
            else:
                residual += k.nbytes + v.nbytes
        return dict(bytes=payload+metadata+residual, codes=payload, metadata=metadata,
                    fp16=residual, tiles=len(self.tiles), k4=k4, v4=v4)


def stack_tiles(group):
    if len(group) == 1:
        return group[0]
    return tuple(Packed(torch.cat([x.data for x in items]),
                        torch.cat([x.scale for x in items]),
                        torch.cat([x.bias for x in items]), items[0].bits)
                 for items in zip(*group))


class Cache:
    def __init__(self, mode="k4v2", tile=64, recent=32, sink=4, backend="torch"):
        if mode not in MODES or tile < 1 or min(recent, sink) < 0:
            raise ValueError("invalid cache configuration")
        if backend not in ("torch", "native"):
            raise ValueError("unknown backend")
        if backend == "native" and (mode not in ("k4v2", "fp16") or tile != 64):
            raise ValueError("native requires k4v2 or fp16 and tile size 64")
        self.config = (mode, tile, recent, sink, backend)
        self.layers = {}

    def get_seq_length(self, layer_idx=0):
        return self.layers[layer_idx].length if layer_idx in self.layers else 0

    def update(self, k, v, layer_idx, cache_kwargs=None):
        # Transformers calls update before passing Q into the attention backend.
        layer = self.layers.setdefault(layer_idx, Layer(*self.config))
        return layer, (k, v)

    def stats(self):
        rows = [layer.stats() for layer in self.layers.values()]
        return {k: sum(row[k] for row in rows) for k in rows[0]} if rows else {}


def attention(module, query, key, value, attention_mask, scaling, **kwargs):
    if not isinstance(key, Layer) or attention_mask is not None or module.training:
        raise ValueError("use the TileFlow runner in eval mode without padding")
    layer, (k, v) = key, value
    first = layer.length == 0
    layer.append(query, k, v, scaling)
    if first and query.size(2) > 1024:
        # CPU GQA can materialize the entire square score matrix. Bound its
        # query dimension and use absolute positions for non-square blocks.
        out = torch.empty_like(query)
        positions = torch.arange(query.size(2), device=query.device)
        for start in range(0, query.size(2), 256):
            stop = min(start + 256, query.size(2))
            mask = positions[start:stop, None] >= positions[None, :stop]
            out[:, :, start:stop] = F.scaled_dot_product_attention(
                query[:, :, start:stop], k[:, :, :stop], v[:, :, :stop],
                attn_mask=mask, enable_gqa=True, scale=scaling)
    elif first:
        out = F.scaled_dot_product_attention(query, k, v, is_causal=True,
                                             enable_gqa=True, scale=scaling)
    else:
        out = layer.attend(query, scaling)
    return out.transpose(1, 2).contiguous(), None
