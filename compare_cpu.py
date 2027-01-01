"""Paired decode-only benchmark with identical prefills and forced tokens."""
import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from bench import workload
from run import load, step
from tileflow import Cache


def fork(src, backend):
    cache = Cache(*src.config[:4], backend=backend)
    for i, layer in src.layers.items():
        # Append replaces the tail, and sealed tensors are immutable.
        dest = copy.copy(layer)
        dest.tiles = layer.tiles.copy()
        dest.backend = backend
        dest.decoder = None
        if backend == "native":
            from native_cpu import Decoder
            dest.decoder = Decoder(layer.prefix[0].size(1))
        cache.layers[i] = dest
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.length, args.steps, args.repeat, args.threads) < 1:
        parser.error("all dimensions must be positive")
    model, tokenizer = load(args.model, args.threads)
    n = args.length + args.steps
    if n > model.config.max_position_embeddings:
        parser.error("context too long")
    text = (args.file.read_text(encoding="utf-8") if args.file else
            "".join(workload("ledger", i) for i in range(n//8+2)))
    ids = tokenizer(text, return_tensors="pt", verbose=False).input_ids[:, :n]
    if ids.size(1) != n:
        parser.error("insufficient tokens")
    src = {}
    for mode in ("fp16", "k4v2"):
        src[mode] = Cache(mode)
        step(model, src[mode], ids[:, :args.length])
    keys = [("fp16", "torch"), ("k4v2", "native"), ("k4v2", "torch"), ("fp16", "native")]
    timings = {k: [] for k in keys}
    outputs, sizes = {}, {}
    for key in keys:
        step(model, fork(src[key[0]], key[1]), ids[:, args.length:args.length+1])
    for run in range(args.repeat):
        for mode, backend in (keys if run % 2 == 0 else reversed(keys)):
            cache = fork(src[mode], backend)
            start = time.perf_counter()
            scores = [step(model, cache, ids[:, j:j+1]) for j in range(args.length, n)]
            elapsed = (time.perf_counter()-start)*1000/args.steps
            timings[mode, backend].append(round(elapsed, 3))
            outputs[mode, backend] = torch.stack(scores)
            sizes[mode, backend] = cache.stats()["bytes"]
            print(mode, backend, round(elapsed, 3), file=sys.stderr, flush=True)
    baseline = outputs["fp16", "torch"].argmax(-1)
    for mode, backend in keys:
        key = mode, backend
        y = outputs[key]
        ref = outputs[mode, "torch"]
        assert sizes[key] == sizes[mode, "torch"]
        print(json.dumps(dict(mode=mode, backend=backend, length=args.length,
                              steps=args.steps, threads=args.threads, bytes=sizes[key],
                              input="file" if args.file else "ledger",
                              runs_ms=timings[key], median_ms=statistics.median(timings[key]),
                              fp16_matches=int((y.argmax(-1)==baseline).sum()),
                              same_mode_matches=int((y.argmax(-1)==ref.argmax(-1)).sum()),
                              max_logit_delta=(y-ref).abs().max().item()), allow_nan=False))


if __name__ == "__main__":
    main()
