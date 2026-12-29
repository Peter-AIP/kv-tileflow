"""Compare on identical teacher-forced continuations without a network dataset."""
import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import transformers

from run import MODEL, REVISION, load, step
from tileflow import Cache, MODES


def workload(case, i):
    if case == "ledger":
        return (f"Shipment {i} left gate {i%7} for depot {(31*i)%101}. "
                f"The clerk logged {i%17+4} crates and assigned route {i%9}.\n")
    if case == "code":
        return (f"def cost_{i}(n, rate):\n    if n < {i%17}:\n        return 0\n"
                f"    return n * rate + {i%23}\n\n")
    return (f"第{i}次观测在海拔{300+i*13}米的山谷完成。"
            f"当天气温为{i%19}度，研究人员记录了{i%12}种鸟类。\n")


def trial(model, tokens, length, mode, tile, recent):
    cache = Cache(mode, tile, recent)
    start = perf_counter()
    step(model, cache, tokens[:, :length])
    prefill = perf_counter() - start
    start = perf_counter()
    logits = [step(model, cache, tokens[:, j:j+1])
              for j in range(length, tokens.size(1)-1)]
    ms = (perf_counter() - start) * 1000 / len(logits)
    return torch.stack(logits).log_softmax(-1), cache.stats(), prefill, ms


def compare(model, tokens, length, tile, recent, repeat):
    baseline = None
    for mode in MODES:
        timings = []
        for _ in range(repeat):
            logp, stats, pre, latency = trial(model, tokens, length, mode, tile, recent)
            timings.append((pre, latency))
        if baseline is None:
            baseline = logp
            size = stats["bytes"]
        target = tokens[0, length+1:]
        yield dict(mode=mode, **stats, ratio=round(size/stats["bytes"], 3),
                   kl=round((baseline.exp()*(baseline-logp)).sum(-1).mean().item(), 6),
                   agreement=round((baseline.argmax(-1)==logp.argmax(-1)).float().mean().item(), 5),
                   nll=round(-logp.gather(1, target[:, None]).mean().item(), 5),
                   prefill_s=round(median(row[0] for row in timings), 4),
                   ms_token=round(median(row[1] for row in timings), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--file", type=Path, help="replace synthetic inputs with a UTF-8 document")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument("--recent", type=int, default=32)
    parser.add_argument("--cases", nargs="+", choices=["ledger", "code", "zh"],
                        default=["ledger", "code", "zh"])
    args = parser.parse_args()
    if min(args.length, args.steps, args.repeat, args.tile, args.threads) <= 0 or args.recent < 0:
        parser.error("invalid benchmark dimensions")
    model, tokenizer = load(args.model, args.threads)
    n = args.length + args.steps + 1
    if n > model.config.max_position_embeddings:
        parser.error("context too long")
    cases = ["document"] if args.file else args.cases
    print(json.dumps(dict(model="local" if args.model else MODEL, cases=cases,
                          revision=None if args.model else REVISION,
                          platform=platform.system(), torch=torch.__version__,
                          transformers=transformers.__version__,
                          **{k:v for k,v in vars(args).items()
                             if k not in ("model", "file", "cases")})), flush=True)
    for case in cases:
        text = (args.file.read_text(encoding="utf-8") if args.file else
                "".join(workload(case, i) for i in range(n//8+2)))
        ids = tokenizer(text, return_tensors="pt", verbose=False).input_ids[:, :n]
        if ids.size(1) != n:
            raise ValueError("insufficient tokens")
        step(model, Cache(), ids[:, :32])
        for row in compare(model, ids, args.length, args.tile, args.recent, args.repeat):
            print(json.dumps(dict(case=case, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
