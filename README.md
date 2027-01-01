# KV TileFlow

**English** · [简体中文](README.zh-CN.md)

Run Llama on CPU with packed KV tensors. An optional AVX2 kernel reads 4-bit keys and 2-bit values directly during decoding.

**2.51× faster K4/V2 decoding than the PyTorch implementation in this repo** on a 4,096-token synthetic ledger. Median latency fell from 256.58 to 102.21 ms/token. On the same machine native FP16 took 126.34 ms/token. K4/V2 retained 22.53 MB of KV tensors versus 95.11 MB for FP16. This is a 4.22× cache compression ratio.

![Decode latency, resident KV and top-1 agreement on CPU](results/cpu.png)

### Try the AVX2 backend

Use a fresh Python 3.13 environment on x86-64 Windows or Linux with AVX2, F16C and FMA3. Save [this technical document](https://raw.githubusercontent.com/Peter-AIP/specsheet-cells/3dcc871cd1bb41751fd72dadbf1d09ea5a9de2b1/README.md) as `document.md` in the checkout or supply your own UTF-8 document. The first run downloads the pinned 135M model. The build uses Zig as a C compiler. No GPU required.

```sh
python -m pip install -r requirements.txt ziglang==0.14.1
python build_cpu.py
python run.py --backend native --file document.md --raw --tokens 16
python compare_cpu.py
python compare_cpu.py --file document.md --length 768 --steps 64
```

The native backend supports K4/V2 and FP16, 64-wide heads and 64-token tiles. It reads packed codes in eight-lane vectors, accumulates attention with an online softmax and leaves prefill unchanged. The other modes and tile sizes use the default PyTorch path. Pass `backend="native"` to `Cache` for Python use. Rebuild after updating the source.

[Raw ledger results](results/avx2.jsonl) · [Document results](results/avx2-document.jsonl) · [Kernel](decode.c) · [Report a reproduction](https://github.com/Peter-AIP/kv-tileflow/issues/new)

On the document, native K4/V2 took 63.99 versus 109.47 ms/token for PyTorch K4/V2 (1.71×). Both measurements use SmolLM2-135M-Instruct on Windows, Ryzen 7 7730U, four PyTorch threads and a single-threaded native attention loop. We reuse each mode’s prefill, warm up, alternate order and report the median of three forced-decode runs. Model loading and prefill are excluded. FP16 and K4/V2 use different precision for the cache only.

Native K4/V2 matched PyTorch K4/V2 on all 32 ledger and 64 document top choices, with small logit differences. Against PyTorch FP16 it matched 30/32 and 63/64 respectively. These small tests measure drift and decode latency, not answer accuracy, total RAM, or performance against other engines. Use the original [PyTorch chart](results/long.svg) for the five-mode comparison.

## Run a prompt

Use Python 3.13 in a fresh virtual environment. The first run downloads a pinned [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) checkpoint. This short example reduces the tile size so compression starts before the answer.

```sh
python -m pip install -r requirements.txt
python run.py --prompt "What is the capital of France? Answer in one word." --tokens 6 --recent 4 --tile 16
```

```text
The capital of France is Paris
{"mode": "k4v2", "cached_tokens": 47, "bytes": 541440, "codes": 138240, "metadata": 57600, "fp16": 345600, "tiles": 60, "k4": 60, "v4": 0}
```

Text goes to stdout and counters to stderr. The last sampled token has not been fed back into the cache. The tile count sums over layers. For longer text, use `--file prompt.txt` instead of `--prompt`. Supply `--model DIR` for a compatible local Llama safetensors checkpoint and tokenizer. Use `--raw` for plain completion without a chat template.

## Use it in Python

```python
from run import load, generate
from tileflow import Cache

model, tokenizer = load(None, threads=4)
cache = Cache(mode="adaptive", tile=64, recent=32, sink=4)
answer = generate(model, tokenizer, "Explain how grouped query attention works.", cache, 96)
print(answer)
print(cache.stats())
```

Use a fresh cache per request. This runner supports a single unpadded stream, greedy decoding, FP32 model weights and standard Llama attention with a head dimension divisible by four. It uses the Transformers attention interface and its own loop. It does not implement beam search, arbitrary masks, sliding windows, GPU kernels or the general Transformers generate API.

## Where the bytes go

- Keep the first 4 tokens and at least the most recent 32 in FP16 when the prompt is long enough. Seal older history in immutable 64-token tiles. The unfinished tail also stays in FP16. Short prompts can see no reduction.
- Quantize keys per channel across time and values per token across channels. Store affine scales and offsets in FP16 and pack codes into bytes. `k4v2` (default) gives keys four bits and values two. Try `k4v4` for lower error, `k2v4` for the opposite split, and `fp16` as the uncompressed cache control.
- `adaptive` compares the two mixed splits once per layer and tile using up to four already available queries. Both use the same byte budget. The score measures the error in the weighted sum and the shift in attention mass under the original tile normalizer. It is a local heuristic. It cannot see future queries.
- Decode groups up to eight matching tiles at a time. The key transform moves onto queries and value scales onto attention weights. PyTorch expands codes for the current group to FP32. Online softmax merges group maxima, exponential sums and weighted values without concatenating all decoded history. Probe scoring does reconstruct one candidate tile at a time. Prefill uses ordinary causal attention, chunked above 1,024 inputs.

For tile length T, head width D and one KV head, the packed tensor cost in bytes is `T × D × (Kbits + Vbits) / 8 + 4 × (T + D)`. Counters include scales, offsets and retained FP16 regions. They exclude model weights, allocator overhead, Python objects, temporary tensors and peak process memory.

## Reproduce and challenge the results

Save this [held-out document](https://raw.githubusercontent.com/Peter-AIP/specsheet-cells/3dcc871cd1bb41751fd72dadbf1d09ea5a9de2b1/README.md) as `document.md` (Specsheet Cells contributors, MIT). The benchmark can also read your own UTF-8 file. It needs enough text for the prefix, forced tokens and one target.

```sh
python -m unittest -v
python bench.py
python bench.py --length 4096 --steps 32 --cases ledger
python bench.py --file document.md --length 768 --steps 64 --repeat 2
python chart.py
```

[Long run](results/long.jsonl) · [Synthetic inputs](results/synthetic.jsonl) · [Held-out document](results/document.jsonl)

Windows, Ryzen 7 7730U, four threads, PyTorch 2.8.0 CPU, Transformers 4.57.3. The measured local model is the pinned checkpoint above. Each mode sees the same continuation. KL is mean forward KL from the FP16-cache distribution, agreement compares argmax tokens, and NLL uses the actual following token in nats. Prefill timing excludes loading. Decode timing includes tile sealing. Each synthetic condition ran once. The document uses median time across two repeats. Timing is machine-dependent. The chart reads the saved long run.

On the document, adaptive reduced KL from 0.010970 to 0.009894 against K4/V2. Both matched 63 of 64 top choices. Adaptive lost on the long ledger, so K4/V2 remains the default. The repetitive synthetic prompts and small checkpoint cannot establish downstream quality or speed on larger models. This is a CPU reference implementation.

## References and license

The asymmetric axes follow [KIVI](https://arxiv.org/abs/2402.02750). The streaming reduction uses [online softmax](https://arxiv.org/abs/1805.02867). Our implementation is independent. No weights or external datasets are bundled. [MIT](LICENSE) covers this code. Model weights are Apache-2.0. See the pinned model card for details.
