"""Run one unpadded Llama stream on CPU."""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

from tileflow import MODES, Cache, attention

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


def load(path, threads):
    torch.set_num_threads(threads)
    AttentionInterface.register("tileflow", attention)
    source = path or MODEL
    opts = {"local_files_only": True} if path else {"revision": REVISION}
    model = AutoModelForCausalLM.from_pretrained(
        source, attn_implementation="tileflow", dtype=torch.float32,
        use_safetensors=True, trust_remote_code=False, **opts).eval()
    if (model.config.model_type != "llama" or model.config.head_dim % 4
            or model.config.pretraining_tp != 1):
        raise ValueError("expected a standard Llama with head dimension divisible by four")
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, **opts)
    return model, tokenizer


@torch.inference_mode()
def step(model, cache, ids):
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError("supply a nonempty single sequence")
    if cache.get_seq_length() + ids.shape[1] > model.config.max_position_embeddings:
        raise ValueError("context limit exceeded")
    return model(input_ids=ids, past_key_values=cache, use_cache=True,
                 logits_to_keep=1).logits[0, -1].float().clone()


def generate(model, tokenizer, prompt, cache, count, raw=False):
    if not prompt.strip() or count <= 0:
        raise ValueError("provide a prompt and positive token count")
    if raw:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
    else:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                            add_generation_prompt=True, return_tensors="pt")
    if ids.size(1) + count > model.config.max_position_embeddings:
        raise ValueError("prompt plus requested tokens exceed model context")
    output = []
    for _ in range(count):
        token = step(model, cache, ids).argmax().item()
        if token == tokenizer.eos_token_id:
            break
        output.append(token)
        ids = torch.tensor([[token]])
    return tokenizer.decode(output, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--file", type=Path, help="UTF-8 prompt file")
    parser.add_argument("--raw", action="store_true", help="plain completion without chat template")
    parser.add_argument("--model", help="local Llama model directory")
    parser.add_argument("--mode", choices=MODES, default="k4v2")
    parser.add_argument("--backend", choices=("torch", "native"), default="torch")
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument("--recent", type=int, default=32)
    parser.add_argument("--sink", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    try:
        cache = Cache(args.mode, args.tile, args.recent, args.sink, args.backend)
        prompt = args.file.read_text(encoding="utf-8") if args.file else args.prompt
        model, tokenizer = load(args.model, args.threads)
        print(generate(model, tokenizer, prompt, cache, args.tokens, args.raw))
        print(json.dumps(dict(mode=args.mode, cached_tokens=cache.get_seq_length(),
                              **cache.stats())), file=sys.stderr)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
