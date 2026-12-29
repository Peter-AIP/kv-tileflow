"""Regenerate the long-context scorecard using only the checked-in JSONL."""
import json
from pathlib import Path

folder = Path(__file__).parent / "results"
header, *rows = map(json.loads, (folder / "long.jsonl").read_text().splitlines())
base = rows[0]["bytes"]
parts = [f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 386" width="960" height="386">
<title>KV memory, next-token agreement and CPU decode time</title>
<rect width="960" height="386" rx="15" fill="#101c30"/>
<g font-family="Arial, sans-serif" fill="#f1f6ff">
<text x="32" y="44" font-size="23" font-weight="bold">KV TileFlow   /   SmolLM2-135M-Instruct</text>
<text x="32" y="72" font-size="16" fill="#b4c8df">{header['length']:,} input + {header['steps']} forced tokens   ·   synthetic ledger   ·   CPU, {header['threads']} threads</text>"""]
for x, label in [(32, "CACHE"), (170, "RESIDENT KV TENSORS"), (630, "TOP-1 MATCH"), (790, "MS / TOKEN")]:
    parts.append(f'<text x="{x}" y="113" font-size="14" fill="#b4c8df">{label}</text>')
for i, r in enumerate(rows):
    y = 151 + i*43
    color = "#95a9c8" if not i else "#51d5be" if i == 2 else "#78bafa"
    width = 318*r["bytes"]/base
    assert r["bytes"] == sum(r[k] for k in ("metadata", "codes", "fp16"))
    parts.append(f'<rect x="170" y="{y-15}" width="{width:.2f}" height="17" rx="4" fill="{color}"/>')
    values = [r["mode"].upper(), f'{r["bytes"]/1e6:.2f} MB',
              f'{round(header["steps"]*r["agreement"])}/{header["steps"]}', f'{r["ms_token"]:.1f}']
    for x, text in zip((32, 505, 630, 790), values):
        parts.append(f'<text x="{x}" y="{y}" font-size="17" fill="{color}">{text}</text>')
parts.append('<text x="32" y="363" font-size="15" fill="#b4c8df">Lower memory, slower decode. Excludes weights and temporary buffers. One run per mode.</text></g></svg>')
(folder / "long.svg").write_text("\n".join(parts)+"\n", encoding="utf8")
