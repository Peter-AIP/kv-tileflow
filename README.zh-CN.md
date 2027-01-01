# KV TileFlow

[English](README.md) · **简体中文**

在 CPU 上用压缩 KV 缓存运行 Llama。可选的 AVX2 内核在解码时直接读取 4 位 Key 和 2 位 Value。

**在 4,096 token 的合成物流记录上，K4/V2 解码速度达到本仓库 PyTorch 实现的 2.51 倍。** 每 token 中位耗时从 256.58 降至 102.21 毫秒。同机原生 FP16 耗时为 126.34 毫秒。K4/V2 驻留缓存张量占 22.53 MB，FP16 占 95.11 MB，压缩比 4.22×。

![CPU 解码耗时、缓存张量和首选 token 一致率](results/cpu.png)

### 试用 AVX2 后端

在支持 AVX2、F16C 和 FMA3 的 x86-64 Windows 或 Linux 上准备干净的 Python 3.13 环境。将[测试用技术文档](https://raw.githubusercontent.com/Peter-AIP/specsheet-cells/3dcc871cd1bb41751fd72dadbf1d09ea5a9de2b1/README.md)保存为仓库目录下的 `document.md`，也可换成自己的 UTF-8 文件。首次运行下载固定版本的 135M 模型。编译时使用 Zig 的 C 编译器，无需 GPU。

```sh
python -m pip install -r requirements.txt ziglang==0.14.1
python build_cpu.py
python run.py --backend native --file document.md --raw --tokens 16
python compare_cpu.py
python compare_cpu.py --file document.md --length 768 --steps 64
```

原生后端支持 K4/V2 与 FP16，要求注意力头维度和块长均为 64。内核每次用向量指令处理 8 个编码，通过在线 softmax 累积注意力结果，预填充流程保持不变。其他量化模式和块长请使用默认的 PyTorch 后端。Python 中可向 `Cache` 传入 `backend="native"`。更新源码后请重新编译。

[长输入原始结果](results/avx2.jsonl) · [独立文档结果](results/avx2-document.jsonl) · [内核代码](decode.c) · [反馈复测结果](https://github.com/Peter-AIP/kv-tileflow/issues/new)

独立文档中，原生 K4/V2 每 token 耗时 63.99 毫秒，PyTorch K4/V2 为 109.47 毫秒，速度比为 1.71×。两次实验均在 Windows、Ryzen 7 7730U 上运行 SmolLM2-135M-Instruct，PyTorch 使用 4 线程，原生注意力循环为单线程。各模式复用自己的预填充结果，预热后交替调整执行顺序，取三轮固定输入解码的中位数。计时不含加载和预填充。FP16 和 K4/V2 的精度差异仅涉及缓存。

原生 K4/V2 与 PyTorch K4/V2 在物流记录的 32 个位置和独立文档的 64 个位置上首选 token 全部一致，logits 有微小差异。与 PyTorch FP16 比较，一致数分别为 30/32 和 63/64。样本仅能说明输出偏差与解码延迟，不能代表回答准确率、整机内存或与其他引擎的速度差。五种模式的对照见[原 PyTorch 图表](results/long.svg)。

## 直接生成

请在干净的 Python 3.13 虚拟环境中运行。首次使用会下载固定版本的 [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)。示例特意缩短了块长，让短提示词也能触发压缩。

```sh
python -m pip install -r requirements.txt
python run.py --prompt "What is the capital of France? Answer in one word." --tokens 6 --recent 4 --tile 16
```

```text
The capital of France is Paris
{"mode": "k4v2", "cached_tokens": 47, "bytes": 541440, "codes": 138240, "metadata": 57600, "fp16": 345600, "tiles": 60, "k4": 60, "v4": 0}
```

文本写入标准输出，统计信息写入标准错误。最后生成的 token 尚未送回缓存。块数按所有层合计。长文本可将 `--prompt` 换成 `--file prompt.txt`。用 `--model DIR` 指定本地兼容的 Llama safetensors 权重和分词器目录。使用 `--raw` 可跳过聊天模板，直接续写。

## 在 Python 中调用

```python
from run import load, generate
from tileflow import Cache

model, tokenizer = load(None, threads=4)
cache = Cache(mode="adaptive", tile=64, recent=32, sink=4)
answer = generate(model, tokenizer, "Explain how grouped query attention works.", cache, 96)
print(answer)
print(cache.stats())
```

每个请求使用新缓存。当前支持单条无填充输入、贪心解码、FP32 模型权重和标准 Llama 注意力，注意力头维度须为 4 的倍数。工具通过 Transformers 注意力接口接入自有解码循环。暂不支持束搜索、任意掩码、滑动窗口、GPU 内核或通用的 Transformers generate 接口。

## 缓存如何分配

- 序列足够长时，开头 4 个 token 和最近至少 32 个 token 保留 FP16。中间历史按 64 个 token 封成不可变块。末尾不足一块的部分仍为 FP16。短提示词可能没有压缩收益。
- Key 沿时间轴逐通道量化，Value 沿通道轴逐 token 量化。缩放和偏移参数用 FP16 保存，量化编码按位打包。默认的 `k4v2` 给 Key 分配 4 位，给 Value 分配 2 位。可用 `k4v4` 降低误差、`k2v4` 交换位数、`fp16` 作为未压缩缓存对照。
- `adaptive` 在每层封块时，用最多 4 个已知查询比较两种等容量的混合精度方案。评分同时检查加权和误差，以及使用原始块的归一化因子时注意力总权重的偏移。这种局部判断看不到未来的查询。
- 解码时每组处理最多 8 个同格式块。将 Key 的仿射变换移到查询侧，将 Value 的缩放移到注意力权重侧。PyTorch 会把当前组的编码展开成 FP32。在线 softmax 合并各组的最大值、指数和与加权值，无需拼接全部解码历史。自适应评分时仍会逐块还原候选。预填充使用常规因果注意力，超过 1,024 个输入时分块计算。

对于单个 KV 头，块长为 T，头维度为 D，每块张量字节数为 `T × D × (K 位数 + V 位数) / 8 + 4 × (T + D)`。统计包含缩放、偏移和保留的 FP16 部分，不含模型权重、分配器开销、Python 对象、临时张量和进程峰值内存。

## 复现与验证

将这份[独立测试文档](https://raw.githubusercontent.com/Peter-AIP/specsheet-cells/3dcc871cd1bb41751fd72dadbf1d09ea5a9de2b1/README.md)保存为 `document.md`（Specsheet Cells 贡献者，MIT 许可）。也可换成自己的 UTF-8 文本，长度至少覆盖输入前缀、指定的后续 token 和下一个目标 token。

```sh
python -m unittest -v
python bench.py
python bench.py --length 4096 --steps 32 --cases ledger
python bench.py --file document.md --length 768 --steps 64 --repeat 2
python chart.py
```

[长输入原始结果](results/long.jsonl) · [合成输入](results/synthetic.jsonl) · [独立文档](results/document.jsonl)

测试环境为 Windows、Ryzen 7 7730U、4 线程、PyTorch 2.8.0 CPU、Transformers 4.57.3。本地模型与上方固定版本一致。每种策略接收完全相同的后续 token。KL 是以 FP16 缓存分布为参照的平均正向 KL 散度，agreement 表示首选 token 一致率，NLL 为实际下一 token 的负对数似然，单位为 nat。预填充耗时不含加载，解码耗时包含封块。合成条件各运行一次，文档计时取两次运行的中位数。耗时随硬件变化。图表读取已保存的长输入结果。

在独立文档上，相对 K4/V2，自适应将 KL 从 0.010970 降到 0.009894，两者均有 63/64 个位置首选一致。但在长物流记录上自适应误差更大，因此保留 K4/V2 为默认方案。合成文本重复度高，模型较小，无法据此推断大模型下游质量和速度。当前版本是 CPU 参考实现。

## 参考资料与许可

非对称量化轴参考 [KIVI](https://arxiv.org/abs/2402.02750)，流式归并使用[在线 softmax](https://arxiv.org/abs/1805.02867)。代码独立实现，采用 [MIT 许可证](LICENSE)。仓库不含模型权重或外部数据集。示例模型采用 Apache-2.0 许可证，详见固定版本的模型卡。
