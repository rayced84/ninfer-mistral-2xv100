# Mistral NemoChonk Nano 95B at 140 tok/s on two 16 GB Tesla V100s

[Version française](README.md)

A modified version of [NInfer-all](https://github.com/iamwavecut/ninfer-all), iamwavecut's inference engine.
It runs **Mistral 5 Nano Preview (NemoChonk 95B-A7B)** faster on one specific machine: two 2017 Tesla V100 SXM2
16 GB cards linked by NVLink, and two Xeon CPUs.

The model weighs 53.8 GiB and does not fit in the cards' 32 GB. The most used experts stay on the cards; the CPUs
compute the others at the same time.

| Same machine | Decode |
|---|---|
| llama.cpp, automatic settings (Q4) | 35 tok/s |
| Original NInfer-all (2026-12-18) | 45 tok/s |
| **This version (2026-12-22)** | **140 tok/s** |

| Demo (2026-12-23, temperature 0.7) | Decode |
|---|---|
| French prose | 129 tok/s |
| Python code | 160 tok/s |
| Editing existing code | 229 tok/s |
| Summary of a 16,754-token document (read at 924 tok/s) | 125 tok/s |

"140" is the average over our benchmark prompts, within about ±1. The original NInfer-all has improved since
December 18; we have not measured its latest version with every setting tuned.

## Quality

- At temperature 0, our check texts are identical to the model's output without speculative decoding.
- In-house 60-question test: 57/60, against 56/60 for our previous 74 tok/s version.
- A code hidden in texts of 18,000, 53,000 and 80,000 tokens is found every time.

## Hardware used

- 2 × Tesla V100 SXM2 16 GB with NVLink. **NVLink is required**: the cards read each other's memory.
- 2 × Xeon E5-2697A v4 (16 cores each, AVX2)
- 62 GB of DDR4 RAM; about 55 GB are in use while the model runs
- Debian 13, NVIDIA driver 550.163.01, CUDA 12.8 (CUDA 13 no longer compiles for the V100)

## Build

Install the tools listed in [docs/build-linux.md](docs/build-linux.md) with CUDA 12.8 or 12.9, then:

```bash
scripts/fetch-media-sources.sh
v100/build.sh
```

## Run

Download the model (53.8 GiB), converted by the author of NInfer-all:
[WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all)

```bash
v100/serve.sh /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer
```

The server answers on `http://127.0.0.1:8000/v1` (OpenAI-compatible API). All our settings are in
[v100/serve.sh](v100/serve.sh). Without them, most of the modifications stay off.

## Known limits

- **One conversation at a time.** `--max-concurrency 2` reaches 148 tok/s in total, but the server **crashes** when
  two long prompts are read at once. This is not fixed.
- The settings fit this machine. Other cards or CPUs need their own.
- Only Mistral 5 Nano was measured. The other NInfer-all models were not tried with this version.
- NInfer-all's automated tests were not run again after our changes.

## More

- [MODIFICATIONS.md](MODIFICATIONS.md) (in French): every change, its gain, and what did not work
- [README.ninfer-all.md](README.ninfer-all.md): the original engine's presentation

## License and original author

[Apache 2.0](LICENSE), like NInfer-all. The engine is the work of [iamwavecut and contributors](CONTRIBUTORS.md).
This repository is not an official NInfer-all, Mistral or NVIDIA project. To support the engine, see
[its author's page](https://github.com/iamwavecut/ninfer-all). The model has its own license; see its page.
