# GPU do Zero — Franklin Almeida

Learn GPU programming for free, on a phone, with no video card.

**Author:** Franklin Melo de Almeida — Belém, Pará, Brazil — IT since 1994

## The idea

You do not need to buy a GPU to learn GPU programming. Use a free GPU in the cloud:

- **Google Colab** — free GPU (T4), open in the browser, PyTorch already installed.
- **Kaggle** — free GPU, 30 hours per week.

## Test 1 — CPU vs GPU (free, right now)

File: `gpu_do_zero.py`

What it does:
1. Sums numbers in pure Python (CPU).
2. If PyTorch + CUDA are available, multiplies a 4000x4000 matrix on CPU and on GPU, and shows the time difference.
3. Without PyTorch, it still passes the pure-Python test and tells you to run it on Colab.

## How to run for free on Colab

1. Open https://colab.research.google.com
2. Runtime > Change runtime type > Hardware accelerator > **GPU (T4)**
3. Upload `gpu_do_zero.py`
4. Run: `!python gpu_do_zero.py`
5. Look for: `CUDA disponível: True` and `GPU: Tesla T4`

## What you will learn next

1. Python + NumPy
2. PyTorch — the tool everyone uses for AI on GPU
3. CUDA — NVIDIA's language to program the GPU directly

## Real test result — free Google Colab, GPU Tesla T4

Run on 2026-12-10, free Colab (no Colab Pro, no card), with `gpu_do_zero.py`:

```
PyTorch: 2.14.1+cu130
CUDA available: True
GPU: Tesla T4
CPU 4000x4000 matrix multiply: 2.17 s
GPU 4000x4000 matrix multiply: 0.1 s
```

**The GPU was 21.7x faster than the CPU — for free.**

Local machine test (CPU only, no GPU here):

```
=== GPU DO ZERO — Franklin Almeida ===
Python puro: soma=2666664666667000000 em 0.13s
PyTorch não instalado aqui. No Colab ele já vem instalado.
TESTE PASSOU (Python puro). Para o teste de GPU, rode no Colab grátis.
```

## Contact

- WhatsApp: +55 91 98430-7299
- Instagram: @franklinbjj01
- GitHub: @franklinbjj01
