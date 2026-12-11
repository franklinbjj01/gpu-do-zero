"""
GPU do Zero — Franklin Almeida
Teste grátis: CPU vs GPU, no Google Colab (GPU grátis) ou no computador.
Roda com PyTorch. Sem PyTorch, roda o teste em Python puro / NumPy.
Como usar no Colab (grátis):
1. Abra https://colab.research.google.com
2. Tempo de execução > Alterar tipo de tempo de execução > Acelerador de hardware > GPU (T4)
3. Faça upload deste arquivo e rode: !python gpu_do_zero.py
"""
import time

def teste_python_puro(n=2_000_000):
    t0 = time.time()
    s = sum(i * i for i in range(n))
    return s, time.time() - t0

def main():
    print("=== GPU DO ZERO — Franklin Almeida ===")
    s, dt = teste_python_puro()
    print(f"Python puro: soma={s} em {dt:.2f}s")
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA disponível: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            a = torch.rand(4000, 4000, device=device)
            b = torch.rand(4000, 4000, device=device)
            t0 = time.time()
            c = a @ b
            if device == "cuda":
                torch.cuda.synchronize()
            print(f"Matriz 4000x4000 em {device}: {time.time()-t0:.2f}s")
        print("TESTE PASSOU: GPU detectada e usada!" if torch.cuda.is_available() else "TESTE PASSOU no CPU. No Colab com GPU, rode de novo e veja a diferença.")
    except ImportError:
        print("PyTorch não instalado aqui. No Colab ele já vem instalado.")
        print("Instale local: pip install torch")
        print("TESTE PASSOU (Python puro). Para o teste de GPU, rode no Colab grátis.")

if __name__ == "__main__":
    main()
