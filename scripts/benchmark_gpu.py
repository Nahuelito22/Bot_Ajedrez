"""Mide la velocidad de entrenamiento de las arquitecturas candidatas de V2.

Usa datos al azar: mide el cómputo, no el aprendizaje ni la lectura de disco.
Uso: .venv-train/Scripts/python.exe scripts/benchmark_gpu.py
"""

import time

import torch
import torch.nn.functional as F
from torch import nn

VOCAB = 2048          # Jugadas UCI posibles (~1.970) más tokens especiales
LARGO = 128           # Medias jugadas por partida
JUGADAS_MEDIAS = 70   # Supuesto del backlog; se mide en B5
SEGUNDOS = 8


class Bloque(nn.Module):
    def __init__(self, dim, cabezas, causal):
        super().__init__()
        self.cabezas, self.causal = cabezas, causal
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.salida = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.cabezas, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.salida(y.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.n2(x))


class Transformer(nn.Module):
    """causal=True: secuencia de jugadas. causal=False: 64 casillas -> una jugada."""

    def __init__(self, dim, capas, causal):
        super().__init__()
        self.causal = causal
        self.emb = nn.Embedding(VOCAB if causal else 16, dim)
        self.pos = nn.Parameter(torch.zeros(LARGO if causal else 64, dim))
        self.bloques = nn.Sequential(*[Bloque(dim, dim // 32, causal) for _ in range(capas)])
        self.fin = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, VOCAB))

    def forward(self, x):
        x = self.bloques(self.emb(x) + self.pos)
        return self.fin(x if self.causal else x.mean(1))


class Lstm(nn.Module):
    causal = True

    def __init__(self, dim, capas):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, dim)
        self.lstm = nn.LSTM(dim, dim, capas, batch_first=True)
        self.fin = nn.Linear(dim, VOCAB)

    def forward(self, x):
        return self.fin(self.lstm(self.emb(x))[0])


def medir(nombre, modelo, lote):
    modelo = modelo.cuda().train()
    opt = torch.optim.AdamW(modelo.parameters(), fused=True)
    x = torch.randint(0, VOCAB if modelo.causal else 16, (lote, LARGO if modelo.causal else 64), device="cuda")
    y = torch.randint(0, VOCAB, (lote, LARGO) if modelo.causal else (lote,), device="cuda")

    def paso():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            perdida = F.cross_entropy(modelo(x).flatten(0, -2).float(), y.flatten())
        perdida.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        paso()
    torch.cuda.synchronize()
    pasos, inicio = 0, time.perf_counter()
    while time.perf_counter() - inicio < SEGUNDOS:
        for _ in range(5):
            paso()
        torch.cuda.synchronize()
        pasos += 5
    # El padding también se computa: en secuencias cuenta la partida completa.
    por_segundo = pasos * lote / (time.perf_counter() - inicio)
    partidas = por_segundo if modelo.causal else por_segundo / JUGADAS_MEDIAS
    params = sum(p.numel() for p in modelo.parameters()) / 1e6
    memoria = torch.cuda.max_memory_allocated() / 2**30
    print(f"{nombre:26s} {params:5.1f}M  lote {lote:5d}  {memoria:4.1f} GB  {partidas:8.0f} partidas/s  "
          f"época 1M: {1e6 / partidas / 3600:6.2f} h  época 10M: {1e7 / partidas / 3600:7.1f} h", flush=True)


if __name__ == "__main__":
    # En Windows, pasarse de VRAM no falla: usa RAM y falsea la medición.
    torch.cuda.set_per_process_memory_fraction(0.75)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.__version__, torch.cuda.get_device_name(0))
    for nombre, crear, lote in [
        ("LSTM 512x2", lambda: Lstm(512, 2), 256),
        ("Mini-GPT chico 256x6", lambda: Transformer(256, 6, True), 256),
        ("Mini-GPT mediano 512x8", lambda: Transformer(512, 8, True), 128),
        ("Tablero chico 256x6", lambda: Transformer(256, 6, False), 1024),
        ("Tablero mediano 384x8", lambda: Transformer(384, 8, False), 512),
    ]:
        try:
            medir(nombre, crear(), lote)
        except torch.cuda.OutOfMemoryError:
            print(f"{nombre}: no entra en memoria con lote {lote}")
        torch.cuda.empty_cache()
