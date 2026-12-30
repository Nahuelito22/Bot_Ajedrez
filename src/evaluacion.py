"""Arnés de evaluación común a todos los modelos de Roque.

Un modelo se evalúa a través de una función `predecir(historiales)` que recibe una
lista de historiales en SAN y devuelve una matriz de probabilidades por token. Así
la LSTM, un mini-GPT o un transformer de tablero se miden exactamente igual.
"""

import asyncio
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field

import chess
import chess.engine
import chess.pgn
import numpy as np
import pandas as pd

# Fases por media jugada. La de 50 coincide con la memoria máxima de V1.
FASES = [(0, 1, "primera"), (1, 20, "1-19"), (20, 50, "20-49"), (50, 80, "50-79"), (80, 10_000, "80+")]
TOPE_CP = 1000
PROB_MINIMA = 1e-6


@dataclass
class Posicion:
    partida: int
    media_jugada: int
    jugada: str
    historial: list = field(repr=False)
    legales: list = field(repr=False)


def leer_partidas(rutas, maximo=None):
    partidas = []
    for ruta in rutas:
        with open(ruta, encoding="utf-8", errors="replace") as archivo:
            while maximo is None or len(partidas) < maximo:
                partida = chess.pgn.read_game(archivo)
                if partida is None:
                    break
                partidas.append(partida)
    return partidas


def extraer_posiciones(partidas):
    posiciones = []
    for numero, partida in enumerate(partidas):
        tablero, historial = partida.board(), []
        for jugada in partida.mainline_moves():
            san = tablero.san(jugada)
            legales = [tablero.san(j) for j in tablero.legal_moves]
            posiciones.append(Posicion(numero, len(historial), san, list(historial), legales))
            historial.append(san)
            tablero.push(jugada)
    return posiciones


def nombre_fase(media_jugada):
    return next(nombre for desde, hasta, nombre in FASES if desde <= media_jugada < hasta)


def evaluar_prediccion(posiciones, predecir, word_index):
    """Mide qué tan bien se anticipa la jugada humana. Una fila por posición."""
    probabilidades = predecir([p.historial for p in posiciones])
    filas = []
    for posicion, probs in zip(posiciones, probabilidades):
        crudas = {s: float(probs[word_index[s]]) for s in posicion.legales if s in word_index}
        masa = sum(crudas.values())
        orden = sorted(crudas, key=crudas.get, reverse=True)
        prob = crudas.get(posicion.jugada, 0.0) / masa if masa > 0 else 0.0
        filas.append({
            "partida": posicion.partida,
            "media_jugada": posicion.media_jugada,
            "fase": nombre_fase(posicion.media_jugada),
            "top1_crudo": int(np.argmax(probs)) == word_index.get(posicion.jugada, -1),
            "top1": orden[:1] == [posicion.jugada],
            "top5": posicion.jugada in orden[:5],
            "masa_legal": masa,
            # Piso para que una jugada fuera del vocabulario no dé infinito.
            "log_perdida": -math.log(max(prob, PROB_MINIMA)),
        })
    return pd.DataFrame(filas)


def resumir_prediccion(df, por_fase=False):
    """Promedia las métricas. La perplejidad baja cuando el modelo duda menos."""
    df = df.assign(posiciones=1)
    grupos = df.groupby("fase", sort=False) if por_fase else df.groupby(lambda _: "total")
    resumen = grupos.agg(
        posiciones=("posiciones", "sum"), top1_crudo=("top1_crudo", "mean"), top1=("top1", "mean"),
        top5=("top5", "mean"), masa_legal=("masa_legal", "mean"), log_perdida=("log_perdida", "mean"),
    )
    resumen["perplejidad"] = np.exp(resumen.pop("log_perdida"))
    return resumen


def intervalo_bootstrap(df, columna, repeticiones=2000, semilla=0):
    """IC del 95 %. Remuestrea partidas, no jugadas: las de una misma partida se parecen."""
    por_partida = df.groupby("partida")[columna].agg(["sum", "count"]).to_numpy(float)
    rng = np.random.default_rng(semilla)
    muestras = por_partida[rng.integers(len(por_partida), size=(repeticiones, len(por_partida)))].sum(axis=1)
    return tuple(np.percentile(muestras[:, 0] / muestras[:, 1], [2.5, 97.5]))


def perdida_de_jugada(motor, tablero, jugada, nodos):
    """Centipeones que cuesta la jugada frente a la mejor, vistos por quien mueve."""
    limite = chess.engine.Limit(nodes=nodos)

    def evaluar(**extra):
        puntaje = motor.analyse(tablero, limite, **extra)["score"].pov(tablero.turn)
        return max(-TOPE_CP, min(TOPE_CP, puntaje.score(mate_score=10 * TOPE_CP)))

    return max(0, evaluar() - evaluar(root_moves=[jugada]))


@contextmanager
def _permitir_subprocesos():
    """Jupyter en Windows usa un event loop que no puede lanzar motores UCI."""
    if sys.platform != "win32":
        yield
        return
    anterior = asyncio.get_event_loop_policy()
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    try:
        yield
    finally:
        asyncio.set_event_loop_policy(anterior)


def medir_perdida(partidas, ruta_motor, jugador=None, nodos=20_000, hilos=4):
    """Pérdida por jugada con Stockfish a plena fuerza. `jugador=None` mide a ambos."""
    def procesar(lote):
        filas = []
        with chess.engine.SimpleEngine.popen_uci(ruta_motor) as motor:
            for numero, partida in lote:
                tablero = partida.board()
                for jugada in partida.mainline_moves():
                    nombre = partida.headers["White" if tablero.turn == chess.WHITE else "Black"]
                    if jugador is None or nombre == jugador:
                        filas.append({
                            "partida": numero, "media_jugada": tablero.ply(), "blancas": tablero.turn,
                            "perdida_cp": perdida_de_jugada(motor, tablero, jugada, nodos),
                        })
                    tablero.push(jugada)
        return filas

    numeradas = list(enumerate(partidas))
    with _permitir_subprocesos(), ThreadPoolExecutor(hilos) as grupo:
        lotes = grupo.map(procesar, [numeradas[i::hilos] for i in range(hilos)])
        return pd.DataFrame([fila for lote in lotes for fila in lote])


def elo_desde_resultados(ganadas, tablas, perdidas, elo_rival):
    """Elo estimado con IC del 95 % (Wilson).

    Con 0 % o 100 % de puntos no existe una estimación puntual: queda en ±infinito y
    solo es informativo el otro extremo del intervalo.
    """
    n = ganadas + tablas + perdidas
    if n == 0:
        raise ValueError("Se necesita al menos una partida")
    p, z = (ganadas + tablas / 2) / n, 1.959964
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    margen = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)

    def a_elo(puntaje):
        if puntaje <= 1e-12:
            return -math.inf
        if puntaje >= 1 - 1e-12:
            return math.inf
        return elo_rival - 400 * math.log10(1 / puntaje - 1)

    return {"elo": a_elo(p), "minimo": a_elo(centro - margen), "maximo": a_elo(centro + margen)}
