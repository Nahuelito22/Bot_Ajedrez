"""Convierte la salida cruda del modelo en jugadas legales con su probabilidad.

No importa TensorFlow a propósito: así la lógica de ajedrez se puede probar sola
y va a servir igual para los modelos que vengan después de la LSTM.
"""

import random

import chess
import numpy as np

# La LSTM de V1 nunca vio la primera jugada: en el entrenamiento cada muestra
# empezaba con al menos una jugada en el historial. Con el tablero vacío su
# salida no significa nada, así que se sortea entre las aperturas principales.
# Los pesos son una elección de diseño, no una frecuencia medida.
APERTURAS = {"e4": 5, "d4": 4, "Nf3": 1, "c4": 1}


class HistorialInvalido(ValueError):
    """El historial recibido contiene una jugada imposible."""


def reconstruir_tablero(jugadas):
    """Devuelve el tablero y el historial en SAN canónico (el del tokenizador)."""
    tablero = chess.Board()
    historial = []
    for numero, san in enumerate(jugadas, start=1):
        try:
            jugada = tablero.parse_san(san)
        except ValueError as error:
            raise HistorialInvalido(f"Jugada {numero} inválida: {san!r}") from error
        historial.append(tablero.san(jugada))
        tablero.push(jugada)
    return tablero, historial


def elegir_apertura(rng=random):
    """Ordena las aperturas al azar, respetando sus pesos."""
    restantes = dict(APERTURAS)
    orden = []
    while restantes:
        elegida = rng.choices(list(restantes), weights=list(restantes.values()))[0]
        orden.append(elegida)
        del restantes[elegida]
    return orden


def jugadas_legales_ordenadas(probabilidades, word_index, tablero, top_k=10):
    """Filtra por legalidad ANTES de cortar el top K.

    Args:
        probabilidades: salida softmax del modelo, una por token.
        word_index: diccionario jugada SAN -> índice del token.
        tablero: posición actual.
        top_k: cantidad máxima de jugadas a devolver.

    Returns:
        (jugadas, masa_legal): `jugadas` es una lista de pares (san, probabilidad)
        renormalizada entre las legales. `masa_legal` es cuánta probabilidad le
        había dado el modelo a jugadas legales: mide si "entiende" el tablero.
    """
    legales = [tablero.san(jugada) for jugada in tablero.legal_moves]
    if not legales:
        return [], 0.0

    # Una jugada legal que no está en el vocabulario queda con probabilidad 0.
    crudas = np.array(
        [float(probabilidades[word_index[san]]) if san in word_index else 0.0 for san in legales]
    )
    masa_legal = float(crudas.sum())
    if masa_legal > 0:
        normalizadas = crudas / masa_legal
    else:
        normalizadas = np.full(len(legales), 1 / len(legales))

    orden = np.argsort(-normalizadas, kind="stable")[:top_k]
    return [(legales[i], float(normalizadas[i])) for i in orden], masa_legal
