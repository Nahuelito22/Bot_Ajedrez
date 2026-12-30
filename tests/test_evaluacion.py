import io
import math
import unittest

import chess
import chess.engine
import chess.pgn
import numpy as np

from src.evaluacion import (
    elo_desde_resultados,
    evaluar_prediccion,
    extraer_posiciones,
    intervalo_bootstrap,
    perdida_de_jugada,
    resumir_prediccion,
)

PGN = '[White "A"]\n[Black "B"]\n\n1. e4 e5 2. Nf3 *'


class MotorFalso:
    """La mejor jugada vale `mejor`; la jugada analizada vale `jugada` (visto por blancas)."""

    def __init__(self, mejor, jugada):
        self.mejor, self.jugada = mejor, jugada

    def analyse(self, tablero, limite, root_moves=None):
        cp = self.jugada if root_moves else self.mejor
        return {"score": chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE)}


class TestEvaluacion(unittest.TestCase):
    def setUp(self):
        self.posiciones = extraer_posiciones([chess.pgn.read_game(io.StringIO(PGN))])

    def test_extrae_historial_previo_a_cada_jugada(self):
        self.assertEqual([p.historial for p in self.posiciones], [[], ["e4"], ["e4", "e5"]])
        self.assertEqual([p.jugada for p in self.posiciones], ["e4", "e5", "Nf3"])

    def test_metricas(self):
        vocab = {"e4": 0, "e5": 1, "Nf3": 2, "d4": 3}
        probs = np.array([[0.5, 0, 0, 0.5], [0.6, 0.4, 0, 0], [0, 0, 0.25, 0.75]])
        df = evaluar_prediccion(self.posiciones, lambda _: probs, vocab)
        self.assertEqual(df.top1.tolist(), [True, True, False])
        self.assertEqual(df.top1_crudo.tolist(), [True, False, False])
        np.testing.assert_allclose(df.masa_legal, [1, 0.4, 1])
        esperado = math.exp(-(math.log(0.5) + math.log(1) + math.log(0.25)) / 3)
        self.assertAlmostEqual(resumir_prediccion(df).perplejidad["total"], esperado)
        minimo, maximo = intervalo_bootstrap(df, "top1", 50)
        self.assertAlmostEqual(minimo, 2 / 3)
        self.assertAlmostEqual(maximo, 2 / 3)

    def test_perdida_tiene_el_signo_correcto_para_ambos_colores(self):
        blancas = chess.Board()
        negras = chess.Board()
        negras.push_san("e4")
        self.assertEqual(perdida_de_jugada(MotorFalso(50, -100), blancas, chess.Move.from_uci("e2e4"), 1), 150)
        self.assertEqual(perdida_de_jugada(MotorFalso(-50, 100), negras, chess.Move.from_uci("e7e5"), 1), 150)

    def test_elo(self):
        self.assertAlmostEqual(elo_desde_resultados(5, 0, 5, 1500)["elo"], 1500)
        sin_puntos = elo_desde_resultados(0, 0, 100, 1320)
        self.assertEqual(sin_puntos["elo"], -math.inf)
        self.assertTrue(700 < sin_puntos["maximo"] < 800)
        self.assertEqual(elo_desde_resultados(10, 0, 0, 1500)["maximo"], math.inf)


if __name__ == "__main__":
    unittest.main()
