import random
import unittest

import chess
import numpy as np

from src.prediccion import (
    APERTURAS,
    HistorialInvalido,
    elegir_apertura,
    jugadas_legales_ordenadas,
    reconstruir_tablero,
)


class TestPrediccion(unittest.TestCase):
    def test_descarta_ilegales_y_renormaliza(self):
        vocab = {"O-O": 1, "e4": 2, "d4": 3}
        jugadas, masa = jugadas_legales_ordenadas(np.array([0, 0.6, 0.1, 0.3]), vocab, chess.Board())
        self.assertEqual([san for san, _ in jugadas[:2]], ["d4", "e4"])
        self.assertAlmostEqual(jugadas[0][1], 0.75)
        self.assertAlmostEqual(masa, 0.4)
        self.assertEqual(len(jugadas), 10)

    def test_encuentra_la_legal_aunque_quede_fuera_del_top_k_crudo(self):
        vocab = {f"ilegal{i}": i for i in range(20)} | {"a3": 20}
        probs = np.array([0.049] * 20 + [0.02])
        jugadas, _ = jugadas_legales_ordenadas(probs, vocab, chess.Board(), top_k=1)
        self.assertEqual(jugadas, [("a3", 1.0)])

    def test_sin_jugadas_conocidas_reparte_por_igual(self):
        jugadas, masa = jugadas_legales_ordenadas(np.array([1.0]), {}, chess.Board(), top_k=20)
        self.assertEqual(masa, 0)
        self.assertAlmostEqual(sum(p for _, p in jugadas), 1)

    def test_jaque_mate_no_tiene_jugadas(self):
        tablero, _ = reconstruir_tablero(["f3", "e5", "g4", "Qh4#"])
        self.assertEqual(jugadas_legales_ordenadas(np.array([1.0]), {}, tablero), ([], 0.0))

    def test_normaliza_san_y_rechaza_ilegales(self):
        self.assertEqual(reconstruir_tablero(["f3", "e5", "g4", "Qh4"])[1][-1], "Qh4#")
        with self.assertRaises(HistorialInvalido):
            reconstruir_tablero(["e4", "e4"])

    def test_aperturas_legales_y_sin_repetir(self):
        orden = elegir_apertura(random.Random(0))
        self.assertEqual(sorted(orden), sorted(APERTURAS))
        for san in orden:
            chess.Board().parse_san(san)


if __name__ == "__main__":
    unittest.main()
