# Roque Chess V2: backlog de producto e investigación

> **Norte:** un bot que juega como una persona, no como un motor, y que igual da pelea.
> Todo experimento tiene que poder verse y entenderse en un notebook.

Estados: `[ ]` pendiente · `[~]` en curso · `[x]` hecho · `[-]` descartado (con motivo)

---

## 1. Línea base de V1 (medida el 30/12/2026, `modelo_epoch_07.keras`)

| Métrica | Valor |
|---|---|
| Torneo contra Stockfish (Skill 0-3 y 1320/1400/1600) | **0 puntos en 700 partidas** |
| Acierto top-1 en 23 partidas de Carlsen (2.196 posiciones) | 24,1 % |
| Lo mismo, eligiendo solo entre jugadas legales | 28,3 % |
| Top-1 legal, medias jugadas 1-19 | 98,2 % |
| Top-1 legal, medias jugadas 50-79 | 65,4 % |
| Parámetros reales | 5.332.946 (la web dice 3.483.000) |

23 partidas de un solo jugador de élite son una muestra chica y poco representativa.
Sirve como referencia, no como benchmark definitivo.

### Problemas encontrados

1. **No sabe abrir con blancas.** El entrenamiento arranca en la segunda media jugada
   (`range(1, len(seq))` en `data_loader.py`), así que nunca vio la primera. Su favorita
   con el tablero vacío es `O-O`. Ninguna del top 10 es legal y `uci_wrapper.py` juega la
   primera de la lista de legales: `Nh3`.
2. **Pierde el tablero.** Solo ve las últimas 50 medias jugadas. Pasado ese punto no
   puede reconstruir la posición. Pero la caída empieza antes, entre la 20 y la 49:
   también le cuesta deducir el tablero a partir del texto.
3. **Las jugadas ilegales no se filtran antes del top 10**, sino después. Si no queda
   ninguna legal, juega una arbitraria.
4. **Sin validación al entrenar.** El early stopping mira la pérdida de entrenamiento.
   La caída de la época 11 (2,9 % de top-1) puede ser inestabilidad y no sobreajuste:
   no hay curva de validación para distinguirlo.
5. **El Elo de 1555 no es válido.** Sale de `1500 - pérdida`, con una pérdida promedio
   de -54,73 cp. Causa: se salteaban las partidas con negras y se evaluaba siempre la
   posición inicial. El gráfico de precisión, además, comparaba al modelo consigo mismo.
6. **La web muestra confianzas inventadas** con `Math.random()` (`AIAnalysisSection.jsx`).
7. **Entrenamiento ineficiente.** Cada partida se expande en una muestra por jugada, con
   padding. Un modelo causal aprende de todas las jugadas en una sola pasada.
8. ~~README con enlaces a `docs/`, carpeta que ya no existe.~~ Corregido el 30/12/2026.

---

## 2. Cómo experimentamos

- **Una variable por vez**, con la hipótesis escrita antes de correr.
- **Mismos datos y mismo test** para todas las arquitecturas. Test separado por fecha.
- **Primero 1M, después 10M.** Solo escala lo que ya ganó en chico.
- Cada experimento deja: notebook numerado, config, semilla, métricas y conclusión.

| Métrica | Qué responde |
|---|---|
| Top-1 / top-5 con máscara legal, por rango de Elo | ¿Predice lo que haría una persona? |
| Perplejidad | ¿Qué tan bien calibradas están sus dudas? |
| % de probabilidad en jugadas legales | ¿Entiende el tablero? |
| Pérdida de centipeones contra humanos del mismo Elo | ¿Se equivoca como una persona? |
| Elo en torneo, con intervalo de confianza | ¿Da pelea? |

---

## 3. Backlog

### Épica A. Cimientos (primero)
- [x] **A1.** Arreglos rápidos de V1: máscara legal y primera jugada (30/12/2026).
      0 respuestas con jugadas ilegales en 725 posiciones. Mini torneo de 40 partidas contra
      Stockfish Skill 0 a 10 ms por jugada: antes 0G-5T-35P, con 48 jugadas arbitrarias;
      ahora 0G-3T-37P, con ninguna. Diferencia dentro del ruido: **no mejora la fuerza**.
      El límite es el modelo. El torneo completo se repite con el arnés A2.
- [x] **A2.** Arnés de evaluación reutilizable: `src/evaluacion.py` (30/12/2026).
- [x] **A3.** Pérdida de centipeones y Elo corregidos en `00_linea_base_v1.ipynb`: 73 cp por
      jugada y Elo menor a ~750 en la escala de Stockfish. Gráficos de README y web reemplazados.
- [x] **A4.** Entorno `.venv-train` (PyTorch 2.11, CUDA 12.8) y `scripts/benchmark_gpu.py`
      (30/12/2026). Resultados en la sección 5.

### Épica B. Datos: de 1M a 10M
- [ ] **B1.** Pipeline desde Lichess: filtros de ritmo, Elo, duración y abandono.
- [ ] **B2.** Tokens UCI (origen-destino) en lugar de SAN: vocabulario fijo y sin ambigüedad.
- [ ] **B3.** Formato binario en disco. 10M de partidas × ~70 jugadas × 2 bytes ≈ 1,4 GB.
- [ ] **B4.** Guardar Elo y tiempo por jugada, para condicionar el modelo.
- [ ] **B5.** Notebook exploratorio: aperturas, duración y errores por Elo.

### Épica C. Modelos
- [ ] **C1. LSTM v2.** La raíz del proyecto, bien entrenada. Es la vara a superar.
- [ ] **C2. Mini-GPT de ajedrez.** Transformer causal sobre la secuencia de jugadas.
- [ ] **C3. Transformer de tablero.** Ve las 64 casillas; predice jugada y resultado.
- [ ] **C3b. Híbrido.** Mini-GPT que en cada jugada recibe también el tablero comprimido.
      Hipótesis: entiende la posición casi como C3, a un costo cercano al de C2.
- [ ] **C4.** Condicionar por Elo: un modelo, muchos niveles.
- [ ] **C5.** Curva de escala 1M → 3M → 10M con el ganador.

### Épica D. Dar pelea sin dejar de ser humano
- [ ] **D1.** Muestreo con temperatura, para que no repita siempre la misma partida.
- [ ] **D2.** Búsqueda corta guiada por el modelo, solo en posiciones críticas.
- [ ] **D3.** Algoritmo evolutivo sobre los parámetros de juego (temperatura, profundidad,
      peso del valor), no sobre los millones de pesos de la red.
- [ ] **D4.** Estilos: ajuste fino para un Roque agresivo, posicional, etc.

### Épica E. Producto y UX/UI
- [x] **E1.** Probabilidades reales en la API y en la web. API desplegada en Hugging Face (30/12/2026).
- [ ] **E2.** Auditoría visual: escritorio, móvil y accesibilidad.
- [ ] **E3.** Rediseño con el tablero como protagonista y selector de rival por Elo.
- [ ] **E4.** "Qué está pensando Roque": jugadas candidatas dibujadas sobre el tablero.
- [ ] **E5.** Análisis posterior: dónde jugaste distinto a alguien de tu nivel.
- [~] **E6.** Actualizar README (enlaces corregidos) y ficha técnica de la web (parámetros corregidos).

### Épica F. Didáctica
- [ ] **F1.** Serie de notebooks numerados, uno por experimento.
- [ ] **F2.** Tablero comparativo de modelos, actualizado en cada iteración.
- [ ] **F3.** Diagramas de cada arquitectura y mapas de atención sobre el tablero.

---

## 4. Iteraciones

| # | Contenido | Termina cuando |
|---|---|---|
| **1** | A1-A4, E1 | V1 juega sin jugadas arbitrarias y su fuerza se mide bien |
| **2** | B1-B5 con 1M | Hay dataset v2 y test congelado |
| **3** | C1-C3 con 1M | Sabemos qué arquitectura gana y por qué |
| **4** | E2-E4 | La web nueva está publicada |
| **5** | C4-C5 con 10M | Roque V2 entrenado y con Elo medido |
| **6** | D1-D4, E5 | Tiene niveles, estilo y da pelea |

## 5. Dónde entrenar

| Entorno | Uso |
|---|---|
| **RTX 3060 Ti, 8 GB (local)** | Desarrollo y experimentos con 1M. Precisión mixta. |
| **Kaggle (P100 de 16 GB o 2×T4, ~30 h/semana)** | Corridas largas con checkpoints reanudables. |
| **Colab** | Respaldo. |

La memoria local (8 GB de GPU, 16 GB de RAM) limita el tamaño del modelo y obliga a leer
los datos desde disco. 
Benchmark en la RTX 3060 Ti (bf16, datos al azar, sin contar lectura de disco):

| Modelo | Parámetros | Época de 1M | Época de 10M |
|---|---|---|---|
| LSTM 512×2 | 6,3M | 0,05 h | 0,5 h |
| Mini-GPT 256×6 | 5,8M | 0,09 h | 0,9 h |
| Mini-GPT 512×8 | 27,4M | 0,3 h | 3,1 h |
| Tablero 256×6 | 5,3M | 2,5 h | 24,5 h |
| Tablero 384×8 | 15,0M | 6,4 h | 63,6 h |

Los de secuencia aprenden todas las jugadas de una partida en una pasada (128 como máximo).
El de tablero necesita una pasada por posición; se suponen 70 por partida, dato a medir en B5.
Son costos de cómputo: no dicen cuántas épocas hacen falta ni cuál juega mejor.

## 6. Referencias

- [Chessformer / Maia-3](https://arxiv.org/pdf/2605.19091): 57,1 % de acierto con 79M de parámetros.
- [Maia-2](https://arxiv.org/abs/2409.20553): un modelo unificado para distintos niveles.
- [Allie](https://arxiv.org/pdf/2410.03893): transformer de secuencias, 91M de partidas y búsqueda adaptativa.
- [Partidas de Lichess en Hugging Face](https://huggingface.co/datasets/Lichess/standard-chess-games): Parquet, licencia CC0.

Sus porcentajes no son comparables con los de V1: usan otros conjuntos de prueba.

## 7. Decisiones

| Fecha | Decisión | Motivo |
|---|---|---|
| 30/12/2026 | La primera jugada se sortea entre e4, d4, Nf3 y c4 | V1 no la aprendió; V2 sí debe aprenderla |
| 30/12/2026 | No seguir parchando V1 para ganar fuerza | A1 mostró que el límite es el modelo |
