# main.py (Versión Final Definitiva con Top-10 Predicciones)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import tensorflow as tf
import pickle
import os
from fastapi.middleware.cors import CORSMiddleware

from src.prediccion import (
    HistorialInvalido,
    elegir_apertura,
    jugadas_legales_ordenadas,
    reconstruir_tablero,
)

# --- 1. Carga del Modelo y Tokenizador ---
print("Cargando modelo y tokenizador...")
# Asegúrate de que esta ruta sea correcta dentro de tu proyecto
MODEL_PATH = os.path.join("trained_models", "modelo_epoch_07.keras") 
TOKENIZER_PATH = os.path.join("trained_models", "tokenizer.pkl")
MAX_SEQUENCE_LENGTH = 50

model = tf.keras.models.load_model(MODEL_PATH)
with open(TOKENIZER_PATH, 'rb') as f:
    tokenizer = pickle.load(f)
print("✅ Modelo y tokenizador cargados correctamente.")


# --- 2. Definición de los Modelos de Datos (Request/Response) ---
class MoveRequest(BaseModel):
    moves: list[str]

class Prediction(BaseModel):
    move: str
    probability: float

class MoveResponse(BaseModel):
    # Jugadas legales, de mejor a peor
    bot_moves: list[str]
    # Las mismas jugadas con su probabilidad real. Vacía si no las eligió el modelo.
    predictions: list[Prediction] = []
    # Probabilidad que el modelo asignó a jugadas legales antes de filtrar
    legal_mass: float | None = None
    # "model" o "opening" (primera jugada, que el modelo no aprendió)
    source: str = "model"


# --- 3. Lógica de Predicción ---
def calcular_probabilidades(historial):
    """Devuelve la salida softmax del modelo para un historial en SAN."""
    sequence_num = tokenizer.texts_to_sequences([historial])
    sequence_padded = tf.keras.preprocessing.sequence.pad_sequences(
        sequence_num, maxlen=MAX_SEQUENCE_LENGTH, padding='post'
    )
    return model.predict(sequence_padded, verbose=0)[0]


# --- 4. Inicialización de la App y Configuración de CORS ---
app = FastAPI()

origins = [
    "http://localhost:8001",
    "http://127.0.0.1:8001",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://roquechess.vercel.app",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- 5. Endpoints de la API ---
@app.get("/")
def read_root():
    return {"message": "API del bot de ajedrez lista para jugar."}

@app.post("/predict_move", response_model=MoveResponse)
def predict_move(request: MoveRequest):
    try:
        tablero, historial = reconstruir_tablero(request.moves)
    except HistorialInvalido as error:
        raise HTTPException(status_code=422, detail=str(error))

    if not historial:
        return MoveResponse(bot_moves=elegir_apertura(), source="opening")

    if not any(tablero.legal_moves):
        return MoveResponse(bot_moves=[])

    jugadas, masa_legal = jugadas_legales_ordenadas(
        calcular_probabilidades(historial), tokenizer.word_index, tablero, top_k=10
    )
    return MoveResponse(
        bot_moves=[san for san, _ in jugadas],
        predictions=[Prediction(move=san, probability=p) for san, p in jugadas],
        legal_mass=masa_legal,
    )


# --- 6. Punto de Entrada para Ejecutar el Servidor ---
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)