import { Expand } from 'lucide-react';

export default function AnalysisSection({ onOpenModal }) {
    return (
        <section id="analisis" className="main-section">
            <div className="analysis-container glass-panel">
                <h2 className="section-title">Análisis del Modelo</h2>
                
                <div className="analysis-intro fade-up-element" style={{marginBottom: '2rem', color: 'var(--text-color)', opacity: 0.9, lineHeight: 1.6}}>
                    <p>El modelo de <strong>Roque Chess V1</strong>, basado en una arquitectura de Red Neuronal Recurrente (LSTM), fue entrenado con un dataset de <strong>1 millón de partidas</strong> de jugadores de alto nivel (2000+ ELO).</p>
                    <p>Para evaluar su fuerza real, se organizó un <strong>Torneo Gauntlet de 700 partidas</strong> contra diferentes niveles del motor Stockfish. Perdió todas: reconoce bien las aperturas, pero se desorienta en el medio juego. Estos gráficos son la línea base que la V2 busca superar.</p>
                </div>

                <div className="dashboard-grid">
                    <div 
                        className="chart-container glass-card clickable-card fade-up-element" 
                        onClick={() => onOpenModal('/img/grafico_prediccion_v1.png', 'Predicción de Jugadas', 'Izquierda: cuánta probabilidad pone el modelo en jugadas legales. Derecha: cuántas veces acierta la jugada humana. Medido en 23 partidas de Carlsen.')}
                    >
                        <div className="chart-header">
                            <h3>Predicción de Jugadas</h3>
                        </div>
                        <div className="chart-wrapper">
                            <img src="/img/grafico_prediccion_v1.png" alt="Predicción de jugadas por etapa de la partida" />
                            <div className="chart-overlay">
                                <Expand size={24} />
                                <span>Ver más</span>
                            </div>
                        </div>
                        <p className="chart-description">Qué tan bien anticipa la jugada humana en cada etapa de la partida.</p>
                    </div>
                    
                    <div 
                        className="chart-container glass-card clickable-card fade-up-element" 
                        style={{animationDelay: '0.1s'}} 
                        onClick={() => onOpenModal('/img/grafico_perdida_v1.png', 'Calidad Táctica', 'Centipeones perdidos por jugada según Stockfish, en 80 partidas del torneo. Las partidas de Carlsen sirven de referencia; menos es mejor.')}
                    >
                        <div className="chart-header">
                            <h3>Calidad Táctica</h3>
                        </div>
                        <div className="chart-wrapper">
                            <img src="/img/grafico_perdida_v1.png" alt="Gráfico de Pérdida de Centipeones" />
                            <div className="chart-overlay">
                                <Expand size={24} />
                                <span>Ver más</span>
                            </div>
                        </div>
                        <p className="chart-description">Cuánto pierde por jugada frente a la mejor opción. Menos es mejor.</p>
                    </div>
                </div>
            </div>
        </section>
    );
}
