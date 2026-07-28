# F1 Strategy Optimization: Hungarian Grand Prix
### Multi-Variable Pit Stop & Tyre Degradation Simulator (Hamilton vs. Leclerc)

Análisis cuantitativo desarrollado en Python para evaluar escenarios alternativos de estrategia en el Gran Premio de Hungría. El objetivo principal es determinar si una reoptimización simultánea de las tres paradas en pits (*pit stops*) de Lewis Hamilton le habría permitido construir una ventaja superior a los 5 segundos de sanción para conservar el 4.º puesto en la clasificación final.

---

## Dashboard de Resultados

![F1 Strategy Dashboard](./f1_triple_pit_optimization.png)

---

## Metodología & Modelo de Datos

1. **Corrección por Consumo de Combustible:** Se aplica un factor de aligeramiento de peso de $+0.035\text{ s/vuelta}$ sobre los tiempos de telemetría extraídos con `FastF1`.
2. **Modelo Empírico de Degradación:** Se calcula la tasa de desgaste real ($s/\text{vuelta}$) mediante una regresión lineal sobre los datos del compuesto de neumáticos utilizado.
3. **Optimización Combinatoria:** Mediante el producto cartesiano de combinaciones (`itertools.product`), el script re-evalúa la temporalidad de las 3 paradas de forma simultánea ($P_1, P_2, P_3$) y proyecta la brecha acumulada (*Gap*) respecto a Charles Leclerc.

---

## Requisitos e Instalación

Para ejecutar este script en tu entorno local:

```bash
pip install fastf1 matplotlib pandas numpy
python analisisfinalf1.py
```

---

## Trabajo Futuro (Roadmap)
- [ ] **Módulo Meteorológico:** Integración de la temperatura de pista (`TrackTemp`) para ajustar la degradación térmica en tiempo real.
- [ ] **Modelo de Tráfico & Aire Sucio:** Detección de proximidad (<1.5s) con autos rezagados en la salida de pits (*out-laps*).