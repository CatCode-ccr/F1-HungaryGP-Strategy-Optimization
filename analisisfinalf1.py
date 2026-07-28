import matplotlib.pyplot as plt
import fastf1
import fastf1.plotting
import os
import pandas as pd
import numpy as np
import itertools

# 1. Configuración de estilo y caché
fastf1.plotting.setup_mpl()
cache_dir = 'f1_cache'
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir)
fastf1.Cache.enable_cache(cache_dir)

# 2. Cargar Carrera del GP de Hungría 2024
session = fastf1.get_session(2024, 'Hungary', 'R')
session.load()

driver_a = 'HAM'
driver_b = 'LEC'

laps_a = session.laps.pick_drivers(driver_a)
laps_b = session.laps.pick_drivers(driver_b)

# ---------------------------------------------------------
# 3. CÁLCULO DE DEGRADACIÓN AVANZADA Y DE ALTA PRECISIÓN
# ---------------------------------------------------------
ham_quick_laps = laps_a.pick_quicklaps().copy()

FUEL_CORRECTION_PER_LAP = 0.035 
ham_quick_laps['Sec_Fuel_Corrected'] = (
    ham_quick_laps['LapTime'].dt.total_seconds() + 
    (ham_quick_laps['LapNumber'] * FUEL_CORRECTION_PER_LAP)
)

last_stint_compound = laps_a[laps_a['LapNumber'] >= 50]['Compound'].iloc[0]

valid_laps = ham_quick_laps[
    (ham_quick_laps['Compound'] == last_stint_compound) & 
    (ham_quick_laps['TyreLife'].notnull())
].copy()

if len(valid_laps) > 4:
    deg_model = np.polyfit(valid_laps['TyreLife'], valid_laps['Sec_Fuel_Corrected'], 1)
    REAL_TYRE_DEGRADATION = max(0.01, deg_model[0])
    print(f"\n[DEGRADACIÓN PRECISA] Compuesto: {last_stint_compound} | Desgaste Real: +{REAL_TYRE_DEGRADATION:.3f} s/lap")
else:
    REAL_TYRE_DEGRADATION = 0.045
    print(f"\n[DEGRADACIÓN ESTIMADA] Usando valor base: +{REAL_TYRE_DEGRADATION:.3f} s/lap")

# ---------------------------------------------------------
# 4. UNIFICAR TIEMPOS Y CALCULAR BRECHAS REALES
# ---------------------------------------------------------
df_comp = pd.merge(
    laps_a[['LapNumber', 'LapTime']].rename(columns={'LapTime': 'Time_HAM'}),
    laps_b[['LapNumber', 'LapTime']].rename(columns={'LapTime': 'Time_LEC'}),
    on='LapNumber',
    how='inner'
)

df_comp['Sec_HAM'] = df_comp['Time_HAM'].dt.total_seconds()
df_comp['Sec_LEC'] = df_comp['Time_LEC'].dt.total_seconds()
df_comp = df_comp.dropna(subset=['Sec_HAM', 'Sec_LEC'])

df_comp['Cum_HAM_Real'] = df_comp['Sec_HAM'].cumsum()
df_comp['Cum_LEC'] = df_comp['Sec_LEC'].cumsum()
df_comp['Gap_Real'] = df_comp['Cum_LEC'] - df_comp['Cum_HAM_Real']

# Paradas reales de referencia y parámetros
real_pits = (13, 30, 56)
UNDERCUT_GAIN_PER_LAP = 1.3
SANCTION_SECONDS = 5.0

# ---------------------------------------------------------
# 5. OPTIMIZACIÓN MULTIVARIABLE TRIPLE
# ---------------------------------------------------------
p1_range = [12, 13, 14]
p2_range = [29, 30, 31]
p3_range = [53, 54, 55, 56, 57]

all_combinations = list(itertools.product(p1_range, p2_range, p3_range))

results = {}
simulated_gaps = {}

for p1, p2, p3 in all_combinations:
    simulated_sec_ham = []
    
    delta_1 = p1 - real_pits[0]
    delta_2 = p2 - real_pits[1]
    delta_3 = p3 - real_pits[2]
    
    for idx, row in df_comp.iterrows():
        lap = row['LapNumber']
        base_time = row['Sec_HAM']
        sim_time = base_time
        
        if 10 <= lap < 25:
            if delta_1 < 0 and p1 <= lap < real_pits[0]:
                sim_time -= UNDERCUT_GAIN_PER_LAP
            elif delta_1 < 0 and lap >= real_pits[0]:
                sim_time += (abs(delta_1) * REAL_TYRE_DEGRADATION)
            elif delta_1 > 0 and real_pits[0] <= lap < p1:
                sim_time += UNDERCUT_GAIN_PER_LAP
                
        elif 25 <= lap < 45:
            if delta_2 < 0 and p2 <= lap < real_pits[1]:
                sim_time -= UNDERCUT_GAIN_PER_LAP
            elif delta_2 < 0 and lap >= real_pits[1]:
                sim_time += (abs(delta_2) * REAL_TYRE_DEGRADATION)
            elif delta_2 > 0 and real_pits[1] <= lap < p2:
                sim_time += UNDERCUT_GAIN_PER_LAP

        elif lap >= 45:
            if delta_3 < 0 and p3 <= lap < real_pits[2]:
                sim_time -= UNDERCUT_GAIN_PER_LAP
            elif delta_3 < 0 and lap >= real_pits[2]:
                sim_time += (abs(delta_3) * REAL_TYRE_DEGRADATION)
            elif delta_3 > 0 and real_pits[2] <= lap < p3:
                sim_time += UNDERCUT_GAIN_PER_LAP

        simulated_sec_ham.append(sim_time)
        
    cum_sim = pd.Series(simulated_sec_ham).cumsum()
    gap_sim = df_comp['Cum_LEC'].values - cum_sim.values
    
    combo_key = f"Pits({p1},{p2},{p3})"
    simulated_gaps[combo_key] = gap_sim
    results[combo_key] = gap_sim[-1] - SANCTION_SECONDS

best_combo_key = max(results, key=results.get)
best_margin = results[best_combo_key]

# ---------------------------------------------------------
# 6. DASHBOARD MEJORADO CON TELEMETRÍA AVANZADA DE NEUMÁTICOS
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9.5), gridspec_kw={'height_ratios': [2.2, 1.2]})

# --- PANEL 1: Evolución del Gap ---
ax1.plot(
    df_comp['LapNumber'], 
    df_comp['Gap_Real'], 
    label=f'Estrategia Real {real_pits}', 
    color=fastf1.plotting.get_driver_color(driver_a, session=session),
    linewidth=2.5
)

for key, gap_series in list(simulated_gaps.items())[:15]:
    ax1.plot(df_comp['LapNumber'], gap_series, color='gray', linestyle=':', alpha=0.2)

ax1.plot(
    df_comp['LapNumber'], 
    simulated_gaps[best_combo_key], 
    label=f'ÓPTIMA GLOBAL SIMULTÁNEA: {best_combo_key}', 
    color='lime', 
    linestyle='--', 
    linewidth=2.5
)

ax1.axhline(y=SANCTION_SECONDS, color='red', linestyle='-', label='Margen Requerido (+5s)')
ax1.axhline(y=0.0, color='white', linestyle='-', alpha=0.2)

ax1.set_title(
    f"Optimización Combinatoria de 3 Paradas Simultáneas: {driver_a} vs {driver_b}\n"
    f"Estrategia Óptima Encontrada: {best_combo_key} | Margen Final Neto: {best_margin:+.2f}s", 
    fontsize=13, fontweight='bold'
)
ax1.set_ylabel(f"Ventaja de {driver_a} sobre {driver_b} (s)")
ax1.legend(loc='upper left')
ax1.grid(True, linestyle="--", alpha=0.4)

# --- PANEL 2: Telemetría de Degradación por Compuesto Pirelli ---
compound_colors = {
    'SOFT': '#FF3333',     # Rojo Pirelli
    'MEDIUM': '#FFF200',   # Amarillo Pirelli
    'HARD': '#E0E0E0'      # Blanco Pirelli
}

compounds_used = ham_quick_laps['Compound'].unique()

for compound in compounds_used:
    if pd.isna(compound):
        continue
    
    comp_laps = ham_quick_laps[
        (ham_quick_laps['Compound'] == compound) & 
        (ham_quick_laps['TyreLife'].notnull())
    ].copy()
    
    if len(comp_laps) > 3:
        color = compound_colors.get(compound, 'cyan')
        
        ax2.scatter(
            comp_laps['TyreLife'], 
            comp_laps['Sec_Fuel_Corrected'], 
            color=color, 
            edgecolor='black',
            linewidth=0.5,
            alpha=0.7, 
            s=30, 
            label=f'Datos {compound}'
        )
        
        model = np.polyfit(comp_laps['TyreLife'], comp_laps['Sec_Fuel_Corrected'], 1)
        x_trend = np.linspace(comp_laps['TyreLife'].min(), comp_laps['TyreLife'].max(), 30)
        ax2.plot(
            x_trend, 
            model[0] * x_trend + model[1], 
            color=color, 
            linestyle='-', 
            linewidth=2,
            label=f'Deg. {compound}: +{model[0]:.3f} s/lap'
        )

ax2.set_title("Curvas de Degradación por Compuesto Pirelli (Corregidas por Combustible)", fontsize=11, fontweight='bold')
ax2.set_xlabel("Vida del Neumático (Vueltas de uso acumuladas)")
ax2.set_ylabel("Ritmo Corregido (s)")
ax2.legend(loc='upper left', ncol=2, fontsize=9)
ax2.grid(True, linestyle="--", alpha=0.4)

if not ham_quick_laps['Sec_Fuel_Corrected'].empty:
    y_min = ham_quick_laps['Sec_Fuel_Corrected'].min() - 0.5
    y_max = ham_quick_laps['Sec_Fuel_Corrected'].quantile(0.95) + 0.5
    ax2.set_ylim(y_min, y_max)

plt.tight_layout()

# ---------------------------------------------------------
# 7. EXPORTACIÓN Y RESUMEN EN CONSOLA (TOP 5)
# ---------------------------------------------------------
output_img = "f1_triple_pit_optimization.png"
plt.savefig(output_img, dpi=300)

df_results = pd.DataFrame(list(results.items()), columns=['Combinacion_Paradas', 'Margen_Neto_Sancion_s'])
df_results['Resultado'] = df_results['Margen_Neto_Sancion_s'].apply(lambda x: 'Mantiene P4' if x > 0 else 'Pierde P4')
df_results.sort_values(by='Margen_Neto_Sancion_s', ascending=False, inplace=True)
df_results.to_csv("matriz_optimizacion_triple.csv", index=False)

print("\n=================== TOP 5 MEJORES ESTRATEGIAS SIMULTÁNEAS ===================")
for idx, row in df_results.head(5).iterrows():
    is_best = "<-- MEJOR COMBINACIÓN GLOBAL" if row['Combinacion_Paradas'] == best_combo_key else ""
    print(f"{row['Combinacion_Paradas']}: Margen con sanción = {row['Margen_Neto_Sancion_s']:+.2f}s | {row['Resultado']} {is_best}")
print("=============================================================================\n")

plt.show()