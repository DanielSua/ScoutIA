# Importamos pandas para la manipulación y análisis de datos tabulares (DataFrames)
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Importamos stats de scipy para calcular percentiles estadísticos
import scipy.stats as stats
# Importamos os para interactuar con el sistema de archivos
import os
# Importamos la clase Radar de la librería mplsoccer para dibujar los polígonos
from mplsoccer import Radar

# Nos aseguramos de que el directorio donde se guardarán las imágenes exista
os.makedirs('output_images', exist_ok=True)

def plot_radar_comparison(player1, player2=None, metrics=None, labels_es=None, dataset_path='data/raw/fifa_fbref_2324.csv'):
    # Imprimimos en consola qué jugadores se están comparando
    print(f"Generating Radar: {player1} {'vs ' + player2 if player2 else '(Single)'}...")
        
    # Intentamos cargar los datos de la temporada 23-24 (Top 5 Ligas)
    try:
        df = pd.read_csv(dataset_path, low_memory=False)
        df = df.fillna(0)
    except Exception as e:
        print(f"Error loading FBref DB: {e}")
        return
        
    # Buscamos al jugador 1 por nombre corto o completo
    p1_row = df[df['short_name'].str.contains(player1, case=False, na=False)]
    if p1_row.empty:
        p1_row = df[df['player'].str.contains(player1, case=False, na=False)]
    if p1_row.empty:
        print(f"Player {player1} not found in the FBref Database.")
        return None
        
    p1_row = p1_row.iloc[0]
    
    # --- 7 estadísticas por posición ---
    # Auto-selección de métricas por Posición si el usuario no las dio
    if metrics is None:
        pos = str(p1_row['pos'])   # FIX: era 'Pos' (mayúscula), la columna real es 'pos'
        if 'GK' in pos:
            metrics = [
                'Per 90 Minutes_Performance_Saves',    # Atajadas por 90 min
                'Per 90 Minutes_Performance_CS',       # Porterías a cero por 90 min
                'Per 90 Minutes_Performance_SoTA',     # Tiros a puerta recibidos
                'Per 90 Minutes_Penalty Kicks_PKsv',   # Penales atajados
                'Per 90 Minutes_Long_Cmp',             # Pases largos completados
                'Per 90 Minutes_Total_Cmp',            # Pases totales completados
                'Per 90 Minutes_PrgP',                 # Pases progresivos
            ]
        elif 'DF' in pos:
            metrics = [
                'Per 90 Minutes_Tackles_Tkl',          # Entradas realizadas
                'Per 90 Minutes_Int',                  # Intercepciones
                'Per 90 Minutes_Clr',                  # Despejes
                'Per 90 Minutes_Blocks_Blocks',        # Bloqueos
                'Per 90 Minutes_Challenges_Tkl',       # Duelos defensivos ganados
                'Per 90 Minutes_Total_Cmp',            # Pases completados
                'Per 90 Minutes_PrgP',                 # Pases progresivos
            ]
        elif 'MF' in pos:
            metrics = [
                'Per 90 Minutes_Total_Cmp',            # Pases completados
                'Per 90 Minutes_KP',                   # Pases clave (Key Passes)
                'Per 90 Minutes_PrgP',                 # Pases progresivos
                'Per 90 Minutes_PrgC',                 # Conducciones progresivas
                'Per 90 Minutes_Tackles_Tkl',          # Entradas
                'Per 90 Minutes_xG+xAG',              # xG + xAsistencias esperadas
                'Per 90 Minutes_Ast',                  # Asistencias
            ]
        else:  # FW
            metrics = [
                'Per 90 Minutes_Gls',                  # Goles
                'Per 90 Minutes_xG',                   # Goles esperados (xG)
                'Per 90 Minutes_Ast',                  # Asistencias
                'Per 90 Minutes_Expected_xA',          # Asistencias esperadas (xA)
                'Per 90 Minutes_npxG',                 # xG sin penales
                'Per 90 Minutes_PrgC',                 # Conducciones progresivas
                'Per 90 Minutes_Performance_SoTA',     # Tiros a puerta
            ]

    is_comparison = player2 is not None and str(player2).strip() != ""
    
    if is_comparison:
        p2_row = df[df['short_name'].str.contains(player2, case=False, na=False)]
        if p2_row.empty:
            p2_row = df[df['player'].str.contains(player2, case=False, na=False)]
        if p2_row.empty:
            print(f"Player {player2} not found in the FBref Database.")
            return None
        p2_row = p2_row.iloc[0]
    
    p1_values_raw = []
    p1_values_pct = []
    p2_values_raw = []
    p2_values_pct = []
    
    # Etiquetas para los vértices del radar:
    # Si se proporcionaron labels en español, las usamos directamente
    # Si no, limpiamos los nombres del dataset para hacerlos legibles
    if labels_es and len(labels_es) == len(metrics):
        params = labels_es
    else:
        params = [m.replace('Per 90 Minutes_', '').replace('Standard_', '').replace('Performance_', '').replace('Expected_', '').replace('Penalty Kicks_', '') for m in metrics]
    
    # Iteramos sobre cada métrica para calcular percentiles
    for m in metrics:
        if m not in df.columns:
            print(f"Metric {m} not found in dataset!")
            return
            
        all_values = df[m].astype(float)
        
        # Extraemos el valor bruto y percentil del jugador 1
        v1 = float(p1_row[m])
        p1_values_raw.append(round(v1, 2))  # FIX: antes no se llenaba, causando IndexError
        pct1 = stats.percentileofscore(all_values, v1, kind='weak')
        p1_values_pct.append(int(pct1))
        
        if is_comparison:
            v2 = float(p2_row[m])
            p2_values_raw.append(round(v2, 2))
            pct2 = stats.percentileofscore(all_values, v2, kind='weak')
            p2_values_pct.append(int(pct2))
        
    # Construimos el radar con rango 0-100 (percentiles)
    low = [0] * len(metrics)
    high = [100] * len(metrics)
    
    radar = Radar(params, low, high, round_int=[False]*len(metrics),
                  num_rings=4, ring_width=1, center_circle_radius=1)
                  
    fig, ax = radar.setup_axis(figsize=(10, 10.5), facecolor='#222222')
    rings_inner = radar.draw_circles(ax=ax, facecolor='#28252c', edgecolor='#39353f')
    
    # --- Colores mejorados para máximo contraste ---
    # Individual: Verde Neón elegante
    # Comparativo: Verde Neón (#00FF87) vs Magenta (#FF1E56) → máximo contraste sobre fondo oscuro
    color_p1 = '#00FF87' if is_comparison else '#1A78CF'
    color_p2 = '#FF1E56'
    
    # Dibujamos el polígono del Player 1
    radar_output1 = radar.draw_radar(p1_values_pct, ax=ax, 
                                     kwargs_radar={'facecolor': color_p1, 'alpha': 0.45},
                                     kwargs_rings={'edgecolor': '#EBEBE9'})
    vertices1 = radar_output1[2]
    # Dibujamos puntos (vértices) en las puntas del polígono para marcar claramente dónde llega
    ax.scatter(vertices1[:, 0], vertices1[:, 1], c=color_p1, s=40, zorder=3)
                                     
    if is_comparison:
        # Dibujamos el polígono del Player 2
        radar_output2 = radar.draw_radar(p2_values_pct, ax=ax, 
                                         kwargs_radar={'facecolor': color_p2, 'alpha': 0.45},
                                         kwargs_rings={'edgecolor': '#EBEBE9'})
        vertices2 = radar_output2[2]
        # Dibujamos puntos (vértices) en las puntas del polígono
        ax.scatter(vertices2[:, 0], vertices2[:, 1], c=color_p2, s=40, zorder=3)
                                     
    # Nombres de las métricas en los bordes del radar
    texts = radar.draw_param_labels(ax=ax, fontsize=10, color='#F2F2F2', weight='bold')

    # --- Etiquetas con valor + percentil en cajas (cuadros) ---
    import numpy as np
    tangent_offset = 2.2  # Separación tangencial desde el nombre de la estadística para evitar traslape

    for i, t in enumerate(texts):
        # Obtenemos la posición exacta donde mplsoccer dibujó el nombre de la estadística (en el anillo exterior)
        x, y = t.get_position()
        norm = np.hypot(x, y)
        if norm == 0: norm = 1
        ux, uy = x/norm, y/norm
        
        # Vector TANGENTE (perpendicular al radial): rotar 90 grados
        tx, ty = -uy, ux
        
        if is_comparison:
            # Posicionamos los cuadros de P1 y P2 a los lados de la estadística (desplazamiento tangencial)
            # Esto garantiza que NUNCA se traslapen con la circunferencia ni con la etiqueta central
            x1_off = x + tx * tangent_offset
            y1_off = y + ty * tangent_offset
            x2_off = x - tx * tangent_offset
            y2_off = y - ty * tangent_offset
            
            txt1 = f"{p1_values_raw[i]}\n(P{p1_values_pct[i]})"
            ax.text(x1_off, y1_off, txt1, color='white', ha='center', va='center', fontsize=10,
                    bbox=dict(facecolor=color_p1, edgecolor='#222222', boxstyle='round,pad=0.4', alpha=0.85),
                    zorder=10)
            
            txt2 = f"{p2_values_raw[i]}\n(P{p2_values_pct[i]})"
            ax.text(x2_off, y2_off, txt2, color='white', ha='center', va='center', fontsize=10,
                    bbox=dict(facecolor=color_p2, edgecolor='#222222', boxstyle='round,pad=0.4', alpha=0.85),
                    zorder=10)
        else:
            # Radar individual: cuadro encima exactamente en el vértice (como en el radar original de Rodri)
            vert = vertices1[i]
            txt = f"{p1_values_raw[i]}\n(P{p1_values_pct[i]})"
            ax.text(vert[0], vert[1], txt, color='white', ha='center', va='center', fontsize=11,
                    bbox=dict(facecolor='#1A78CF', edgecolor='#222222', boxstyle='round,pad=0.4', alpha=0.85),
                    zorder=10)

    # --- Títulos y simbología ---
    if is_comparison:
        fig.text(0.515, 0.97, f"{player1} vs {player2}", size=18, ha="center", color="#F2F2F2", weight='bold')
        fig.text(0.515, 0.94, "Valores por 90 min (Percentil vs Top 5 Ligas 23-24)", size=11, ha="center", color="#AAAAAA")
        # Leyenda: nombres más abajo y más pegados a los extremos izquierdo/derecho
        fig.text(0.04, 0.91, f"■ {player1}", color=color_p1, size=13, weight='bold')
        fig.text(0.78, 0.91, f"■ {player2}", color=color_p2, size=13, weight='bold')
        # Simbología inferior
        fig.text(0.515, 0.02, "Valor = Dato real por 90 min  |  (P##) = Percentil vs todos los jugadores de Top 5 Ligas", 
                 size=9, ha="center", color="#888888")
        file_path = f"output_images/compare_{player1.replace(' ', '_')}_vs_{player2.replace(' ', '_')}.png"
    else:
        fig.text(0.515, 0.97, f"RADAR: {player1}", size=18, ha="center", color="#F2F2F2", weight='bold')
        fig.text(0.515, 0.94, "Valores por 90 min (Percentil vs Top 5 Ligas 23-24)", size=11, ha="center", color="#1A78CF")
        # Simbología inferior
        fig.text(0.515, 0.02, "Valor = Dato real por 90 min  |  (P##) = Percentil vs todos los jugadores de Top 5 Ligas", 
                 size=9, ha="center", color="#888888")
        file_path = f"output_images/radar_{player1.replace(' ', '_')}.png"
    
    fig.savefig(file_path, facecolor="#222222", bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {file_path}")
    
    # --- Retornamos datos para que el agente analice ---
    if not is_comparison:
        # Radar individual: retornamos percentiles y valores crudos
        return {
            'path': file_path, 
            'percentiles': dict(zip(params, p1_values_pct)),
            'values': dict(zip(params, p1_values_raw))
        }
    else:
        # Comparativo: retornamos percentiles Y valores de AMBOS jugadores
        return {
            'path': file_path,
            'p1_name': player1,
            'p2_name': player2,
            'p1_percentiles': dict(zip(params, p1_values_pct)),
            'p2_percentiles': dict(zip(params, p2_values_pct)),
            'p1_values': dict(zip(params, p1_values_raw)),
            'p2_values': dict(zip(params, p2_values_raw))
        }

# Bloque de ejecución principal para pruebas manuales si ejecutamos directamente este archivo
if __name__ == '__main__':
    # Imprimimos mensaje de inicio de prueba
    print("--- Testing FBref Comparison Radar ---")
    
    # Ejemplo Dinámico: El usuario final puede inyectar cuantas métricas FBref quiera a esta lista en el futuro!
    my_metrics = [
        'Per 90 Minutes_Gls',
        'Per 90 Minutes_Ast',
        'Per 90 Minutes_xG',
        'Per 90 Minutes_PrgC',
        'Per 90 Minutes_PrgP',
        'Per 90 Minutes_Tackles_TklW'
    ]
    # Ejecutamos la gráfica con dos jugadores fijos de prueba y métricas predefinidas
    plot_radar_comparison('Bukayo Saka', 'Martin Ødegaard', metrics=my_metrics)
