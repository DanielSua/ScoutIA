# =============================================================================================================
# ARCHIVO: src/visuals/drawing.py
# DESCRIPCIÓN: Módulo de gráficos avanzados y mapeo espacial (Pitch Drawing).
#   Utiliza mplsoccer y matplotlib para renderizar canchas de fútbol 2D y visualizar:
#   1. Mapas de tiros (Shot Maps) con Goles Esperados (xG).
#   2. Redes de Pases (Pass Networks) mostrando conexiones y grosor según frecuencia.
#   3. Mapas de Voronoi Tácticos enfrentando estructuras ofensivas y defensivas.
# =============================================================================================================

# Importamos matplotlib para la generación de gráficos
import matplotlib
# Configuramos matplotlib para no usar interfaz gráfica (Agg), ideal para servidores web que solo guardan imágenes
matplotlib.use('Agg')
# Importamos pyplot para dibujar y configurar ejes, títulos y leyendas
import matplotlib.pyplot as plt
# Importamos Pitch y VerticalPitch de mplsoccer, librería especializada en graficar canchas de fútbol
from mplsoccer import Pitch, VerticalPitch
# Importamos pandas para manipular DataFrames con los datos de eventos
import pandas as pd
# Importamos numpy para cálculos matemáticos, arreglos y geometría
import numpy as np
# Importamos os para crear directorios y manejar rutas
import os
# Importamos create_engine de SQLAlchemy (aunque no se usa activamente en todas las funciones aquí)
from sqlalchemy import create_engine

# Aseguramos que la carpeta de imágenes de salida exista para no tener errores al guardar los gráficos
os.makedirs("output_images", exist_ok=True)

def plot_shot_map(player_name, shots_df, db_path='sqlite:///data/scoutia_stats.db'):
    """Dibuja un Mapa de Tiros con el xG representado por el tamaño del punto."""
    print(f"Graficando Mapa de Tiros para {player_name}...")
    
    # Si la columna 'player' no existe, es probable que esté en el índice, así que lo reseteamos
    if 'player' not in shots_df.columns:
        shots_df = shots_df.reset_index()
        
    # Verificación de seguridad por si aún no existe la columna
    if 'player' not in shots_df.columns:
        print("Error: La columna 'player' no se encontró en los datos de tiros.")
        return
        
    # Filtramos los tiros del jugador especificado (case-insensitive) y hacemos una copia
    player_shots = shots_df[shots_df['player'].str.contains(player_name, case=False, na=False)].copy()
    
    # Si el jugador no tiene tiros registrados, salimos de la función
    if player_shots.empty:
        print(f"No se encontraron tiros para {player_name}")
        return
    
    # Adaptación de coordenadas según la fuente de datos (Understat usa 0-1, mplsoccer statsbomb usa 120x80)
    if 'location_x' in player_shots.columns:
        player_shots['X_plot'] = player_shots['location_x'].astype(float) * 120
        player_shots['Y_plot'] = player_shots['location_y'].astype(float) * 80
        xg_col = 'xg'
    else:
        player_shots['X_plot'] = player_shots['X'].astype(float) * 120
        player_shots['Y_plot'] = player_shots['Y'].astype(float) * 80
        xg_col = 'xG'
    
    # Creamos una media cancha vertical orientada hacia la portería
    pitch = VerticalPitch(pitch_type='statsbomb', half=True, goal_type='box', pitch_color='#2c3e50', line_color='white')
    # Dibujamos la cancha en una figura de 8x8 pulgadas
    fig, ax = pitch.draw(figsize=(8, 8))
    
    # Filtramos los tiros que fueron gol y los que no lo fueron
    goals = player_shots[player_shots['result'] == 'Goal']
    misses = player_shots[player_shots['result'] != 'Goal']
    
    # Dibujamos los tiros fallados como cruces (X) rojas. El tamaño (s) escala con el xG.
    pitch.scatter(misses['X_plot'], misses['Y_plot'], s=misses[xg_col].astype(float)*500, edgecolors='white',
                  c='red', marker='X', alpha=0.6, ax=ax, label='Tiro Fallado (X)')
    # Dibujamos los goles como círculos (O) verdes lima. El tamaño (s) escala con el xG.
    pitch.scatter(goals['X_plot'], goals['Y_plot'], s=goals[xg_col].astype(float)*500, edgecolors='green',
                  c='lime', marker='o', alpha=0.9, ax=ax, label='Gol Anotado (O)')
    
    # Añadimos un título al gráfico
    plt.title(f"MAPA DE TIROS: {player_name}\n(El tamaño de la figura indica la probabilidad de Gol - xG)", color='white', size=14, pad=15)
    
    # --- Simbología (Leyenda) ---
    import matplotlib.lines as mlines
    # Creamos elementos gráficos (handles) manuales para la leyenda: un punto verde para gol y una cruz roja para fallo
    leg_goal = mlines.Line2D([], [], color='none', marker='o', markerfacecolor='lime', markeredgecolor='green', markersize=10, label='Gol Anotado')
    leg_fail = mlines.Line2D([], [], color='none', marker='X', markerfacecolor='red', markeredgecolor='white', markersize=10, label='Tiro Fallado')
    
    # Creamos puntos neutros de diferente tamaño para ilustrar visualmente la métrica xG en la leyenda
    leg_xg1 = mlines.Line2D([], [], color='none', marker='o', markerfacecolor='white', markeredgecolor='#222222', markersize=5, label='xG Bajo (~0.10)')
    leg_xg2 = mlines.Line2D([], [], color='none', marker='o', markerfacecolor='white', markeredgecolor='#222222', markersize=9, label='xG Medio (~0.40)')
    leg_xg3 = mlines.Line2D([], [], color='none', marker='o', markerfacecolor='white', markeredgecolor='#222222', markersize=15, label='xG Alto (~0.80)')

    # Renderizamos el recuadro de simbología en la esquina inferior derecha
    leg = ax.legend(handles=[leg_goal, leg_fail, leg_xg1, leg_xg2, leg_xg3], loc='lower right', 
                    facecolor='#2c3e50', edgecolor='white', labelcolor='white', 
                    title="Simbología (Prob. de Gol)", prop={'size': 9}, framealpha=0.9)
    # Estilizamos el título de la leyenda
    leg.get_title().set_color("white")
    leg.get_title().set_weight("bold")
    
    # Generamos la ruta de guardado segura reemplazando espacios con guiones bajos
    file_path = f"output_images/shot_map_{player_name.replace(' ', '_')}.png"
    # Guardamos la imagen
    plt.savefig(file_path, facecolor='#2c3e50', bbox_inches='tight')
    plt.close() # Cerramos la figura para liberar memoria
    print(f"Guardado: {file_path}")

def parse_loc(loc_str):
    """Convierte un string de coordenadas '[x, y]' en una lista de floats [x, y]."""
    try:
        s = str(loc_str).strip('[]')
        parts = s.split(',')
        return [float(parts[0]), float(parts[1])]
    except:
        return [np.nan, np.nan]

def plot_average_position_voronoi(match_id, df_events, team_name=None, phase='All'):
    """(Obsoleto/Solo Pruebas) Dibuja un Voronoi basado en las posiciones promedio reales en un partido."""
    print(f"Graficando Voronoi para {team_name} ({phase}) en el partido {match_id}...")
    df = df_events.copy()
    if team_name is None:
        team_name = df['team'].iloc[0]
        
    team_events = df[df['team'] == team_name].copy()
    
    # Filtramos por fase de posesión (Ataque vs Defensa)
    if phase == 'Attack':
        team_events = team_events[team_events['possession_team'] == team_name]
    elif phase == 'Defense':
        team_events = team_events[team_events['possession_team'] != team_name]
        
    # Extraemos solo los 11 jugadores titulares para no saturar el gráfico con suplentes
    top_11 = team_events.groupby('player').size().sort_values(ascending=False).head(11).index
    team_events = team_events[team_events['player'].isin(top_11)]
    
    # Parseamos las ubicaciones a coordenadas X e Y
    locs = team_events['location'].apply(parse_loc)
    team_events['x'] = locs.map(lambda lst: lst[0]).astype(float)
    team_events['y'] = locs.map(lambda lst: lst[1]).astype(float)
    
    clean_events = team_events.dropna(subset=['x', 'y'])
    avg_pos = clean_events.groupby('player')[['x', 'y']].mean().reset_index()
    
    if len(avg_pos) < 4:
        print("No hay suficientes jugadores para graficar Voronoi en esta fase.")
        return
        
    pitch = Pitch(pitch_type='statsbomb', pitch_color='#2c3e50', line_color='white')
    fig, ax = pitch.draw(figsize=(10, 7))
    
    teams_array = np.ones(len(avg_pos))
    team1, team2 = pitch.voronoi(avg_pos.x, avg_pos.y, teams_array)
    pitch.polygon(team1, ax=ax, fc='cornflowerblue', ec='white', lw=3, alpha=0.3)
        
    pitch.scatter(avg_pos.x, avg_pos.y, ax=ax, s=200, color='red', edgecolors='white', zorder=2)
    
    for i, row in avg_pos.iterrows():
        name_parts = str(row['player']).split()
        short_name = name_parts[-1] if name_parts else row['player']
        pitch.annotate(short_name, xy=(row['x'], row['y']-3), ax=ax, c='white', va='center', ha='center', size=11, zorder=3)
        
    plt.title(f"{team_name} - Voronoi ({phase})", color='white', size=16)
    file_path = f"output_images/voronoi_{team_name}_{phase}_{match_id}.png"
    plt.savefig(file_path, facecolor='#2c3e50', bbox_inches='tight')
    plt.close()
    print(f"Guardado: {file_path}")

def plot_pass_network(match_id, df_events, team_name=None, phase='Attack', opponent_name=None):
    """Genera la Red de Pases (Pass Network) con el grosor de las líneas indicando frecuencia."""
    print(f"Graficando Red de Pases para {team_name} ({phase}) en el partido {match_id}...")
    df = df_events.copy()
    if team_name is None: team_name = df['team'].iloc[0]
    
    # Descubrir el oponente automáticamente si no se proporcionó buscando el otro equipo en el DF
    if opponent_name is None:
        all_teams = df['team'].unique().tolist()
        opponent_name = [t for t in all_teams if t != team_name]
        opponent_name = opponent_name[0] if opponent_name else "Rival"
    
    team_events = df[df['team'] == team_name].copy()
    
    # Filtramos los eventos dependiendo de si queremos pases en ataque o en defensa
    if phase == 'Attack':
        team_events = team_events[team_events['possession_team'] == team_name]
    elif phase == 'Defense':
        team_events = team_events[team_events['possession_team'] != team_name]
        
    # Extraemos los 11 titulares reales (los primeros 11 jugadores distintos en aparecer cronológicamente)
    # Como el dataframe de StatsBomb está ordenado por tiempo, esto garantiza capturar la alineación inicial incluyendo al portero.
    top_11 = team_events['player'].dropna().unique()[:11]
    team_events = team_events[team_events['player'].isin(top_11)]
    
    # Filtramos solo los eventos de tipo Pase
    mask_pass = (team_events['type'] == 'Pass')
    passes = team_events[mask_pass].copy()
    
    if 'pass_recipient' not in passes.columns:
        print("No hay datos de 'pass_recipient' para crear la red de pases.")
        return None
        
    # Eliminamos pases donde falte el emisor o receptor
    passes = passes.dropna(subset=['player', 'pass_recipient'])
    # Filtramos los pases para que solo consideren interacciones entre los 11 titulares
    passes = passes[passes['pass_recipient'].isin(top_11)]
    
    # Parseamos las coordenadas
    locs = passes['location'].apply(parse_loc)
    passes['x'] = locs.map(lambda lst: lst[0]).astype(float)
    passes['y'] = locs.map(lambda lst: lst[1]).astype(float)
    
    # Calculamos la posición promedio desde donde cada jugador da sus pases
    avg_pos = passes.groupby('player')[['x', 'y']].mean()
    # Contamos la cantidad de pases entre cada par de jugadores
    pass_counts = passes.groupby(['player', 'pass_recipient']).size().reset_index(name='count')
    # Filtramos conexiones muy débiles (menos de 2 pases) para limpiar el gráfico
    pass_counts = pass_counts[pass_counts['count'] > 2] 
    
    # --- Datos de análisis ---
    # Encontramos al jugador que más pases recibió
    received = passes.groupby('pass_recipient').size().sort_values(ascending=False)
    top_receiver = received.index[0] if len(received) > 0 else "N/A"
    top_receiver_count = int(received.iloc[0]) if len(received) > 0 else 0
    
    # Encontramos al jugador que más pases dio
    given = passes.groupby('player').size().sort_values(ascending=False)
    top_passer = given.index[0] if len(given) > 0 else "N/A"
    top_passer_count = int(given.iloc[0]) if len(given) > 0 else 0
    
    # Identificamos la conexión más fuerte (el par de jugadores que más se pasó el balón)
    if len(pass_counts) > 0:
        strongest = pass_counts.loc[pass_counts['count'].idxmax()]
        strongest_pair = f"{strongest['player']} -> {strongest['pass_recipient']}"
        strongest_count = int(strongest['count'])
    else:
        strongest_pair = "N/A"
        strongest_count = 0
    
    # Calculamos la posición promedio del equipo en el eje X para determinar su zona de juego
    team_avg_x = avg_pos['x'].mean()
    if team_avg_x > 60:
        team_zone = "Zona ofensiva (campo rival)"
    elif team_avg_x > 40:
        team_zone = "Zona media"
    else:
        team_zone = "Zona defensiva (campo propio)"
    
    # Identificamos al jugador más avanzado y al más defensivo basado en su posición promedio X
    most_advanced = avg_pos['x'].idxmax() if len(avg_pos) > 0 else "N/A"
    most_defensive = avg_pos['x'].idxmin() if len(avg_pos) > 0 else "N/A"
    
    # --- Graficamos ---
    pitch = Pitch(pitch_type='statsbomb', pitch_color='#2c3e50', line_color='white')
    fig, ax = pitch.draw(figsize=(10, 7))
    
    # Dibujamos las líneas de pases iterando sobre la matriz de conteos
    for index, row in pass_counts.iterrows():
        try:
            # Obtenemos las coordenadas de inicio y fin desde las posiciones promedio
            x_start, y_start = avg_pos.loc[row['player'], 'x'], avg_pos.loc[row['player'], 'y']
            x_end, y_end = avg_pos.loc[row['pass_recipient'], 'x'], avg_pos.loc[row['pass_recipient'], 'y']
            # El grosor de la línea (lw) escala con la cantidad de pases
            pitch.lines(x_start, y_start, x_end, y_end, lw=row['count']*0.4, color='white', zorder=1, ax=ax, alpha=0.5)
        except KeyError:
            continue
            
    # Dibujamos los puntos rojos que representan la posición promedio de cada jugador
    pitch.scatter(avg_pos.x, avg_pos.y, s=300, color='red', edgecolors='white', lw=1.5, zorder=2, ax=ax)
    
    # Añadimos los nombres de los jugadores debajo de cada punto
    for player, row in avg_pos.iterrows():
        short_name = str(player).split()[-1]
        pitch.annotate(short_name, xy=(row['x'], row['y']-3), va='center', ha='center', color='white', size=10, zorder=3, ax=ax)
    
    # Título descriptivo principal
    fig.text(0.515, 0.97, f"RED DE PASES: {team_name} vs {opponent_name}", size=16, ha="center", color="white", weight='bold')
    fig.text(0.515, 0.94, "Posiciones promedio y frecuencia de pases entre titulares", size=10, ha="center", color="#AAAAAA")
    
    # Simbología inferior
    fig.text(0.515, 0.01, "Grosor de linea = Frecuencia de pases  |  Punto rojo = Posicion promedio del jugador", 
             size=9, ha="center", color="#888888")
        
    file_path = f"output_images/pass_network_{team_name}_{phase}_{match_id}.png"
    plt.savefig(file_path, facecolor='#2c3e50', bbox_inches='tight')
    plt.close()
    print(f"Guardado: {file_path}")
    
    # --- Mapeo de Posiciones Tácticas Espaciales ---
    def get_position_name(x, y):
        """Traduce coordenadas matemáticas a posiciones tácticas nominales (X: profundidad 0-120, Y: amplitud 0-80)."""
        if y < 25:
            carril = "Banda Derecha"
        elif y > 55:
            carril = "Banda Izquierda"
        else:
            carril = "Central"
            
        if x < 20:
            return "Portero" if carril == "Central" else f"Lateral Defensivo ({carril})"
        elif x < 45:
            return "Defensa Central / Pivote" if carril == "Central" else f"Lateral ({carril})"
        elif x < 70:
            return "Mediocentro" if carril == "Central" else f"Interior / Carrilero ({carril})"
        elif x < 90:
            return "Mediapunta" if carril == "Central" else f"Extremo ({carril})"
        else:
            return "Delantero Centro" if carril == "Central" else f"Extremo Profundo ({carril})"

    def get_tactical_desc(player_name):
        """Retorna la descripción táctica basada en la posición promedio de un jugador."""
        if player_name == "N/A" or player_name not in avg_pos.index: return "N/A"
        px, py = avg_pos.loc[player_name, 'x'], avg_pos.loc[player_name, 'y']
        return get_position_name(px, py)

    # Retornamos los metadatos de análisis al agente para que genere el insight narrativo
    return {
        'path': file_path,
        'total_passes': len(passes),
        'top_receiver': f"{top_receiver} ({get_tactical_desc(top_receiver)})",
        'top_receiver_count': top_receiver_count,
        'top_passer': f"{top_passer} ({get_tactical_desc(top_passer)})",
        'top_passer_count': top_passer_count,
        'strongest_pair': strongest_pair,
        'strongest_count': strongest_count,
        'team_zone': team_zone,
        'most_advanced': f"{most_advanced} ({get_tactical_desc(most_advanced)})",
        'most_defensive': f"{most_defensive} ({get_tactical_desc(most_defensive)})",
        'team_avg_x': round(team_avg_x, 1)
    }

def _distribute_players_y(n, y_min=8, y_max=72):
    """Distribuye n jugadores equidistantemente en el ancho de la cancha (Eje Y)."""
    if n == 1:
        return [40.0]  # Centro absoluto
    elif n == 2:
        return [25.0, 55.0]  # Centrados para líneas de 2 (no en las bandas extremas)
    return list(np.linspace(y_min, y_max, n))

def _parse_structure(structure_str):
    """Parsea una estructura textual como '4-4-2' a lista de enteros [4, 4, 2]."""
    return [int(x) for x in structure_str.strip().split('-')]

def plot_voronoi_tactical(team_atk_name, struct_atk_str, team_def_name, struct_def_str):
    """
    Genera un mapa de Voronoi táctico enfrentando la estructura ofensiva de un equipo
    contra la estructura defensiva de otro.
    
    Args:
        team_atk_name: Nombre del equipo atacante
        struct_atk_str: Estructura ofensiva (ej: "3-2-5")
        team_def_name: Nombre del equipo defensor
        struct_def_str: Estructura defensiva (ej: "4-4-2")
    
    Returns:
        dict con 'path' y metadatos para inyección interactiva en frontend y análisis
    """
    from scipy.spatial import Voronoi
    
    print(f"Graficando Voronoi Táctico: {team_atk_name} ({struct_atk_str}) vs {team_def_name} ({struct_def_str})...")
    
    # Parseamos las estructuras a listas de números de jugadores por línea
    struct_atk = _parse_structure(struct_atk_str)
    struct_def = _parse_structure(struct_def_str)
    
    # --- Posicionar jugadores atacantes (campo izquierdo → derecho, GK en X≈5) ---
    atk_positions = []
    # Posición estática del Portero (GK)
    atk_positions.append((5.0, 40.0))
    
    # Líneas de campo: defensas→medios→delanteros avanzando hacia la portería rival (eje X)
    atk_x_positions = []
    n_lines = len(struct_atk)
    if n_lines == 3:
        atk_x_positions = [52, 70, 90]
    elif n_lines == 4:
        atk_x_positions = [50, 62, 76, 92]
    elif n_lines == 2:
        atk_x_positions = [55, 85]
    else:
        atk_x_positions = list(np.linspace(50, 92, n_lines))
    
    # Asignamos las coordenadas Y para cada jugador en la línea
    for i, n_players in enumerate(struct_atk):
        x = atk_x_positions[i]
        ys = _distribute_players_y(n_players)
        for y in ys:
            atk_positions.append((x, y))
    
    # --- Posicionar jugadores defensores (replegados en su mitad, GK en X≈115) ---
    def_positions = []
    # Portero defensor
    def_positions.append((115.0, 40.0))
    
    # Líneas: defensas (más cerca del GK) → medios → delanteros (más adelantados) (eje X invertido)
    def_x_positions = []
    n_lines_d = len(struct_def)
    if n_lines_d == 3:
        def_x_positions = [97, 82, 68]
    elif n_lines_d == 4:
        def_x_positions = [100, 88, 76, 66]
    elif n_lines_d == 2:
        def_x_positions = [95, 72]
    else:
        def_x_positions = list(np.linspace(100, 66, n_lines_d))
    
    for i, n_players in enumerate(struct_def):
        x = def_x_positions[i]
        ys = _distribute_players_y(n_players)
        for y in ys:
            def_positions.append((x, y))
    
    # Convertimos las listas de coordenadas a matrices (arrays) de numpy
    atk_pts = np.array(atk_positions)
    def_pts = np.array(def_positions)
    # Fusionamos todos los puntos para calcular el diagrama de Voronoi global
    all_pts = np.vstack([atk_pts, def_pts])
    n_atk = len(atk_pts) # Cantidad de atacantes para colorear después
    
    # --- Dibujar cancha ---
    pitch = Pitch(pitch_type='statsbomb', pitch_color='#1a1a2e', line_color='#e0e0e0', linewidth=1.5)
    fig, ax = pitch.draw(figsize=(12, 8))
    
    # --- Calcular Voronoi ---
    # Agregamos puntos "fantasma" muy lejos en los bordes para que los polígonos no se extiendan al infinito
    border_pts = np.array([
        [-10, -10], [-10, 40], [-10, 90],
        [130, -10], [130, 40], [130, 90],
        [60, -10], [60, 90],
        [-10, -10], [130, -10],
        [-10, 90], [130, 90]
    ])
    extended_pts = np.vstack([all_pts, border_pts])
    
    try:
        # SciPy calcula la teselación de Voronoi (divide el espacio basado en la proximidad a los puntos)
        vor = Voronoi(extended_pts)
    except Exception as e:
        print(f"Fallo en el cálculo de Voronoi: {e}")
        return None
    
    # Definimos los colores corporativos para atacantes y defensores
    color_atk = '#00CED1'   # Turquesa brillante
    color_def = '#CD853F'   # Arena/Marrón
    
    # Dibujamos iterativamente cada polígono de Voronoi calculado
    for idx in range(len(all_pts)):
        region_idx = vor.point_region[idx]
        region = vor.regions[region_idx]
        
        # Ignoramos regiones vacías o infinitas (-1)
        if not region or -1 in region:
            continue
        
        # Obtenemos los vértices que componen este polígono
        polygon = np.array([vor.vertices[v] for v in region])
        
        # Recortamos los vértices al tamaño estricto de la cancha (StatsBomb: X=0-120, Y=0-80)
        polygon[:, 0] = np.clip(polygon[:, 0], 0, 120)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, 80)
        
        # Asignamos el color dependiendo de a qué equipo pertenece el jugador
        if idx < n_atk:
            color = color_atk
        else:
            color = color_def
        
        # Rellenamos el polígono de manera semitransparente con borde blanco para destacar las zonas
        ax.fill(*zip(*polygon), alpha=0.30, fc=color, ec='white', lw=1.5)
    
    # --- Dibujar las fichas de los jugadores sobre los polígonos ---
    # Atacantes
    pitch.scatter(atk_pts[:, 0], atk_pts[:, 1], s=180, color=color_atk, 
                  edgecolors='white', lw=1.5, zorder=5, ax=ax)
    # Defensores
    pitch.scatter(def_pts[:, 0], def_pts[:, 1], s=180, color=color_def, 
                  edgecolors='white', lw=1.5, zorder=5, ax=ax)
    
    # Añadimos la etiqueta 'GK' (Goalkeeper) para los porteros de ambos equipos
    ax.text(5, 33, "GK", color='white', ha='center', fontsize=8, fontweight='bold', zorder=6)
    ax.text(115, 33, "GK", color='white', ha='center', fontsize=8, fontweight='bold', zorder=6)
    
    # --- Títulos y simbología estática ---
    fig.text(0.515, 0.97, f"VORONOI: {team_atk_name} (Ataque) vs {team_def_name} (Defensa)", 
             size=16, ha="center", color="white", weight='bold')
    fig.text(0.515, 0.94, f"Estructura {struct_atk_str} vs {struct_def_str}", 
             size=11, ha="center", color="#AAAAAA")
             
    # Leyenda visual
    fig.text(0.06, 0.91, f"■ {team_atk_name} ({struct_atk_str})", color=color_atk, size=12, weight='bold')
    fig.text(0.72, 0.91, f"■ {team_def_name} ({struct_def_str})", color=color_def, size=12, weight='bold')
    fig.text(0.515, 0.01, "Cada zona coloreada = Area de influencia del jugador mas cercano (Diagrama de Voronoi)", 
             size=9, ha="center", color="#888888")
    
    # Guardado seguro
    safe_atk = team_atk_name.replace(' ', '_')
    safe_def = team_def_name.replace(' ', '_')
    file_path = f"output_images/voronoi_{safe_atk}_vs_{safe_def}.png"
    plt.savefig(file_path, facecolor='#1a1a2e', bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Guardado: {file_path}")
    
    # --- Datos analíticos para el Motor de IA ---
    # Contamos cuántos jugadores tiene cada equipo en el mediocampo (Zona X entre 50 y 85 aprox)
    atk_central = sum(1 for p in atk_positions if 50 <= p[0] <= 75)
    def_central = sum(1 for p in def_positions if 65 <= p[0] <= 85)
    
    # Retornamos todo el JSON, incluyendo los puntos ('atk_pts', etc.) que app.js capturará
    # para inyectar el canvas interactivo
    return {
        'path': file_path,
        'team_atk': team_atk_name,
        'team_def': team_def_name,
        'struct_atk': struct_atk_str,
        'struct_def': struct_def_str,
        'atk_total_players': len(atk_positions),
        'def_total_players': len(def_positions),
        'atk_in_midfield': atk_central,
        'def_in_midfield': def_central,
        # Exportamos las matrices de puntos crudas para el frontend en JS (D3.js)
        'atk_pts': atk_positions,
        'def_pts': def_positions,
        'atk_color': color_atk,
        'def_color': color_def
    }


def build_visuals_test():
    """Prueba manual de ejecución para generar los gráficos sin pasar por la interfaz web."""
    try:
        parquet_path = "data/events/understat/Understat_Shots_2324.parquet"
        shots_df = pd.read_parquet(parquet_path)
        plot_shot_map("Erling Haaland", shots_df)
    except Exception as e:
        print(f"Error al probar mapas de tiros: {e}")
        
    try:
        sb_path = "data/events/statsbomb/SB_3869151_events.parquet"
        sb_df = pd.read_parquet(sb_path)
        # Prueba Fase de Ataque
        plot_average_position_voronoi("3869151", sb_df, team_name="Argentina", phase="Attack")
        plot_pass_network("3869151", sb_df, team_name="Argentina", phase="Attack")
        
        # Prueba Fase Defensiva (Solo Voronoi)
        plot_average_position_voronoi("3869151", sb_df, team_name="Argentina", phase="Defense")
    except Exception as e:
        print(f"Error al probar Voronoi o Pases: {e}")

# Bloque de ejecución
if __name__ == "__main__":
    build_visuals_test()
