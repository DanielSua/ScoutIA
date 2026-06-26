# Importamos la librería os para interactuar con el sistema operativo
import os
# Importamos numpy para cálculos de distancia euclidiana en el clustering
import numpy as np
# Importamos StandardScaler para normalizar estadísticas antes de comparar jugadores
from sklearn.preprocessing import StandardScaler
# Importamos pandas como pd para análisis y manipulación estructurada de datos (DataFrames)
import pandas as pd
import difflib
import unicodedata
# Importamos scipy.stats para calcular percentiles de rendimiento de jugadores
import scipy.stats as scipy_stats
# Importamos List de typing para indicar los tipos de datos en la documentación de las funciones
from typing import List

# Importamos las herramientas gráficas originales desde nuestro propio módulo
# Importamos funciones para mapa de tiros, voronoi y red de pases
from src.visuals.drawing import plot_shot_map, plot_average_position_voronoi, plot_pass_network, plot_voronoi_tactical
# Importamos la función que dibuja el gráfico de radar comparativo
from src.visuals.pizza import plot_radar_comparison
# Importamos el módulo de datos de equipos para clasificaciones, estadísticas y rankings
from src.data.team_data import (
    get_league_standings, get_team_info, get_all_teams, get_available_leagues,
    resolve_league_name, get_league_teams, get_team_full_stats,
    get_league_ranking_by_stat, search_team_suggestions, get_available_stats_es
)


# =============================================================================================================
# FUNCIÓN PRINCIPAL DE BÚSQUEDA DE SUSTITUTOS TÁCTICOS
# Calcula distancia euclidiana directamente sobre las estadísticas reales normalizadas
# del CSV fifa_fbref_2324.csv, agrupando por posición para comparaciones justas.
# Siempre devuelve 20 opciones con contexto de equipo y conclusión por perfil.
# =============================================================================================================

# Umbrales de similitud calibrados con datos reales de 1880 jugadores usando 69 stats Per 90
# (Promedio entre FW/MF/DF: P25~11.7, P50~13.8, P75~15.7)
# Se usan internamente para traducir la distancia numérica a lenguaje natural
SIMILITUD_UMBRALES = {
    'muy_similar': 8.0,       # < 8.0: el jugador es estadísticamente muy parecido
    'similar': 12.0,          # 8.0-12.0: el jugador tiene un perfil comparable
    'moderadamente': 16.0,    # 12.0-16.0: hay diferencias notables pero el perfil es cercano
}                             # > 16.0: poco similar — las restricciones de búsqueda limitan opciones


def _clasificar_similitud(distancia):
    """
    Traduce la distancia euclidiana a una etiqueta en lenguaje natural.
    El usuario NUNCA ve el número, solo la etiqueta amigable.
    """
    if distancia <= SIMILITUD_UMBRALES['muy_similar']:
        return "Perfil muy similar"
    elif distancia <= SIMILITUD_UMBRALES['similar']:
        return "Perfil similar"
    elif distancia <= SIMILITUD_UMBRALES['moderadamente']:
        return "Perfil moderadamente similar"
    else:
        return "Perfil poco similar"


def _categorizar_jugador(edad, valor):
    """
    Clasifica a un jugador en una de las 4 categorías de mercado/perfil.
    """
    if edad < 23.5 and valor < 40_000_000:
        return 'Joven Promesa'
    if valor >= 40_000_000:
        return 'Estrella Consolidada'
    if 23.5 <= edad <= 32.5 and valor < 40_000_000:
        return 'Consolidado Low Cost'
    if edad > 32.5:
        return 'Veterano'
    return 'Consolidado Low Cost'


def _get_player_stats_str_es(row, pos):
    """
    Genera un string con las estadísticas clave de un jugador en español,
    adaptadas a su posición.
    """
    def g(col):
        try:
            val = float(row.get(col, 0))
            return f"{val:.2f}" if not pd.isna(val) else "0.00"
        except:
            return "0.00"

    if pos == 'GK':
        return (f"Atajadas: {g('Per 90 Minutes_Performance_Saves')} | "
                f"Porterías a Cero: {g('Per 90 Minutes_Performance_CS')} | "
                f"Pases Completados: {g('Per 90 Minutes_Total_Cmp')}")
    elif pos == 'DF':
        return (f"Entradas: {g('Per 90 Minutes_Tackles_Tkl')} | "
                f"Intercepciones: {g('Per 90 Minutes_Int')} | "
                f"Despejes: {g('Per 90 Minutes_Clr')} | "
                f"Pases Completados: {g('Per 90 Minutes_Total_Cmp')}")
    elif pos == 'MF':
        return (f"Pases Completados: {g('Per 90 Minutes_Total_Cmp')} | "
                f"Pases Clave: {g('Per 90 Minutes_KP')} | "
                f"Entradas: {g('Per 90 Minutes_Tackles_Tkl')} | "
                f"xG + xA: {g('Per 90 Minutes_xG+xAG')}")
    else:
        return (f"Goles: {g('Per 90 Minutes_Gls')} | "
                f"xG: {g('Per 90 Minutes_xG')} | "
                f"Asistencias: {g('Per 90 Minutes_Ast')} | "
                f"Pases Clave: {g('Per 90 Minutes_KP')}")


def _get_team_context_brief(club_name):
    """
    Genera un string breve con el contexto del equipo para listas de sustitutos.
    """
    try:
        info = get_team_info(club_name)
        if not info:
            return ""
        pos = info.get('position', '?')
        league = info.get('league', '?')
        formation = info.get('common-formation', '?')
        poss = info.get('ball_possession', '?')
        return f"{pos}o en {league}, Formación {formation}, Posesión {poss}"
    except:
        return ""


# Alias de ligas para resolver nombres en español o abreviados
LEAGUE_ALIASES_PLAYER = {
    'premier': 'Premier League', 'premier league': 'Premier League', 'inglaterra': 'Premier League',
    'la liga': 'La Liga', 'liga': 'La Liga', 'españa': 'La Liga',
    'serie a': 'Serie A', 'italia': 'Serie A',
    'bundesliga': 'Bundesliga', 'alemania': 'Bundesliga',
    'ligue 1': 'Ligue 1', 'francia': 'Ligue 1',
    'eredivisie': 'Eredivisie', 'holanda': 'Eredivisie',
    'liga portugal': 'Liga Portugal', 'portugal': 'Liga Portugal',
    'super lig': 'Super Lig', 'turquia': 'Super Lig', 'turquía': 'Super Lig',
    'mls': 'Major League Soccer', 'major league soccer': 'Major League Soccer',
}

TOP_5_LEAGUES = ['Premier League', 'La Liga', 'Serie A', 'Bundesliga', 'Ligue 1']


def get_similar_players(player_name: str, category: str = 'all',
                        min_age: float = None, max_age: float = None,
                        min_value: float = None, max_value: float = None,
                        leagues: str = 'all', limit: int = None) -> str:
    """
    Busca los 20 jugadores más similares a uno dado usando distancia euclidiana
    sobre estadísticas reales normalizadas (Per 90 min) de fifa_fbref_2324.csv.

    Parámetros:
    - player_name (str): Nombre del jugador objetivo
    - category (str): Filtro por perfil ('joven', 'estrella consolidada', etc. o 'all')
    - min_age/max_age (float): Rango de edad para filtrar
    - min_value/max_value (float): Rango de valor de mercado en euros
    - leagues (str): Ligas separadas por coma, o 'all' para Top 5
    - limit (int): Reservado para compatibilidad (siempre 20)

    Retorna:
    String con los 20 sustitutos, similitud, stats y contexto de equipo.
    """
    try:
        # Validamos entrada
        if not player_name or str(player_name).strip() == '':
            return "ERROR: Debes proporcionar el nombre de un jugador."

        # Cargamos el dataset y preparamos los datos
        df = pd.read_csv('data/raw/fifa_fbref_2324.csv', low_memory=False)
        df = df.fillna(0)
        df = df.sort_values(by='Playing Time_Min', ascending=False).drop_duplicates(subset=['player'])
        df = df[df['Playing Time_Min'] >= 450].copy()

        # Buscamos al jugador objetivo con la función reutilizable
        row_target, error = _find_player_row(df, player_name)
        if row_target is None:
            return error

        # Nombre real y posición principal
        target_name = row_target['short_name']
        pos = _resolve_player_position(row_target['pos'])

        # Usamos TODAS las 69 estadísticas Per 90 Minutes para el cálculo de distancia
        # Esto da una comparación más completa que usar solo las stats de la posición
        stats_cols = [c for c in df.columns if 'Per 90' in c]

        # Filtramos por misma posición principal y excluimos al objetivo
        df_pos = df[df['pos'].str.contains(pos, case=False, na=False)].copy()
        df_pos = df_pos[df_pos['short_name'] != target_name].copy()

        # Normalizamos con StandardScaler (incluimos al objetivo para misma escala)
        scaler = StandardScaler()
        df_all = pd.concat([pd.DataFrame([row_target]), df_pos])
        scaled_all = scaler.fit_transform(df_all[stats_cols])
        target_vector = scaled_all[0]
        candidates_scaled = scaled_all[1:]

        # Distancia euclidiana de cada candidato vs el objetivo
        distances = np.sqrt(np.sum((candidates_scaled - target_vector) ** 2, axis=1))
        df_pos['_distancia'] = distances

        # Filtro por liga
        if leagues and str(leagues).lower() != 'all':
            req_leagues = [l.strip().lower() for l in leagues.split(',')]
            resolved = []
            for rl in req_leagues:
                official = LEAGUE_ALIASES_PLAYER.get(rl)
                if official:
                    resolved.append(official)
                else:
                    for ln in df_pos['league_name'].unique():
                        if rl in ln.lower():
                            resolved.append(ln)
            if resolved:
                df_pos = df_pos[df_pos['league_name'].isin(resolved)]
        else:
            df_pos = df_pos[df_pos['league_name'].isin(TOP_5_LEAGUES)]

        # Filtros de edad y valor
        df_pos['age_fifa'] = pd.to_numeric(df_pos['age_fifa'], errors='coerce').fillna(25)
        df_pos['value_eur'] = pd.to_numeric(df_pos['value_eur'], errors='coerce').fillna(0)
        if min_age is not None:
            df_pos = df_pos[df_pos['age_fifa'] >= min_age]
        if max_age is not None:
            df_pos = df_pos[df_pos['age_fifa'] <= max_age]
        if min_value is not None:
            df_pos = df_pos[df_pos['value_eur'] >= min_value]
        if max_value is not None:
            df_pos = df_pos[df_pos['value_eur'] <= max_value]

        # Categorizamos por perfil
        df_pos['_categoria'] = df_pos.apply(
            lambda r: _categorizar_jugador(r['age_fifa'], r['value_eur']), axis=1)

        # Filtro por categoría específica
        if category and str(category).lower() != 'all':
            df_pos = df_pos[df_pos['_categoria'].str.lower().str.contains(category.lower())]

        if df_pos.empty:
            return (f"ÉXITO: {target_name} (Posición: {pos}). "
                    "No se encontraron jugadores que cumplan con todos los filtros. "
                    "INSTRUCCIÓN: Informa al usuario y sugiérele ampliar los criterios.")

        # Ordenamos por distancia
        df_pos = df_pos.sort_values('_distancia')

        # Detectamos si es búsqueda específica o general
        is_specific = (min_age is not None or max_age is not None or
                       min_value is not None or max_value is not None or
                       (category and str(category).lower() != 'all'))

        # Stats y contexto del jugador objetivo
        target_stats = _get_player_stats_str_es(row_target, pos)
        target_team_ctx = _build_team_context(row_target['club_name'])

        resultados = []
        if is_specific:
            # Búsqueda filtrada: los 20 más cercanos
            for i, (_, r) in enumerate(df_pos.head(20).iterrows(), 1):
                sim = _clasificar_similitud(r['_distancia'])
                stats = _get_player_stats_str_es(r, pos)
                tctx = _get_team_context_brief(r['club_name'])
                line = (f"  {i}. {r['short_name']} ({r['club_name']}, {r['league_name']}) | "
                        f"Edad: {int(r['age_fifa'])} | Valor: €{r['value_eur']:,.0f} | {sim}\n"
                        f"     Perfil: {r['_categoria']} | Stats: {stats}")
                if tctx:
                    line += f"\n     Equipo: {tctx}"
                resultados.append(line)
        else:
            # Búsqueda general: 5 por categoría × 4 perfiles
            for cat in ['Joven Promesa', 'Estrella Consolidada', 'Consolidado Low Cost', 'Veterano']:
                df_cat = df_pos[df_pos['_categoria'] == cat].head(5)
                if df_cat.empty:
                    continue
                resultados.append(f"\n{cat.upper()}:")
                for i, (_, r) in enumerate(df_cat.iterrows(), 1):
                    sim = _clasificar_similitud(r['_distancia'])
                    stats = _get_player_stats_str_es(r, pos)
                    tctx = _get_team_context_brief(r['club_name'])
                    line = (f"  {i}. {r['short_name']} ({r['club_name']}, {r['league_name']}) | "
                            f"Edad: {int(r['age_fifa'])} | Valor: €{r['value_eur']:,.0f} | {sim}\n"
                            f"     Stats: {stats}")
                    if tctx:
                        line += f"\n     Equipo: {tctx}"
                    resultados.append(line)

        # Conclusión por perfil
        conclusion_lines = ["\nCONCLUSIÓN POR PERFIL:"]
        for cat in ['Joven Promesa', 'Estrella Consolidada', 'Consolidado Low Cost', 'Veterano']:
            df_cat = df_pos[df_pos['_categoria'] == cat]
            if not df_cat.empty:
                best = df_cat.iloc[0]
                sim = _clasificar_similitud(best['_distancia'])
                conclusion_lines.append(
                    f"  - Mejor {cat}: {best['short_name']} ({best['club_name']}) — {sim.lower()}")

        lista_str = "\n".join(resultados)
        conclusion_str = "\n".join(conclusion_lines)

        return (
            f"ÉXITO: Sustitutos de {target_name} (Posición: {pos})\n"
            f"Stats de {target_name}: {target_stats}\n"
            f"{target_team_ctx}\n"
            f"Los jugadores con perfil más similar son:\n{lista_str}\n"
            f"{conclusion_str}\n\n"
            "INSTRUCCIÓN OBLIGATORIA: Muestra la lista COMPLETA de sustitutos al usuario. "
            "Presenta la conclusión por perfil y pregunta: "
            "'¿Te gustaría ver una comparación con radar de " + target_name + " vs alguno de estos jugadores?' "
            "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #). Texto plano."
        )

    except Exception as e:
        return f"Error en la búsqueda de sustitutos: {e}"


def compare_players_stats(player1: str, player2: str) -> str:
    """Busca las estadísticas de dos jugadores y devuelve un resumen comparativo."""
    try:
        if not player1 or not player2:
            return "ERROR: Debes proporcionar dos jugadores para comparar."
            
        df = pd.read_csv('data/raw/fifa_fbref_2324.csv', low_memory=False)
        
        def find_player(p_name):
            p_name_clean = unicodedata.normalize('NFKD', p_name).encode('ASCII', 'ignore').decode('utf-8')
            sn_clean = df['short_name'].astype(str).str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
            pl_clean = df['player'].astype(str).str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
            p_data = df[sn_clean.str.contains(p_name_clean, case=False, na=False) | pl_clean.str.contains(p_name_clean, case=False, na=False)]
            if p_data.empty: return None
            return p_data.sort_values(by='Playing Time_Min', ascending=False).iloc[0]
            
        p1_row = find_player(player1)
        p2_row = find_player(player2)
        
        if p1_row is None: return f"ERROR: No se encontró al jugador {player1}."
        if p2_row is None: return f"ERROR: No se encontró al jugador {player2}."
        
        def get_stats_str(row):
            def g(col): return row.get(col, 0) if pd.notna(row.get(col, 0)) else 0
            stats = (
                f"Nombre: {row['short_name']} ({row['club_name']} - {row['league_name']}) | Pos: {row['pos']} | Edad: {row.get('age_fifa', 'N/A')} | Valor: €{row.get('value_eur', 0):,.0f} | Minutos: {g('Playing Time_Min')}\n"
                f"- Goles: {g('Per 90 Minutes_Gls'):.2f} (xG: {g('Per 90 Minutes_xG'):.2f})\n"
                f"- Asistencias: {g('Per 90 Minutes_Ast'):.2f} (xA: {g('Per 90 Minutes_Expected_xA'):.2f})\n"
                f"- Pases Completados: {g('Per 90 Minutes_Total_Cmp'):.2f} | Pases Clave: {g('Per 90 Minutes_KP'):.2f}\n"
                f"- Tackles: {g('Per 90 Minutes_Tackles_Tkl'):.2f} | Intercepciones: {g('Per 90 Minutes_Int'):.2f}\n"
            )
            if 'GK' in str(row['pos']):
                stats += f"- Atajadas: {g('Per 90 Minutes_Performance_Saves'):.2f} (Efectividad: {g('Performance_Save%'):.1f}%) | Goles Recibidos: {g('Performance_GA90'):.2f}\n"
            return stats
            
        res = f"COMPARACIÓN ESTADÍSTICA (Métricas por 90 minutos):\n\nJUGADOR 1:\n{get_stats_str(p1_row)}\n\nJUGADOR 2:\n{get_stats_str(p2_row)}\n\nBasado en estos datos, escribe un análisis exhaustivo y estructurado comparando sus perfiles. REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #)."
        return res
    except Exception as e:
        return f"Error en la comparación: {e}"

def get_player_report(player_name: str) -> str:
    """
    Obtiene un informe exhaustivo de un jugador desde FBRef.
    """
    try:
        if not player_name or str(player_name).lower() == 'none':
            return "ERROR: player_name no puede estar vacío."
        df = pd.read_csv('data/raw/fifa_fbref_2324.csv', low_memory=False)
        
        p_name_clean = unicodedata.normalize('NFKD', player_name).encode('ASCII', 'ignore').decode('utf-8')
        sn_clean = df['short_name'].astype(str).str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
        pl_clean = df['player'].astype(str).str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
        
        # Filtro flexible
        p_data = df[sn_clean.str.contains(p_name_clean, case=False, na=False) | pl_clean.str.contains(p_name_clean, case=False, na=False)]

        
        # Búsqueda difusa universal si no encuentra exacto
        if p_data.empty:
            all_names = df['short_name'].dropna().tolist()
            matches = difflib.get_close_matches(player_name, all_names, n=3, cutoff=0.4)
            if not matches:
                return f"ERROR: No encontré a {player_name} en la base de datos ni nadie similar."
            # Tomamos el mejor match difuso
            p_data = df[df['short_name'] == matches[0]]
            
        # Deduplicar por minutos para evitar cedidos duplicados
        p_data = p_data.sort_values(by='Playing Time_Min', ascending=False)
        row = p_data.iloc[0]
        
        # Safe get para las métricas
        def g(col): return row.get(col, 0) if pd.notna(row.get(col, 0)) else 0
        
        stats_str = (
            f"Estadísticas 23-24 de {row['short_name']} ({row['club_name']} - {row['league_name']}):\n"
            f"Posición: {row['pos']}\n"
            f"Edad: {row.get('age_fifa', 'N/A')} | Valor: €{row.get('value_eur', 0):,.0f}\n"
            f"Partidos Jugados: {g('Playing Time_MP')} | Minutos: {g('Playing Time_Min')}\n\n"
            f"Métricas por 90 minutos:\n"
        )
        
        if 'GK' in str(row['pos']):
            stats_str += (
                f"- Atajadas: {g('Per 90 Minutes_Performance_Saves'):.2f} (Efectividad: {g('Performance_Save%'):.1f}%)\n"
                f"- Goles Recibidos: {g('Performance_GA90'):.2f}\n"
                f"- Porterías a Cero: {g('Per 90 Minutes_Performance_CS'):.2f} (Efectividad: {g('Performance_CS%'):.1f}%)\n"
                f"- Efectividad Penales: {g('Penalty Kicks_Save%'):.1f}%\n"
                f"- Pases Completados: {g('Per 90 Minutes_Total_Cmp'):.2f}\n"
            )
        else:
            stats_str += (
                f"- Goles: {g('Per 90 Minutes_Gls'):.2f} (xG: {g('Per 90 Minutes_xG'):.2f})\n"
                f"- Asistencias: {g('Per 90 Minutes_Ast'):.2f} (xA: {g('Per 90 Minutes_Expected_xA'):.2f})\n"
                f"- Tiros: {g('Per 90 Minutes_Performance_SoTA'):.2f}\n"
                f"- Pases Completados: {g('Per 90 Minutes_Total_Cmp'):.2f} | Pases Clave: {g('Per 90 Minutes_KP'):.2f}\n"
                f"- Tackles: {g('Per 90 Minutes_Tackles_Tkl'):.2f} | Intercepciones: {g('Per 90 Minutes_Int'):.2f}\n"
            )
            
        return f"ÉXITO:\n{stats_str}\n\nCon base en esto, redacta un informe analítico profundo del perfil de este jugador. REGLA ESTRICTA: NO uses formato Markdown (ni asteriscos, ni hashes #) en tu informe, genera el texto limpio y estructurado."
    except Exception as e:
        return f"Error al generar reporte: {e}"

def get_team_roster(team_name: str, position: str = 'all') -> str:
    try:
        if team_name is None: return "ERROR: team_name no puede ser nulo."
        if position is None: position = 'all'
        
        df = pd.read_csv('data/raw/fifa_fbref_2324.csv', low_memory=False)
        # Deduplicar cedidos por jugador, quedándonos con su equipo principal (más minutos)
        df = df.sort_values(by='Playing Time_Min', ascending=False).drop_duplicates(subset=['player'])
        
        t_name_clean = unicodedata.normalize('NFKD', team_name).encode('ASCII', 'ignore').decode('utf-8')
        c_name_clean = df['club_name'].astype(str).str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
        
        t_data = df[c_name_clean.str.contains(t_name_clean, case=False, na=False)]
        if position != 'all':
            t_data = t_data[t_data['pos'].str.contains(position, case=False, na=False)]
            
        if t_data.empty:
            return f"No se encontró el plantel de {team_name}. Asegúrate de que el nombre esté bien escrito."
        
        res = []
        for _, row in t_data.iterrows():
            mp = row.get('Playing Time_MP', 0)
            mins = row.get('Playing Time_Min', 0)
            age = row.get('age_fifa', 'N/A')
            try:
                age_val = int(age)
            except:
                age_val = 'N/A'
            val = row.get('value_eur', 0)
            val_fmt = f"{val:,.0f}" if pd.notna(val) else "0"
            res.append(f"- {row['short_name']} | Pos: {row['pos']} | Edad: {age_val} | Valor: €{val_fmt} | Partidos: {mp} | Min: {mins}")
        
        return f"ÉXITO: Plantel de {team_name} (Posición: {position}):\n" + "\n".join(res)
    except Exception as e:
        return f"Error al obtener el plantel: {e}"

# =============================================================================================================
# PRESETS DE ESTADÍSTICAS PARA RADAR
# Conjuntos predefinidos que el usuario puede pedir: "rendimiento ofensivo", "rendimiento defensivo"
# o usar las stats por posición como default
# =============================================================================================================

# Preset de rendimiento OFENSIVO (7 stats clave de ataque)
RADAR_PRESET_OFENSIVO = [
    'Per 90 Minutes_Gls', 'Per 90 Minutes_xG', 'Per 90 Minutes_Ast',
    'Per 90 Minutes_Expected_xA', 'Per 90 Minutes_KP',
    'Per 90 Minutes_PrgC', 'Per 90 Minutes_Performance_SoTA',
]

# Preset de rendimiento DEFENSIVO (7 stats clave de defensa)
RADAR_PRESET_DEFENSIVO = [
    'Per 90 Minutes_Tackles_Tkl', 'Per 90 Minutes_Int', 'Per 90 Minutes_Clr',
    'Per 90 Minutes_Blocks_Blocks', 'Per 90 Minutes_Challenges_Tkl',
    'Per 90 Minutes_Tkl+Int', 'Per 90 Minutes_Err',
]

# Preset por posición (los mismos que usa pizza.py por defecto)
RADAR_PRESET_POSICION = {
    'GK': [
        'Per 90 Minutes_Performance_Saves', 'Per 90 Minutes_Performance_CS',
        'Per 90 Minutes_Performance_SoTA', 'Per 90 Minutes_Penalty Kicks_PKsv',
        'Per 90 Minutes_Long_Cmp', 'Per 90 Minutes_Total_Cmp', 'Per 90 Minutes_PrgP',
    ],
    'DF': [
        'Per 90 Minutes_Tackles_Tkl', 'Per 90 Minutes_Int', 'Per 90 Minutes_Clr',
        'Per 90 Minutes_Blocks_Blocks', 'Per 90 Minutes_Challenges_Tkl',
        'Per 90 Minutes_Total_Cmp', 'Per 90 Minutes_PrgP',
    ],
    'MF': [
        'Per 90 Minutes_Total_Cmp', 'Per 90 Minutes_KP', 'Per 90 Minutes_PrgP',
        'Per 90 Minutes_PrgC', 'Per 90 Minutes_Tackles_Tkl',
        'Per 90 Minutes_xG+xAG', 'Per 90 Minutes_Ast',
    ],
    'FW': [
        'Per 90 Minutes_Gls', 'Per 90 Minutes_xG', 'Per 90 Minutes_Ast',
        'Per 90 Minutes_Expected_xA', 'Per 90 Minutes_npxG',
        'Per 90 Minutes_PrgC', 'Per 90 Minutes_Performance_SoTA',
    ],
}


def generate_player_radar(player1: str, player2: str = "", stat_preset: str = "") -> str:
    """
    Genera un gráfico de radar individual de un jugador o comparativo de dos.
    Las estadísticas se muestran en español en el gráfico.

    Parámetros:
    - player1 (str): Nombre del jugador.
    - player2 (str): Nombre del segundo jugador para comparar, o vacío para individual.
    - stat_preset (str): Preset de estadísticas: 'ofensivo', 'defensivo', o vacío para usar
      las estadísticas por defecto de la posición del jugador.

    Retorna:
    String con la ruta de la imagen y los percentiles para que el agente analice.
    """
    try:
        if player1 is None:
            return "ERROR: player1 no puede ser nulo."

        # Si player2 es vacío o 'None', pasamos None para radar individual
        p2 = None if not player2 or str(player2).strip() == "" or str(player2).lower() == "none" else player2

        # Determinamos qué metrics usar según el preset solicitado
        metrics = None
        if stat_preset and str(stat_preset).strip().lower() in ['ofensivo', 'ofensivas', 'ataque']:
            metrics = RADAR_PRESET_OFENSIVO
        elif stat_preset and str(stat_preset).strip().lower() in ['defensivo', 'defensivas', 'defensa']:
            metrics = RADAR_PRESET_DEFENSIVO
        elif stat_preset and len(str(stat_preset).strip()) > 0:
            # El usuario especificó una lista personalizada de estadísticas (ej. "Goles, Asistencias, Pases Clave")
            requested_stats = [s.strip().lower() for s in str(stat_preset).split(',')]
            es_to_en = {v.lower(): k for k, v in PLAYER_STAT_EN_TO_ES.items()}
            custom_metrics = []
            for rs in requested_stats:
                # Buscamos coincidencias exactas o parciales
                for es_stat, en_stat in es_to_en.items():
                    if rs in es_stat or es_stat in rs:
                        if en_stat not in custom_metrics:
                            custom_metrics.append(en_stat)
                        break
            if custom_metrics:
                metrics = custom_metrics
        # Si no se especificó preset o no se encontró ninguna métrica válida, pizza.py usará las métricas por posición automáticamente

        # Generamos los labels en español para las métricas seleccionadas
        labels_es = None
        if metrics:
            labels_es = [PLAYER_STAT_EN_TO_ES.get(m, m.replace('Per 90 Minutes_', '')) for m in metrics]
        else:
            # Necesitamos saber la posición del jugador para obtener las métricas por defecto
            try:
                df_temp = pd.read_csv('data/raw/fifa_fbref_2324.csv', low_memory=False)
                df_temp = df_temp.fillna(0)
                p1_search = df_temp[df_temp['short_name'].str.contains(player1, case=False, na=False)]
                if p1_search.empty:
                    p1_search = df_temp[df_temp['player'].str.contains(player1, case=False, na=False)]
                if not p1_search.empty:
                    pos = _resolve_player_position(p1_search.iloc[0]['pos'])
                    default_metrics = RADAR_PRESET_POSICION.get(pos, RADAR_PRESET_POSICION['FW'])
                    labels_es = [PLAYER_STAT_EN_TO_ES.get(m, m.replace('Per 90 Minutes_', '')) for m in default_metrics]
            except:
                pass

        # Llamamos a la función graficadora con labels en español
        resultado = plot_radar_comparison(player1, p2, metrics=metrics, labels_es=labels_es)

        if not resultado:
            return "ERROR: No se encontró al jugador(es) en la base de datos para graficar."

        file_path = resultado.get('path', '')

        # Opciones que el agente le ofrece al usuario en español
        opciones_radar = (
            "1. Rendimiento ofensivo (goles, xG, asistencias, xA, pases clave, conducciones, tiros)\n"
            "2. Rendimiento defensivo (entradas, intercepciones, despejes, bloqueos, duelos, errores)\n"
            "3. Estadísticas de su posición (las que se usaron por defecto)\n"
            "4. Estadísticas personalizadas: Goles, Asistencias, xG, xA, Pases Clave, "
            "Pases Progresivos, Conducciones Progresivas, Entradas, Intercepciones, "
            "Despejes, Bloqueos, Duelos Ganados, Pases Completados, xG + xA, "
            "Tiros a Puerta, Atajadas, Porterías a Cero, Penales Atajados"
        )

        if not p2 and 'percentiles' in resultado:
            # Radar individual: retornamos valores + percentiles
            pcts = resultado['percentiles']
            vals = resultado.get('values', {})
            interp_str = "\n".join([f"  {k}: {vals.get(k, '?')} por 90 min (Percentil {v})" for k, v in pcts.items()])
            return (f"ÉXITO: Imagen generada en {file_path}\n\n"
                    f"ESTADÍSTICAS DE {player1} (Valores por 90 min y Percentil vs Top 5 Ligas):\n{interp_str}\n\n"
                    f"INSTRUCCIÓN OBLIGATORIA: En tu respuesta final al usuario, DEBES incluir textualmente la ruta {file_path} exactamente como está escrita al PRINCIPIO de tu mensaje, para que el frontend cargue la imagen. "
                    "DESPUÉS de la ruta, redacta un análisis del perfil del jugador BASADO ESTRICTAMENTE en las estadísticas y percentiles numéricos proporcionados aquí arriba, no en la apariencia visual del gráfico. "
                    "Identifica sus mayores fortalezas (percentiles altos) y áreas de mejora (percentiles bajos). "
                    f"Al final, ofrece al usuario generar otro radar con otras estadísticas si lo desea. Las opciones son:\n{opciones_radar}\n"
                    "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #) en tu informe.")
        else:
            # Radar comparativo
            p1_name = resultado.get('p1_name', player1)
            p2_name = resultado.get('p2_name', player2)
            p1_pcts = resultado.get('p1_percentiles', {})
            p2_pcts = resultado.get('p2_percentiles', {})
            p1_vals = resultado.get('p1_values', {})
            p2_vals = resultado.get('p2_values', {})

            comp_str = ""
            for key in p1_pcts:
                v1 = p1_vals.get(key, '?')
                v2 = p2_vals.get(key, '?')
                pc1 = p1_pcts[key]
                pc2 = p2_pcts[key]
                comp_str += f"  {key}: {p1_name} = {v1} (P{pc1}) vs {p2_name} = {v2} (P{pc2})\n"

            return (f"ÉXITO: Radar comparativo generado en {file_path}\n\n"
                    f"COMPARACIÓN {p1_name} vs {p2_name} (Valores por 90 min y Percentil):\n{comp_str}\n"
                    f"INSTRUCCIÓN OBLIGATORIA: En tu respuesta final al usuario, DEBES incluir textualmente la ruta {file_path} exactamente como está escrita al PRINCIPIO de tu mensaje, para que el frontend cargue la imagen. "
                    "DESPUÉS de la ruta, redacta un análisis comparativo BASADO ESTRICTAMENTE en las estadísticas y percentiles numéricos proporcionados aquí arriba, no en la apariencia visual del gráfico. "
                    "Indica de forma analítica en qué métricas cada jugador supera al otro y da una conclusión general fundamentada en los datos. "
                    f"Al final, ofrece al usuario generar otro radar con otras estadísticas si lo desea. Las opciones son:\n{opciones_radar}\n"
                    "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #) en tu informe.")

    except Exception as e:
        return f"Error generando radar: {e}"

# Definimos la función para generar mapas de tiro
def generate_shot_map(player_name: str) -> str:
    """
    Dibuja un Mapa de Tiros (Shot Map) en una cancha de fútbol 2D para un jugador. 
    USA ESTA HERRAMIENTA si el usuario solicita ver el mapa de calor de tiros, goles esperados (xG) 
    o simplemente "los disparos" de un jugador. No la uses para comparaciones de radar.
    
    Parámetros:
    - player_name (str): Nombre del jugador (Ej: "Erling Haaland").
    
    Retorna:
    Un string indicando si la operación fue exitosa o no.
    """
    import numpy as np
    import pickle
    
    # --- Funciones auxiliares del motor pitagórico ---
    def normalize_coords(val):
        """Normaliza coordenadas crudas al espacio 0-1."""
        if pd.isna(val): return np.nan
        try:
            val = float(val)
            while val > 1.0:
                val /= 10.0
            return val
        except:
            return np.nan
    
    def map_understat_situation(val):
        """Mapea los valores de situation de Understat al formato de FullShotsData.csv."""
        if pd.isna(val):
            return 'Penalty'       # Los NA en Understat son penales (confirmado: x=0.885, 80% goles)
        mapping = {
            'Open Play': 'OpenPlay',
            'From Corner': 'FromCorner',
            'Set Piece': 'SetPiece',
            'Direct Freekick': 'DirectFreekick',
        }
        return mapping.get(str(val).strip(), 'OpenPlay')
    
    def map_understat_body_part(val):
        """Mapea body_part de Understat al formato shotType de FullShotsData.csv."""
        if pd.isna(val):
            return 'Head'          # Los NA en Understat son cabezazos (7,063 tiros confirmados)
        mapping = {
            'Right Foot': 'RightFoot',
            'Left Foot': 'LeftFoot',
        }
        return mapping.get(str(val).strip(), 'OtherBodyPart')
    

    
    try:
        if player_name is None: return "ERROR: player_name no puede ser nulo."
        
        # --- Cargar modelo xG y columnas ---
        model_path = "models/xg_best_model.pkl"
        columns_path = "models/xg_feature_columns.pkl"
        
        if not os.path.exists(model_path) or not os.path.exists(columns_path):
            return "ERROR: El modelo xG no ha sido entrenado. Ejecuta primero: python src/models/train_xg.py"
        
        with open(model_path, 'rb') as f:
            xg_model = pickle.load(f)
        with open(columns_path, 'rb') as f:
            feature_columns = pickle.load(f)
        
        # --- Leer datos de tiros de Understat ---
        shots_df = pd.read_parquet("data/events/understat/Understat_Shots_2324.parquet")
        
        # El parquet tiene un MultiIndex que incluye 'player' y 'team', así que hacemos reset_index
        if 'player' not in shots_df.columns:
            shots_df = shots_df.reset_index()
            
        # Limpieza para búsqueda
        p_name_clean = unicodedata.normalize('NFKD', player_name).encode('ASCII', 'ignore').decode('utf-8')
        sn_clean = shots_df['player'].astype(str).str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
        
        # Filtro de jugador
        player_shots = shots_df[sn_clean.str.contains(p_name_clean, case=False, na=False)].copy()
        
        if player_shots.empty:
            all_names = shots_df['player'].dropna().unique().tolist()
            matches = difflib.get_close_matches(player_name, all_names, n=3, cutoff=0.3)
            if matches:
                ops = ", ".join(matches)
                return f"ERROR: Jugador {player_name} no encontrado en datos de tiros. ¿Quisiste decir alguno de estos? {ops}"
            else:
                return f"ERROR: No hay datos de tiros registrados para {player_name}."
        
        # Extraer nombre exacto y equipo
        exact_name = player_shots['player'].iloc[0]
        team_name = player_shots['team'].iloc[-1] if 'team' in player_shots.columns else "Desconocido"
        
        # --- Motor Pitagórico: Calcular Distance y Angle ---
        player_shots['x_norm'] = player_shots['location_x'].apply(normalize_coords)
        player_shots['y_norm'] = player_shots['location_y'].apply(normalize_coords)
        player_shots['x_m'] = player_shots['x_norm'] * 105.0
        player_shots['y_m'] = player_shots['y_norm'] * 68.0
        
        goal_x, goal_y = 105.0, 34.0
        player_shots['Distance'] = np.sqrt((goal_x - player_shots['x_m'])**2 + (goal_y - player_shots['y_m'])**2)
        
        # CÁLCULO DE ÁNGULO VISIBLE (LEY DE LOS COSENOS)
        poste_izquierdo = goal_y + (7.32 / 2)
        poste_derecho = goal_y - (7.32 / 2)
        d1_cuadrado = (goal_x - player_shots['x_m'])**2 + (poste_izquierdo - player_shots['y_m'])**2
        d2_cuadrado = (goal_x - player_shots['x_m'])**2 + (poste_derecho - player_shots['y_m'])**2
        numerador = d1_cuadrado + d2_cuadrado - (7.32**2)
        denominador = 2 * np.sqrt(d1_cuadrado) * np.sqrt(d2_cuadrado)
        cos_theta = np.clip(numerador / denominador, -1.0, 1.0)
        player_shots['angle_degrees'] = np.arccos(cos_theta) * (180.0 / np.pi)
        
        # --- Zonas de Tiro para Análisis ---
        def assign_zone(row):
            x, y = row['x_m'], row['y_m']
            is_box = (x >= 88.5) and (13.84 <= y <= 54.16)
            side = "Derecha" if y < 24.84 else ("Izquierda" if y > 43.16 else "Centro")
            box = "Dentro del Área" if is_box else "Fuera del Área"
            return f"{box} - Lado {side}" if side != "Centro" else f"{box} - Centro"
            
        player_shots['Zona'] = player_shots.apply(assign_zone, axis=1)
        
        # --- Mapear columnas contextuales de Understat al formato del modelo ---
        player_shots['situation'] = player_shots['situation'].apply(map_understat_situation)
        player_shots['shotType'] = player_shots['body_part'].apply(map_understat_body_part)
        
        # --- Construir matriz de features y predecir xG ---
        base_features = player_shots[['Distance', 'angle_degrees', 'situation', 'shotType']]
        X_encoded = pd.get_dummies(base_features, columns=['situation', 'shotType'], drop_first=True)
        
        # Alinear columnas exactamente con las del modelo entrenado (añadir faltantes como 0, eliminar sobrantes)
        X_aligned = X_encoded.reindex(columns=feature_columns, fill_value=0)
        
        # Predecir xG por tiro usando el modelo
        player_shots['xg_model'] = xg_model.predict_proba(X_aligned)[:, 1]
        
        # --- Cálculo de métricas con el xG del MODELO ---
        total_shots = len(player_shots)
        goals = len(player_shots[player_shots['result'] == 'Goal'])
        total_xg = player_shots['xg_model'].sum()
        conversion_rate = (goals / total_shots * 100) if total_shots > 0 else 0.0
        
        # Agrupar estadísticas por Zona de Tiro
        zonal_stats = player_shots.groupby('Zona').agg(
            Tiros=('result', 'count'),
            Goles=('result', lambda x: (x=='Goal').sum()),
            xG=('xg_model', 'sum')
        ).reset_index()
        zona_str = "\n".join([f"- {row['Zona']}: {row['Tiros']} Tiros, {row['Goles']} Goles, {row['xG']:.2f} xG" for _, row in zonal_stats.iterrows()])
        
        # Contexto del Equipo
        team_context = ""
        try:
            team_df = pd.read_csv("Team_Dataset.csv")
            t_row = team_df[team_df['team'].str.contains(team_name, case=False, na=False)]
            if not t_row.empty:
                t_row = t_row.iloc[0]
                team_context = f"Contexto del Equipo ({t_row['team']} - {t_row['league']}): Posición en liga: {t_row['position']}, Goles Anotados: {t_row['goals_scored']}, Posesión Promedio: {t_row['ball_possession']}\n\n"
        except Exception as e:
            pass
        
        # --- Graficamos (usamos xg_model para el tamaño de los puntos) ---
        player_shots['xg'] = player_shots['xg_model']
        plot_shot_map(exact_name, player_shots)
        file_path = f"output_images/shot_map_{exact_name.replace(' ', '_')}.png"
        
        if os.path.exists(file_path):
            stats_info = (
                f"Número total de tiros: {total_shots}\n"
                f"Goles totales: {goals}\n"
                f"Tasa de Conversión General: {conversion_rate:.1f}%\n"
                f"xG Total Generado: {total_xg:.2f}\n"
            )
            return (f"ÉXITO:\nImagen generada correctamente en {file_path}\n\n"
                    f"INSTRUCCIÓN OBLIGATORIA: En tu respuesta final al usuario, DEBES incluir el texto {file_path} exactamente como está escrito al principio de tu mensaje, para que el frontend pueda cargar la imagen. "
                    f"INMEDIATAMENTE DESPUÉS, imprime las siguientes estadísticas, contexto y análisis zonal para el jugador {exact_name} ({team_name}):\n\n"
                    f"{team_context}"
                    f"RESUMEN GENERAL:\n{stats_info}\n\n"
                    f"ANÁLISIS POR ZONAS (Coordenadas Reales):\n{zona_str}\n\n"
                    "Después de imprimir exactamente estos datos, redacta una CONCLUSIÓN ANALÍTICA sobre su efectividad y posicionamiento. "
                    "REGLA MUY ESTRICTA: Tu conclusión debe basarse ÚNICAMENTE en el análisis de zonas numérico provisto arriba (en qué zonas tira más, en cuáles anota más, en cuáles falla más en relación a su xG). "
                    "NO intentes interpretar el gráfico visualmente ni inventes coordenadas geográficas. Usa los datos crudos. NO uses formato Markdown (ni asteriscos ni #).")
        else:
            return f"ERROR: Falló la generación de la imagen para {exact_name}."
    except Exception as e:
        return f"Error generando mapa de tiros: {e}"

# Definimos la función para tácticas de equipo (Red de Pases)
def generate_team_tactics(team_name: str, opponent_name: str, phase: str) -> str:
    """
    Genera la Red de Pases (Pass Network) de un equipo en un partido específico.
    El usuario indica el partido como 'X vs Y'. El primer equipo (X) es el analizado.
    
    Parámetros:
    - team_name (str): Nombre del equipo a analizar (el primer equipo mencionado).
    - opponent_name (str): Nombre del rival (el segundo equipo mencionado). Vacío para listar partidos disponibles.
    - phase (str): Fase de juego. Siempre usa "Attack".
    
    Retorna:
    Mensaje de éxito con la ubicación de la imagen y datos de análisis.
    """
    try:
        if phase is None or phase == "All": phase = "Attack"
        
        events_dir = 'data/events/statsbomb'
        
        # --- Traducción Español → Inglés para nombres de selecciones ---
        SPANISH_TO_ENGLISH = {
            'francia': 'France', 'marruecos': 'Morocco', 'portugal': 'Portugal',
            'brasil': 'Brazil', 'argentina': 'Argentina', 'australia': 'Australia',
            'dinamarca': 'Denmark', 'paises bajos': 'Netherlands', 'holanda': 'Netherlands',
            'serbia': 'Serbia', 'suiza': 'Switzerland', 'ecuador': 'Ecuador',
            'senegal': 'Senegal', 'uruguay': 'Uruguay', 'corea del sur': 'South Korea',
            'corea': 'South Korea', 'tunez': 'Tunisia', 'túnez': 'Tunisia',
            'tunicia': 'Tunisia', 'alemania': 'Germany', 'españa': 'Spain',
            'belgica': 'Belgium', 'bélgica': 'Belgium', 'croacia': 'Croatia',
            'japon': 'Japan', 'japón': 'Japan', 'mexico': 'Mexico', 'méxico': 'Mexico',
            'gales': 'Wales', 'iran': 'Iran', 'irán': 'Iran', 'qatar': 'Qatar',
            'camerun': 'Cameroon', 'camerún': 'Cameroon', 'ghana': 'Ghana',
            'estados unidos': 'United States', 'eeuu': 'United States',
            'costa rica': 'Costa Rica', 'canada': 'Canada', 'canadá': 'Canada',
            'arabia saudita': 'Saudi Arabia', 'arabia saudí': 'Saudi Arabia',
        }
        
        # Inglés → Español para mostrar al usuario
        ENGLISH_TO_SPANISH = {
            'France': 'Francia', 'Morocco': 'Marruecos', 'Brazil': 'Brasil',
            'Netherlands': 'Paises Bajos', 'Denmark': 'Dinamarca',
            'Switzerland': 'Suiza', 'South Korea': 'Corea del Sur',
            'Tunisia': 'Tunez', 'Germany': 'Alemania', 'Spain': 'España',
            'Belgium': 'Belgica', 'Croatia': 'Croacia', 'Japan': 'Japon',
            'United States': 'Estados Unidos', 'Saudi Arabia': 'Arabia Saudita',
            'Cameroon': 'Camerun', 'Wales': 'Gales', 'Canada': 'Canada',
            'Costa Rica': 'Costa Rica', 'Iran': 'Iran', 'Qatar': 'Qatar',
        }
        
        def translate_to_english(name):
            """Traduce un nombre de equipo del español al inglés si aplica."""
            if not name: return name
            key = name.strip().lower()
            return SPANISH_TO_ENGLISH.get(key, name)
        
        def translate_to_spanish(name):
            """Traduce un nombre de equipo del inglés al español para mostrar al usuario."""
            return ENGLISH_TO_SPANISH.get(name, name)
        
        # Traducir los inputs del usuario
        if team_name:
            team_name = translate_to_english(team_name)
        if opponent_name:
            opponent_name = translate_to_english(opponent_name)
        
        # --- Construir catálogo de partidos disponibles ---
        def build_match_catalog():
            """Escanea los parquets y extrae equipos de cada partido."""
            catalog = {}
            if not os.path.exists(events_dir):
                return catalog
            for f in sorted(os.listdir(events_dir)):
                if not f.endswith('.parquet'):
                    continue
                mid = f.split('_')[1]
                try:
                    df_temp = pd.read_parquet(os.path.join(events_dir, f), columns=['team'])
                    teams = df_temp['team'].unique().tolist()
                    if len(teams) >= 2:
                        catalog[mid] = {'home': teams[0], 'away': teams[1], 'file': f}
                except:
                    continue
            return catalog
        
        catalog = build_match_catalog()
        
        if not catalog:
            return "ERROR: No hay partidos procesados en la carpeta de eventos StatsBomb."
        
        # Helper: buscar un equipo por nombre parcial en el catálogo
        def find_team_in_catalog(name):
            """Busca un nombre de equipo (parcial) en todos los partidos del catálogo."""
            name_lower = name.strip().lower()
            for mid, info in catalog.items():
                if name_lower in info['home'].lower():
                    return info['home']
                if name_lower in info['away'].lower():
                    return info['away']
            return None
        
        # Helper: buscar el match_id dado dos equipos
        def find_match_by_teams(t1, t2):
            """Encuentra el ID del partido que contiene a ambos equipos."""
            t1_lower = t1.strip().lower()
            t2_lower = t2.strip().lower()
            for mid, info in catalog.items():
                home_l = info['home'].lower()
                away_l = info['away'].lower()
                if (t1_lower in home_l or t1_lower in away_l) and (t2_lower in home_l or t2_lower in away_l):
                    return mid
            return None
        
        # Recopilar todos los equipos disponibles (en español para mostrar al usuario)
        all_teams_en = set()
        for info in catalog.values():
            all_teams_en.add(info['home'])
            all_teams_en.add(info['away'])
        all_teams_es = {translate_to_spanish(t) for t in all_teams_en}
        
        def get_missing_match_response():
            match_list = []
            for mid, info in catalog.items():
                h_es = translate_to_spanish(info['home'])
                a_es = translate_to_spanish(info['away'])
                match_list.append(f"  {h_es} vs {a_es}")
            return (f"INFO: No dispongo del partido solicitado. Estos son los únicos partidos disponibles en la base de datos:\n" + "\n".join(match_list) + "\n\n"
                    "INSTRUCCIÓN OBLIGATORIA PARA EL AGENTE: Aclara al usuario educadamente que NO tienes los datos del partido que pidió y ofrécele EXACTAMENTE la lista de arriba (con el formato 'Equipo A vs Equipo B'). "
                    "Explícale claramente la regla: debe pedir el partido nombrando primero al equipo del que desea ver los pases. Por ejemplo, si el sistema ofrece 'Francia vs Argentina' pero el usuario quiere ver los pases de Argentina, debe pedir 'Dame el mapa de pases de Argentina vs Francia'. "
                    "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #) en tu respuesta.")
        
        # --- Caso 1: Sin team_name o equipo inválido → Listar todos los partidos ---
        if not team_name or str(team_name).strip() == "":
            return get_missing_match_response()
        
        # Resolver el nombre real del equipo en el catálogo
        real_team = find_team_in_catalog(team_name)
        if not real_team:
            return get_missing_match_response()
        
        # --- Caso 2: Con team_name pero sin opponent → Asumir error del usuario e instruir formato exacto ---
        if not opponent_name or str(opponent_name).strip() == "" or str(opponent_name).lower() == "none":
            return get_missing_match_response()
        
        # --- Caso 3: Con team_name Y opponent → Buscar partido y generar ---
        real_opponent = find_team_in_catalog(opponent_name)
        if not real_opponent:
            return get_missing_match_response()
        
        match_id = find_match_by_teams(real_team, real_opponent)
        if not match_id:
            return get_missing_match_response()
        
        # Cargar datos del partido
        sb_path = os.path.join(events_dir, f"SB_{match_id}_events.parquet")
        sb_df = pd.read_parquet(sb_path)
        
        # Generar la Red de Pases del equipo solicitado (el PRIMERO mencionado)
        resultado = plot_pass_network(match_id, sb_df, team_name=real_team, phase=phase, opponent_name=real_opponent)
        
        if not resultado:
            return f"ERROR: No se pudo generar la Red de Pases para {real_team}. Faltan datos de pases en este partido."
        
        file_path = resultado['path']
        
        # Construir análisis detallado para el agente
        analysis = (
            f"DATOS DE LA RED DE PASES ({real_team} vs {real_opponent}):\n"
            f"  Total de pases analizados: {resultado['total_passes']}\n"
            f"  Jugador que MAS pases dio: {resultado['top_passer']} ({resultado['top_passer_count']} pases)\n"
            f"  Jugador que MAS pases recibio: {resultado['top_receiver']} ({resultado['top_receiver_count']} recepciones)\n"
            f"  Conexion mas fuerte: {resultado['strongest_pair']} ({resultado['strongest_count']} pases entre ellos)\n"
            f"  Zona predominante del equipo: {resultado['team_zone']} (posicion promedio X: {resultado['team_avg_x']})\n"
            f"  Jugador mas avanzado: {resultado['most_advanced']}\n"
            f"  Jugador mas retrasado: {resultado['most_defensive']}"
        )
        
        return (f"ÉXITO: Red de Pases generada en {file_path}\n\n"
                f"{analysis}\n\n"
                f"INSTRUCCIÓN OBLIGATORIA: En tu respuesta final, DEBES incluir textualmente la ruta {file_path} exactamente como está escrita al PRINCIPIO de tu mensaje, para que el frontend cargue la imagen. "
                "DESPUÉS de la ruta, redacta una conclusión y análisis táctico enfocado en las conexiones más fuertes (jugadores que más pasaron el balón entre sí) y su posicionamiento en el campo. "
                "REGLA ESTRICTA DE COMUNICACIÓN: Habla SIEMPRE como un analista de fútbol usando los nombres de posición provistos y conceptos espaciales ('carril central', 'banda', 'bloque alto/bajo'). "
                "BAJO NINGUNA CIRCUNSTANCIA puedes mencionar la palabra 'coordenadas' ni referirte a números como X=40, Y=80. Esto destruye la inmersión del personal de fútbol. NO uses Markdown (ni asteriscos ni #) en tu informe.")
            
    except Exception as e:
        return f"Error al generar mapa de pases: {e}"


# Definimos la función para clasificación de liga
def get_league_classification(league_name: str) -> str:
    """
    Muestra la tabla de clasificación por puntos de una liga.
    USA ESTA HERRAMIENTA cuando el usuario pida la clasificación, tabla de posiciones o standings de una liga.
    
    Parámetros:
    - league_name (str): Nombre de la liga (puede ser en español: "Premier", "La Liga", "Bundesliga", etc.)
    
    Retorna:
    Tabla de clasificación formateada.
    """
    try:
        if not league_name or str(league_name).strip() == "":
            leagues = get_available_leagues()
            return (f"INFO: Ligas disponibles: {', '.join(leagues)}.\n"
                    "INSTRUCCIÓN: Pregúntale al usuario de qué liga quiere ver la clasificación. "
                    "Puede decir: Premier, La Liga, Serie A, Bundesliga o Ligue 1. "
                    "REGLA: NO uses Markdown en tu respuesta.")
        
        result = get_league_standings(league_name)
        if not result:
            leagues = get_available_leagues()
            return (f"ERROR: No se encontró la liga '{league_name}'. "
                    f"Ligas disponibles: {', '.join(leagues)}. "
                    "INSTRUCCIÓN: Informa al usuario y pregunta por otra liga.")
        
        # Formatear tabla
        header = f"CLASIFICACIÓN {result['league_name'].upper()} (Temporada 23-24):"
        table_lines = []
        table_lines.append(f"{'Pos':>3} | {'Equipo':<25} | {'Pts':>3} | {'PJ':>2} | {'PG':>2} | {'PE':>2} | {'PP':>2} | {'GF':>3} | {'GC':>3}")
        table_lines.append("-" * 80)
        for row in result['table']:
            table_lines.append(
                f"{row['pos']:>3} | {row['team']:<25} | {row['pts']:>3} | {row['pj']:>2} | {row['pg']:>2} | {row['pe']:>2} | {row['pp']:>2} | {row['gf']:>3} | {row['gc']:>3}"
            )
        
        table_str = "\n".join(table_lines)
        
        return (f"ÉXITO:\n{header}\n{table_str}\n\n"
                "INSTRUCCIÓN OBLIGATORIA: Muestra esta tabla de clasificación COMPLETA al usuario tal cual, manteniendo la alineación. "
                "Pos = Posición, Pts = Puntos, PJ = Partidos Jugados, PG = Ganados, PE = Empatados, PP = Perdidos, GF = Goles a Favor, GC = Goles en Contra. "
                "REGLA ESTRICTA: NO uses Markdown. Muestra la tabla como texto plano alineado.")
        
    except Exception as e:
        return f"Error al obtener clasificación: {e}"


# Definimos la función para Voronoi táctico
def generate_voronoi_tactical(team_atk: str, phase_atk: str, team_def: str, phase_def: str) -> str:
    """
    Genera un mapa de Voronoi táctico enfrentando la estructura de dos equipos.
    El usuario dice 'Voronoi de X en ataque vs Y en defensa'.
    El primer equipo se dibuja con su estructura ofensiva y el segundo con su defensiva (o viceversa).
    
    Parámetros:
    - team_atk (str): Nombre del primer equipo mencionado.
    - phase_atk (str): Fase del primer equipo: "ofensiva" o "defensiva".
    - team_def (str): Nombre del segundo equipo mencionado.
    - phase_def (str): Fase del segundo equipo: "ofensiva" o "defensiva".
    
    Retorna:
    Mensaje con ruta de imagen y datos de análisis.
    """
    try:
        # Buscar info de ambos equipos
        info_1 = get_team_info(team_atk)
        if not info_1:
            all_teams = get_all_teams()
            matches = [t for t in all_teams if team_atk.lower() in t.lower()]
            if matches:
                return f"ERROR: No se encontró '{team_atk}'. Quizás quisiste decir: {', '.join(matches[:5])}."
            return f"ERROR: No se encontró el equipo '{team_atk}'. Usa un nombre de equipo de las 5 grandes ligas europeas."
        
        info_2 = get_team_info(team_def)
        if not info_2:
            all_teams = get_all_teams()
            matches = [t for t in all_teams if team_def.lower() in t.lower()]
            if matches:
                return f"ERROR: No se encontró '{team_def}'. Quizás quisiste decir: {', '.join(matches[:5])}."
            return f"ERROR: No se encontró el equipo '{team_def}'. Usa un nombre de equipo de las 5 grandes ligas europeas."
        
        # Determinar estructuras según la fase solicitada
        phase_1 = phase_atk.strip().lower() if phase_atk else "ofensiva"
        phase_2 = phase_def.strip().lower() if phase_def else "defensiva"
        
        if "ofens" in phase_1 or "ataq" in phase_1 or "attack" in phase_1:
            struct_1 = info_1['offensive_structure']
            label_1 = "Ataque"
        else:
            struct_1 = info_1['deffensive_structure']
            label_1 = "Defensa"
        
        if "ofens" in phase_2 or "ataq" in phase_2 or "attack" in phase_2:
            struct_2 = info_2['offensive_structure']
            label_2 = "Ataque"
        else:
            struct_2 = info_2['deffensive_structure']
            label_2 = "Defensa"
        
        team_1_name = info_1['team']
        team_2_name = info_2['team']
        
        # Generar el Voronoi
        resultado = plot_voronoi_tactical(team_1_name, struct_1, team_2_name, struct_2)
        
        if not resultado:
            return "ERROR: No se pudo generar el mapa de Voronoi."
        
        file_path = resultado['path']
        
        import json
        voronoi_payload = {
            "atk_pts": [list(pt) for pt in resultado['atk_pts']],
            "def_pts": [list(pt) for pt in resultado['def_pts']],
            "atk_color": resultado['atk_color'],
            "def_color": resultado['def_color']
        }
        voronoi_json_str = json.dumps(voronoi_payload)
        
        analysis = (
            f"DATOS DEL VORONOI TÁCTICO:\n"
            f"  {team_1_name} ({label_1}): Estructura {struct_1} ({info_1['league']})\n"
            f"  {team_2_name} ({label_2}): Estructura {struct_2} ({info_2['league']})\n"
            f"  Formación principal de {team_1_name}: {info_1['common-formation']}\n"
            f"  Formación principal de {team_2_name}: {info_2['common-formation']}\n"
            f"  Jugadores de {team_1_name} en zona media: {resultado['atk_in_midfield']}\n"
            f"  Jugadores de {team_2_name} en zona media: {resultado['def_in_midfield']}\n\n"
            f"[VORONOI_DATA: {voronoi_json_str}]"
        )
        
        return (f"ÉXITO: Voronoi táctico generado en {file_path}\n\n"
                f"{analysis}\n\n"
                f"INSTRUCCIÓN OBLIGATORIA: En tu respuesta final, DEBES incluir textualmente la ruta {file_path} exactamente como está escrita al PRINCIPIO de tu mensaje. "
                "Y OBLIGATORIAMENTE DEBES incluir la etiqueta [VORONOI_DATA: ...] entera exactamente como se muestra arriba, SIN MODIFICAR NADA. "
                "DESPUÉS, redacta un análisis y conclusión estricta en base a las formaciones enfrentadas. Analiza el control de espacios, la organización estructural, el pressing y la ocupación de zonas basado en la superioridad numérica del mediocampo reportada arriba. "
                "REGLA ESTRICTA: NO inventes información. Si un equipo no tiene ventaja numérica en el medio, menciónalo. NO uses Markdown (ni asteriscos ni #) en tu informe.")
        
    except Exception as e:
        return f"Error al generar Voronoi táctico: {e}"


# =============================================================================================================
# FUNCIONES DE CONSULTAS BÁSICAS DE EQUIPOS (Team_Dataset.csv)
# Estas funciones permiten consultar datos de equipos: listar equipos por liga, ver estadísticas
# completas de un equipo, y obtener rankings de mejores/peores equipos en una estadística.
# Todas incluyen blindaje: si no se encuentra un equipo, liga o estadística, se sugieren alternativas.
# =============================================================================================================

def get_league_teams_info(league_name: str) -> str:
    """
    Lista todos los equipos de una liga con su posición y formación principal.
    Incluye blindaje cuando no se reconoce la liga, sugiriendo las opciones disponibles.

    Parámetros:
    - league_name (str): Nombre de la liga (puede ser en español: "Premier", "La Liga", etc.)

    Retorna:
    Un string formateado con la lista de equipos o un mensaje de error con sugerencias.
    """
    try:
        # Si no se proporcionó nombre de liga, listamos las disponibles
        if not league_name or str(league_name).strip() == "":
            leagues = get_available_leagues()
            return (f"INFO: Ligas disponibles: {', '.join(leagues)}.\n"
                    "INSTRUCCIÓN: Pregúntale al usuario de qué liga quiere ver los equipos. "
                    "Puede decir: Premier League, La Liga, Serie A, Bundesliga o Ligue 1. "
                    "REGLA: NO uses Markdown en tu respuesta.")

        # Intentamos obtener los equipos de la liga
        result = get_league_teams(league_name)

        # Si no se encontró la liga, mostramos las opciones disponibles
        if not result:
            leagues = get_available_leagues()
            return (f"ERROR: No se encontró la liga '{league_name}'. "
                    f"Las ligas disponibles son: {', '.join(leagues)}. "
                    "INSTRUCCIÓN: Informa al usuario que esa liga no está disponible y muéstrale las opciones.")

        # Construimos la lista formateada de equipos
        header = f"EQUIPOS DE {result['league_name'].upper()} (Temporada 23-24) — {result['total_teams']} equipos:"
        lines = []
        for t in result['teams']:
            lines.append(f"  {t['pos']:>2}. {t['team']:<25} | {t['pts']} pts | Formación: {t['formation']}")

        lista_str = "\n".join(lines)
        return (f"ÉXITO:\n{header}\n{lista_str}\n\n"
                "INSTRUCCIÓN OBLIGATORIA: Muestra esta lista COMPLETA al usuario manteniendo la alineación. "
                "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #). Texto plano.")

    except Exception as e:
        return f"Error al obtener equipos de la liga: {e}"


def get_team_statistics(team_name: str) -> str:
    """
    Obtiene TODAS las estadísticas de un equipo traducidas al español, incluyendo su puesto
    en la liga para cada estadística. Incluye blindaje con sugerencias de nombres similares.

    Parámetros:
    - team_name (str): Nombre del equipo (ej: "Arsenal", "Barcelona", "Bayern")

    Retorna:
    Un string formateado con todas las estadísticas o un mensaje de error con sugerencias.
    """
    try:
        # Validamos que se haya proporcionado un nombre
        if not team_name or str(team_name).strip() == "":
            return ("ERROR: Debes proporcionar el nombre de un equipo. "
                    "INSTRUCCIÓN: Pregúntale al usuario qué equipo quiere consultar.")

        # Intentamos obtener las estadísticas del equipo
        result = get_team_full_stats(team_name)

        # Si no se encontró, buscamos sugerencias de nombres similares
        if not result:
            suggestions = search_team_suggestions(team_name)
            if suggestions:
                sug_str = ", ".join(suggestions)
                return (f"ERROR: No encontré al equipo '{team_name}'. "
                        f"Tal vez te refieras a: {sug_str}. "
                        "INSTRUCCIÓN: Muestra estas sugerencias al usuario y pregúntale cuál quiso decir.")
            else:
                return (f"ERROR: No encontré al equipo '{team_name}' en la base de datos. "
                        "INSTRUCCIÓN: Pídele al usuario que verifique la ortografía o intente con otro nombre.")

        # Construimos el reporte formateado con todas las estadísticas en español
        header = f"ESTADÍSTICAS DE {result['team'].upper()} ({result['league']}) — Temporada 23-24:"
        lines = []
        for s in result['stats']:
            # Si tiene puesto en liga, lo mostramos
            if s['puesto'] is not None:
                lines.append(f"  {s['nombre']}: {s['valor']} (Puesto {s['puesto']} de {result['total_in_league']} en su liga)")
            else:
                lines.append(f"  {s['nombre']}: {s['valor']}")

        stats_str = "\n".join(lines)
        return (f"ÉXITO:\n{header}\n{stats_str}\n\n"
                "INSTRUCCIÓN OBLIGATORIA: Muestra TODAS las estadísticas al usuario tal como están, "
                "manteniendo el formato. Después, haz un breve análisis del perfil del equipo. "
                "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #). Texto plano.")

    except Exception as e:
        return f"Error al obtener estadísticas del equipo: {e}"


def get_stat_ranking(league_name: str, stat_name: str, top: bool = True, limit: int = 5) -> str:
    """
    Obtiene los mejores o peores equipos de una liga en una estadística específica.
    Incluye blindaje cuando no se reconoce la liga, la estadística, o ambas.

    Parámetros:
    - league_name (str): Nombre de la liga (español o abreviado)
    - stat_name (str): Estadística en español (ej: "goles", "posesión", "entradas")
    - top (bool): True para los mejores, False para los peores
    - limit (int): Número de equipos a mostrar (default 5)

    Retorna:
    Un string formateado con el ranking o un mensaje de error con sugerencias.
    """
    try:
        # Si falta la liga, listamos las disponibles
        if not league_name or str(league_name).strip() == "":
            leagues = get_available_leagues()
            return (f"INFO: Ligas disponibles: {', '.join(leagues)}.\n"
                    "INSTRUCCIÓN: Pregúntale al usuario de qué liga quiere ver el ranking.")

        # Si falta la estadística, listamos las disponibles en español
        if not stat_name or str(stat_name).strip() == "":
            stats_es = get_available_stats_es()
            return (f"INFO: Estadísticas disponibles: {', '.join(stats_es)}.\n"
                    "INSTRUCCIÓN: Pregúntale al usuario en qué estadística quiere ver el ranking.")

        # Intentamos obtener el ranking
        result = get_league_ranking_by_stat(league_name, stat_name, top=top, limit=limit)

        # Si no se encontró la liga
        if result is None:
            leagues = get_available_leagues()
            return (f"ERROR: No se encontró la liga '{league_name}'. "
                    f"Las ligas disponibles son: {', '.join(leagues)}. "
                    "INSTRUCCIÓN: Informa al usuario y pregunta por otra liga.")

        # Si no se reconoció la estadística
        if isinstance(result, dict) and result.get('stat_not_found'):
            stats_es = get_available_stats_es()
            return (f"ERROR: No reconocí la estadística '{stat_name}'. "
                    f"Las estadísticas disponibles son: {', '.join(stats_es)}. "
                    "INSTRUCCIÓN: Muestra al usuario las estadísticas disponibles y pregúntale cuál quiere consultar.")

        # Construimos el ranking formateado
        direction = "MEJORES" if top else "PEORES"
        header = f"TOP {limit} {direction} EN {result['stat_name_es'].upper()} — {result['league_name']} (Temporada 23-24):"
        lines = []
        for i, r in enumerate(result['ranking'], 1):
            lines.append(f"  {i}. {r['team']:<25} | {result['stat_name_es']}: {r['valor']} (Puesto {r['puesto_en_liga']} de {result['total_in_league']})")

        ranking_str = "\n".join(lines)
        return (f"ÉXITO:\n{header}\n{ranking_str}\n\n"
                "INSTRUCCIÓN OBLIGATORIA: Muestra este ranking COMPLETO al usuario manteniendo el formato. "
                "Después, haz un breve análisis comparativo de los equipos listados. "
                "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #). Texto plano.")

    except Exception as e:
        return f"Error al obtener ranking: {e}"


# =============================================================================================================
# DICCIONARIO DE TRADUCCIÓN DE ESTADÍSTICAS DE JUGADOR (Per 90 Minutes)
# Convierte los nombres de columna del CSV de FBRef al español para las respuestas al usuario.
# =============================================================================================================
PLAYER_STAT_EN_TO_ES = {
    # --- Ofensivas ---
    'Per 90 Minutes_Gls': 'Goles',
    'Per 90 Minutes_xG': 'Goles Esperados (xG)',
    'Per 90 Minutes_Ast': 'Asistencias',
    'Per 90 Minutes_Expected_xA': 'Asistencias Esperadas (xA)',
    'Per 90 Minutes_npxG': 'xG sin Penales',
    'Per 90 Minutes_xG+xAG': 'xG + xA',
    'Per 90 Minutes_G+A': 'Goles + Asistencias',
    'Per 90 Minutes_Performance_SoTA': 'Tiros a Puerta',
    # --- Pases y creación ---
    'Per 90 Minutes_Total_Cmp': 'Pases Completados',
    'Per 90 Minutes_KP': 'Pases Clave',
    'Per 90 Minutes_PrgP': 'Pases Progresivos',
    'Per 90 Minutes_PrgC': 'Conducciones Progresivas',
    'Per 90 Minutes_PrgR': 'Recepciones Progresivas',
    'Per 90 Minutes_1/3': 'Pases al Tercio Final',
    'Per 90 Minutes_PPA': 'Pases al Área',
    'Per 90 Minutes_CrsPA': 'Centros al Área',
    'Per 90 Minutes_Long_Cmp': 'Pases Largos Completados',
    'Per 90 Minutes_Short_Cmp': 'Pases Cortos Completados',
    'Per 90 Minutes_Medium_Cmp': 'Pases Medios Completados',
    # --- Defensivas ---
    'Per 90 Minutes_Tackles_Tkl': 'Entradas',
    'Per 90 Minutes_Tackles_TklW': 'Entradas Ganadas',
    'Per 90 Minutes_Int': 'Intercepciones',
    'Per 90 Minutes_Clr': 'Despejes',
    'Per 90 Minutes_Blocks_Blocks': 'Bloqueos',
    'Per 90 Minutes_Challenges_Tkl': 'Duelos Ganados',
    'Per 90 Minutes_Tkl+Int': 'Entradas + Intercepciones',
    'Per 90 Minutes_Err': 'Errores',
    # --- Portero ---
    'Per 90 Minutes_Performance_Saves': 'Atajadas',
    'Per 90 Minutes_Performance_CS': 'Porterías a Cero',
    'Per 90 Minutes_Penalty Kicks_PKsv': 'Penales Atajados',
    # --- Disciplina ---
    'Per 90 Minutes_CrdY': 'Tarjetas Amarillas',
    'Per 90 Minutes_CrdR': 'Tarjetas Rojas',
}

# =============================================================================================================
# ESTADÍSTICAS PREDETERMINADAS POR POSICIÓN
# Define las 7 stats clave para el análisis básico y las extendidas para el completo.
# =============================================================================================================
STATS_BASICO_POR_POSICION = {
    'FW': [
        'Per 90 Minutes_Gls', 'Per 90 Minutes_xG', 'Per 90 Minutes_Ast',
        'Per 90 Minutes_Expected_xA', 'Per 90 Minutes_Performance_SoTA',
        'Per 90 Minutes_PrgC', 'Per 90 Minutes_npxG',
    ],
    'MF': [
        'Per 90 Minutes_Total_Cmp', 'Per 90 Minutes_KP', 'Per 90 Minutes_PrgP',
        'Per 90 Minutes_PrgC', 'Per 90 Minutes_Tackles_Tkl',
        'Per 90 Minutes_xG+xAG', 'Per 90 Minutes_Ast',
    ],
    'DF': [
        'Per 90 Minutes_Tackles_Tkl', 'Per 90 Minutes_Int', 'Per 90 Minutes_Clr',
        'Per 90 Minutes_Blocks_Blocks', 'Per 90 Minutes_Challenges_Tkl',
        'Per 90 Minutes_Total_Cmp', 'Per 90 Minutes_PrgP',
    ],
    'GK': [
        'Per 90 Minutes_Performance_Saves', 'Per 90 Minutes_Performance_CS',
        'Per 90 Minutes_Performance_SoTA', 'Per 90 Minutes_Penalty Kicks_PKsv',
        'Per 90 Minutes_Long_Cmp', 'Per 90 Minutes_Total_Cmp', 'Per 90 Minutes_PrgP',
    ],
}

# Stats ADICIONALES para el análisis completo (evalúan rendimiento integral)
STATS_EXTRA_COMPLETO = {
    'FW': [
        'Per 90 Minutes_Tackles_Tkl', 'Per 90 Minutes_Int', 'Per 90 Minutes_KP',
        'Per 90 Minutes_PrgR', 'Per 90 Minutes_G+A',
    ],
    'MF': [
        'Per 90 Minutes_Gls', 'Per 90 Minutes_xG', 'Per 90 Minutes_Performance_SoTA',
        'Per 90 Minutes_Int', 'Per 90 Minutes_Clr', 'Per 90 Minutes_Blocks_Blocks',
    ],
    'DF': [
        'Per 90 Minutes_Gls', 'Per 90 Minutes_xG', 'Per 90 Minutes_Ast',
        'Per 90 Minutes_KP', 'Per 90 Minutes_1/3', 'Per 90 Minutes_PrgC',
    ],
    'GK': [
        'Per 90 Minutes_Short_Cmp', 'Per 90 Minutes_Medium_Cmp',
    ],
}

# Alias de estadísticas de jugador en español para búsquedas del usuario
PLAYER_STAT_ES_TO_EN = {
    'goles': 'Per 90 Minutes_Gls', 'goles por 90': 'Per 90 Minutes_Gls',
    'xg': 'Per 90 Minutes_xG', 'goles esperados': 'Per 90 Minutes_xG',
    'asistencias': 'Per 90 Minutes_Ast',
    'xa': 'Per 90 Minutes_Expected_xA', 'asistencias esperadas': 'Per 90 Minutes_Expected_xA',
    'pases': 'Per 90 Minutes_Total_Cmp', 'pases completados': 'Per 90 Minutes_Total_Cmp',
    'pases clave': 'Per 90 Minutes_KP',
    'pases progresivos': 'Per 90 Minutes_PrgP',
    'conducciones': 'Per 90 Minutes_PrgC', 'conducciones progresivas': 'Per 90 Minutes_PrgC',
    'entradas': 'Per 90 Minutes_Tackles_Tkl', 'tackles': 'Per 90 Minutes_Tackles_Tkl',
    'intercepciones': 'Per 90 Minutes_Int',
    'despejes': 'Per 90 Minutes_Clr',
    'bloqueos': 'Per 90 Minutes_Blocks_Blocks',
    'duelos': 'Per 90 Minutes_Challenges_Tkl', 'duelos ganados': 'Per 90 Minutes_Challenges_Tkl',
    'tiros': 'Per 90 Minutes_Performance_SoTA', 'tiros a puerta': 'Per 90 Minutes_Performance_SoTA',
    'atajadas': 'Per 90 Minutes_Performance_Saves',
    'porterias a cero': 'Per 90 Minutes_Performance_CS', 'porterías a cero': 'Per 90 Minutes_Performance_CS',
    'xg sin penales': 'Per 90 Minutes_npxG',
    'goles y asistencias': 'Per 90 Minutes_G+A',
    'xg + xa': 'Per 90 Minutes_xG+xAG',
    'recepciones': 'Per 90 Minutes_PrgR', 'recepciones progresivas': 'Per 90 Minutes_PrgR',
    'pases al area': 'Per 90 Minutes_PPA', 'pases al área': 'Per 90 Minutes_PPA',
    'centros al area': 'Per 90 Minutes_CrsPA', 'centros al área': 'Per 90 Minutes_CrsPA',
    'errores': 'Per 90 Minutes_Err',
}


def _resolve_player_position(pos_str):
    """
    Resuelve la posición principal de un jugador a partir del string del CSV.
    El CSV usa formatos como 'FW', 'MF,DF', 'FW,MF', etc.
    Retorna la posición principal: 'FW', 'MF', 'DF' o 'GK'.
    """
    pos = str(pos_str).upper()
    if 'GK' in pos:
        return 'GK'
    # La primera posición listada es la principal
    if pos.startswith('FW'):
        return 'FW'
    if pos.startswith('MF'):
        return 'MF'
    if pos.startswith('DF'):
        return 'DF'
    # Fallback: si contiene alguna posición conocida
    for p in ['FW', 'MF', 'DF']:
        if p in pos:
            return p
    return 'MF'  # Default seguro


def _build_team_context(club_name):
    """
    Genera un párrafo de contexto del equipo del jugador usando Team_Dataset.csv.
    Cruza el nombre del club del jugador con los datos del dataset de equipos.

    Parámetros:
    - club_name (str): Nombre del club del jugador (de FBRef)

    Retorna:
    Un string con el contexto formateado, o un string vacío si no se encontró el equipo.
    """
    try:
        # Intentamos encontrar el equipo en Team_Dataset.csv
        team_info = get_team_info(club_name)
        if not team_info:
            return ""

        # Extraemos los datos relevantes para el contexto
        team = team_info.get('team', club_name)
        league = team_info.get('league', '?')
        pos_liga = team_info.get('position', '?')
        pts = team_info.get('points', '?')
        gf = team_info.get('goals_scored', '?')
        gc = team_info.get('goals conceded', '?')
        poss = team_info.get('ball_possession', '?')
        big_ch = team_info.get('big_chances', '?')
        formation = team_info.get('common-formation', '?')

        # Posiciones en liga para cada estadística
        pos_gf = team_info.get('position_in_goals_scored', '?')
        pos_gc = team_info.get('position_in_goals_conceded', '?')
        pos_poss = team_info.get('position_in_ball_possession', '?')
        pos_bc = team_info.get('position_in_big_chances', '?')

        # Contamos equipos en la liga para dar contexto del puesto
        total = len([t for t in get_all_teams() if get_team_info(t) and get_team_info(t).get('league') == league]) if league != '?' else '?'
        # Simplificamos: usamos un valor fijo por liga
        totals = {'Premier League': 20, 'La Liga': 20, 'Serie A': 20, 'Bundesliga': 18, 'Ligue 1': 18}
        total = totals.get(league, '?')

        context = (
            f"\nCONTEXTO DEL EQUIPO:\n"
            f"{team} terminó en la posición {pos_liga} de {league} con {pts} puntos. "
            f"Formación principal: {formation}. "
            f"Goles anotados: {gf} (puesto {pos_gf}/{total}), "
            f"Goles recibidos: {gc} (puesto {pos_gc}/{total}). "
            f"Posesión: {poss} (puesto {pos_poss}/{total}). "
            f"Ocasiones claras: {big_ch} (puesto {pos_bc}/{total}).\n"
        )
        return context

    except Exception:
        return ""


def _find_player_row(df, player_name):
    """
    Busca un jugador en el DataFrame por nombre (corto o completo) con normalización Unicode.
    Si no encuentra exacto, usa difflib para sugerir nombres similares.

    Retorna:
    Tupla (row, error_msg). Si encontró: (Series, None). Si no: (None, str con error/sugerencias).
    """
    # Normalizamos el nombre para eliminar acentos
    p_clean = unicodedata.normalize('NFKD', player_name).encode('ASCII', 'ignore').decode('utf-8')
    sn_clean = df['short_name'].astype(str).str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')
    pl_clean = df['player'].astype(str).str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')

    # Búsqueda por nombre corto o completo
    p_data = df[sn_clean.str.contains(p_clean, case=False, na=False) | pl_clean.str.contains(p_clean, case=False, na=False)]

    if p_data.empty:
        # Búsqueda difusa con difflib
        all_names = df['short_name'].dropna().tolist()
        matches = difflib.get_close_matches(player_name, all_names, n=5, cutoff=0.4)
        if matches:
            sug = ", ".join(matches)
            return None, f"ERROR: No encontré a '{player_name}'. Tal vez te refieras a: {sug}. INSTRUCCIÓN: Muestra estas sugerencias al usuario."
        return None, f"ERROR: No encontré a '{player_name}' en la base de datos. INSTRUCCIÓN: Pídele al usuario que verifique el nombre."

    # Deduplicamos por minutos (cedidos pueden aparecer dos veces)
    p_data = p_data.sort_values(by='Playing Time_Min', ascending=False)
    return p_data.iloc[0], None


def get_player_basic_analysis(player_name: str) -> str:
    """
    Genera un análisis básico de scouting de un jugador: 7 estadísticas clave de su posición
    con percentiles, más un contexto breve del equipo donde juega.

    Parámetros:
    - player_name (str): Nombre del jugador

    Retorna:
    String formateado con las stats traducidas al español y contexto del equipo.
    """
    try:
        if not player_name or str(player_name).strip() == "":
            return "ERROR: Debes proporcionar el nombre de un jugador. INSTRUCCIÓN: Pregúntale al usuario qué jugador quiere analizar."

        # Cargamos el dataset de jugadores
        df = pd.read_csv('data/raw/fifa_fbref_2324.csv', low_memory=False)
        df = df.fillna(0)

        # Buscamos al jugador
        row, error = _find_player_row(df, player_name)
        if row is None:
            return error

        # Determinamos la posición principal y obtenemos las stats correspondientes
        pos = _resolve_player_position(row['pos'])
        stats_cols = STATS_BASICO_POR_POSICION.get(pos, STATS_BASICO_POR_POSICION['MF'])

        # Función auxiliar para obtener un valor de forma segura
        def g(col):
            val = row.get(col, 0)
            return val if pd.notna(val) else 0

        # Construimos el encabezado con info básica del jugador
        header = (
            f"ANÁLISIS BÁSICO DE {row['short_name']} ({row['club_name']} - {row['league_name']}):\n"
            f"Posición: {row['pos']} | Edad: {row.get('age_fifa', 'N/A')} | "
            f"Valor: €{row.get('value_eur', 0):,.0f} | "
            f"Partidos: {g('Playing Time_MP')} | Minutos: {g('Playing Time_Min')}\n"
        )

        # Calculamos percentiles y construimos las stats en español
        stats_lines = []
        for col in stats_cols:
            if col not in df.columns:
                continue
            nombre_es = PLAYER_STAT_EN_TO_ES.get(col, col)
            valor = float(g(col))
            # Calculamos el percentil del jugador vs todos los jugadores de las Top 5 ligas
            all_vals = df[col].astype(float)
            percentil = int(scipy_stats.percentileofscore(all_vals, valor, kind='weak'))
            stats_lines.append(f"  {nombre_es}: {valor:.2f} por 90 min (Percentil {percentil})")

        stats_str = "\n".join(stats_lines)

        # Construimos el contexto del equipo
        team_context = _build_team_context(row['club_name'])

        return (
            f"ÉXITO:\n{header}\nEstadísticas clave de su posición ({pos}) por 90 minutos:\n{stats_str}\n"
            f"{team_context}\n"
            "INSTRUCCIÓN OBLIGATORIA: Redacta un análisis breve del jugador basándote en sus estadísticas "
            "y el contexto de su equipo. Identifica sus fortalezas (percentiles altos) y áreas de mejora (percentiles bajos). "
            "Contextualiza su rendimiento explicando si el estilo de su equipo favorece o afecta sus números. "
            "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #). Texto plano."
        )

    except Exception as e:
        return f"Error al generar análisis básico: {e}"


def get_player_complete_analysis(player_name: str) -> str:
    """
    Genera un análisis completo de scouting: stats extendidas (ofensivas + defensivas),
    gráfico de radar con percentiles, y contexto profundo del equipo.

    Parámetros:
    - player_name (str): Nombre del jugador

    Retorna:
    String formateado con stats completas, ruta del radar, y contexto del equipo.
    """
    try:
        if not player_name or str(player_name).strip() == "":
            return "ERROR: Debes proporcionar el nombre de un jugador. INSTRUCCIÓN: Pregúntale al usuario qué jugador quiere analizar."

        # Cargamos el dataset de jugadores
        df = pd.read_csv('data/raw/fifa_fbref_2324.csv', low_memory=False)
        df = df.fillna(0)

        # Buscamos al jugador
        row, error = _find_player_row(df, player_name)
        if row is None:
            return error

        # Determinamos posición y obtenemos stats básicas + extendidas
        pos = _resolve_player_position(row['pos'])
        stats_basicas = STATS_BASICO_POR_POSICION.get(pos, STATS_BASICO_POR_POSICION['MF'])
        stats_extra = STATS_EXTRA_COMPLETO.get(pos, [])
        # Combinamos sin duplicados
        all_stats = list(dict.fromkeys(stats_basicas + stats_extra))

        def g(col):
            val = row.get(col, 0)
            return val if pd.notna(val) else 0

        # Encabezado con info del jugador
        header = (
            f"ANÁLISIS COMPLETO DE {row['short_name']} ({row['club_name']} - {row['league_name']}):\n"
            f"Posición: {row['pos']} | Edad: {row.get('age_fifa', 'N/A')} | "
            f"Valor: €{row.get('value_eur', 0):,.0f} | "
            f"Partidos: {g('Playing Time_MP')} | Minutos: {g('Playing Time_Min')}\n"
        )

        # Stats de su posición (ofensivas/clave)
        pos_lines = ["\nEstadísticas de su posición (por 90 minutos):"]
        for col in stats_basicas:
            if col not in df.columns:
                continue
            nombre_es = PLAYER_STAT_EN_TO_ES.get(col, col)
            valor = float(g(col))
            percentil = int(scipy_stats.percentileofscore(df[col].astype(float), valor, kind='weak'))
            pos_lines.append(f"  {nombre_es}: {valor:.2f} (Percentil {percentil})")

        # Stats extendidas (rendimiento integral)
        ext_lines = ["\nEstadísticas extendidas (rendimiento integral):"]
        for col in stats_extra:
            if col not in df.columns:
                continue
            nombre_es = PLAYER_STAT_EN_TO_ES.get(col, col)
            valor = float(g(col))
            percentil = int(scipy_stats.percentileofscore(df[col].astype(float), valor, kind='weak'))
            ext_lines.append(f"  {nombre_es}: {valor:.2f} (Percentil {percentil})")

        # Generamos el radar automáticamente usando las stats básicas de su posición
        # Traducimos las etiquetas al español para que el radar no muestre nombres del dataset
        labels_es = [PLAYER_STAT_EN_TO_ES.get(m, m.replace('Per 90 Minutes_', '')) for m in stats_basicas]
        radar_result = plot_radar_comparison(row['short_name'], None, metrics=stats_basicas, labels_es=labels_es)
        radar_str = ""
        if radar_result and 'path' in radar_result:
            radar_str = f"\nGráfico de radar generado en: {radar_result['path']}\n"

        # Contexto del equipo
        team_context = _build_team_context(row['club_name'])

        all_stats_str = "\n".join(pos_lines) + "\n" + "\n".join(ext_lines)

        return (
            f"ÉXITO:\n{header}{all_stats_str}\n{radar_str}{team_context}\n"
            f"INSTRUCCIÓN OBLIGATORIA: {'Incluye la ruta ' + radar_result['path'] + ' al PRINCIPIO de tu mensaje. ' if radar_result and 'path' in radar_result else ''}"
            "Redacta un análisis profundo del jugador que incluya: "
            "1) Perfil ofensivo basado en sus stats de posición, "
            "2) Perfil defensivo/integral basado en las stats extendidas, "
            "3) Cómo el estilo de su equipo (posesión, goles, ocasiones) impacta su rendimiento, "
            "4) Conclusión general con fortalezas y áreas de mejora. "
            "Adapta las conclusiones a su posición: para un delantero enfócate en gol, para un defensa en solidez, etc. "
            "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #). Texto plano."
        )

    except Exception as e:
        return f"Error al generar análisis completo: {e}"


def get_player_stat_ranking(stat_name: str, position: str = 'all', league: str = 'all', limit: int = 10, top: bool = True) -> str:
    """
    Obtiene los mejores o peores jugadores en una estadística específica,
    con filtros opcionales por posición y liga.

    Parámetros:
    - stat_name (str): Estadística en español (ej: "goles", "asistencias", "entradas")
    - position (str): Posición a filtrar ('FW', 'MF', 'DF', 'GK', 'all')
    - league (str): Liga a filtrar (español o nombre oficial, 'all' para todas)
    - limit (int): Número de jugadores a mostrar
    - top (bool): True para los mejores, False para los peores

    Retorna:
    String formateado con el ranking o mensaje de error con sugerencias.
    """
    try:
        # Validamos que se proporcionó una estadística
        if not stat_name or str(stat_name).strip() == "":
            available = [PLAYER_STAT_EN_TO_ES[k] for k in list(PLAYER_STAT_EN_TO_ES.keys())[:15]]
            return (f"INFO: Estadísticas de jugador disponibles: {', '.join(available)}.\n"
                    "INSTRUCCIÓN: Pregúntale al usuario en qué estadística quiere ver el ranking.")

        # Traducimos la estadística del español al nombre de columna
        stat_col = PLAYER_STAT_ES_TO_EN.get(stat_name.strip().lower())
        if not stat_col:
            available = [PLAYER_STAT_EN_TO_ES[k] for k in list(PLAYER_STAT_EN_TO_ES.keys())[:15]]
            return (f"ERROR: No reconocí la estadística '{stat_name}'. "
                    f"Estadísticas disponibles: {', '.join(available)}. "
                    "INSTRUCCIÓN: Muestra al usuario las opciones y pregunta cuál quiere.")

        stat_name_es = PLAYER_STAT_EN_TO_ES.get(stat_col, stat_name)

        # Cargamos el dataset
        df = pd.read_csv('data/raw/fifa_fbref_2324.csv', low_memory=False)
        df = df.fillna(0)

        # Deduplicamos cedidos
        df = df.sort_values(by='Playing Time_Min', ascending=False).drop_duplicates(subset=['player'])

        # Filtramos por minutos mínimos (al menos 450 minutos = ~5 partidos completos)
        df = df[df['Playing Time_Min'] >= 450]

        # Filtro por posición
        if position and position.lower() != 'all':
            df = df[df['pos'].str.contains(position.upper(), case=False, na=False)]

        # Filtro por liga
        if league and league.lower() != 'all':
            # Intentamos resolver alias de liga
            league_resolved = resolve_league_name(league)
            if league_resolved:
                df = df[df['league_name'] == league_resolved]
            else:
                df = df[df['league_name'].str.contains(league, case=False, na=False)]

        if stat_col not in df.columns:
            return f"ERROR: La columna '{stat_col}' no existe en el dataset."

        if df.empty:
            return "ERROR: No se encontraron jugadores con esos filtros."

        # Ordenamos por la estadística
        df_sorted = df.sort_values(by=stat_col, ascending=not top).head(limit)

        # Construimos el ranking
        direction = "MEJORES" if top else "PEORES"
        pos_filter = f" ({position.upper()})" if position and position.lower() != 'all' else ""
        league_filter = f" en {league}" if league and league.lower() != 'all' else " (Top 5 Ligas)"

        header = f"TOP {limit} {direction} EN {stat_name_es.upper()}{pos_filter}{league_filter} (Temporada 23-24):"
        lines = []
        for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
            val = float(row[stat_col])
            lines.append(f"  {i}. {row['short_name']:<22} | {row['club_name']:<20} | {row['pos']:<6} | {stat_name_es}: {val:.2f}")

        ranking_str = "\n".join(lines)
        return (f"ÉXITO:\n{header}\n{ranking_str}\n\n"
                "INSTRUCCIÓN OBLIGATORIA: Muestra este ranking COMPLETO al usuario. "
                "Haz un breve análisis de los jugadores destacados. "
                "REGLA ESTRICTA: NO uses Markdown (ni asteriscos ni #). Texto plano.")

    except Exception as e:
        return f"Error al obtener ranking de jugadores: {e}"
