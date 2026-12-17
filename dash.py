from curl_cffi import requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from matplotlib.colors import LinearSegmentedColormap
import pytz
import unicodedata
import os
import re
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import logging

# Limit OpenMP/BLAS threads to avoid C-level thread explosion
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from pandas import DataFrame

pd.set_option('future.no_silent_downcasting', True)
logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)

#======================================================================================================================#
#  USER VARIABLES - UPDATE AS NEEDED
#======================================================================================================================#
# --- SPORTS AND LEAGUES ---
SPORT_LEAGUES = [
    ('🏐 Volleyball', 'womens-college-volleyball'),
    ('🏈 Football', 'college-football'),
    ('⚾ Baseball', 'mlb'),
    ('🏀 Basketball', 'nba'),
    ('🏈 Football', 'nfl'),
    ('🏀 Basketball', 'wnba'),
    ('🏒 Hockey', 'nhl'),
    ('🏀 Basketball', 'mens-college-basketball'),
    ('🏀 Basketball', 'womens-college-basketball'),
    ('🎾 Tennis', 'atp'),
    ('🎾 Tennis', 'wta'),
    ('⚽ Soccer', 'fifa.world')
]

# --- BROADCASTER CLASSIFICATION ---
BROADCAST_CABLE_NETWORKS = {
    'ABC', 'CBS', 'NBC', 'FOX', 'FS1', 'FS2', 'CW', 'ION',
    'ESPN', 'ESPN2', 'ESPNU', 'ESPNEWS',
    'TNT', 'TBS', 'TRUTV', 'USA',
    'NFLN', 'NBA TV', 'MLBN', 'NHLN', 'GOLF',
    'TELEMUNDO', 'UNIVISION', 'ACCN', 'SECN', 'BTN',
    'PAC-12 NETWORK', 'TENNIS CHANNEL', 'CBSSN'

}
STREAMING_NETWORKS = {
    'PEACOCK', 'PARAMOUNT+', 'APPLE TV+', 'HBO MAX', 'PRIME VIDEO', 'HULU', 'YOUTUBE'
}
NATIONAL_NETWORKS = BROADCAST_CABLE_NETWORKS | STREAMING_NETWORKS

ACCESSIBLE_NETWORKS = {
    'ABC', 'CBS', 'NBC', 'FOX', 'FS1', 'FS2', 'CW', 'ION',
    'ESPN', 'ESPN2', 'ESPNU', 'ESPNEWS',
    'TNT', 'TBS', 'TRUTV',
    'ACCN', 'SECN', 'BTN', 'TENNIS CHANNEL',
    'PEACOCK', 'PARAMOUNT+', 'APPLE TV+', 'HBO MAX', 'PRIME VIDEO', 'HULU', 'YOUTUBE',
    'ESPN+', 'MLB.TV', 'NHL POWER PLAY ON ESPN+', 'TC+', 'ACCNX',
}
# Normalize known variants/typos down to a canonical key before classifying
BROADCAST_ALIASES = {
    'ESPN UNLMTD': 'ESPN+',
    'ESPN UNLIMITED': 'ESPN+',
    'AMAZON PRIME VIDEO': 'PRIME VIDEO',
    'AMAZON PRIME': 'PRIME VIDEO',
    'FOX SPORTS 1': 'FS1',
    'FOX SPORTS 2': 'FS2',
    'THE CW': 'CW',
    'NFL NETWORK': 'NFLN',
    'USA NET': 'USA',
    'USA NETWORK': 'USA',
    'NHL NETWORK': 'NHLN',
    'ACC NETWORK': 'ACCN',
    'SEC NETWORK': 'SECN',
    'BIG TEN NETWORK': 'BTN',
    'GOLF CHANNEL': 'GOLF',
    'TELE': 'TELEMUNDO',
    'UNIV': 'UNIVISION',
    'APPLE TV': 'APPLE TV+',
    'MAX': 'HBO MAX',
    'NHL POWER PLAY': 'NHL POWER PLAY ON ESPN+',
    'SEC+': 'SECN+',
    'ACC NETWORK EXTRA': 'ACCNX',
    'ACC EXTRA': 'ACCNX',
    'B1G+': 'BTN+',
    'CBS SPORTS NETWORK': 'CBSSN'
}

# Pretty-cased display names for canonical network keys (only needed for
# multi-word / mixed-case brands — pure acronyms like ESPN, FOX, ACCN read
# fine in caps and don't need an entry)
DISPLAY_NAMES = {
    'APPLE TV+': 'Apple TV+',
    'HBO MAX': 'HBO Max',
    'PRIME VIDEO': 'Prime Video',
    'PEACOCK': 'Peacock',
    'PARAMOUNT+': 'Paramount+',
    'HULU': 'Hulu',
    'YOUTUBE': 'YouTube',
    'TC+': 'Tennis Channel+',
    'ACCNX': 'ACC Network Extra',
    'NHL POWER PLAY ON ESPN+': 'NHL Power Play on ESPN+',
    'BTN+': 'B1G+',
}

def canon_network(name):
    """Normalize a single broadcaster name for lookup"""
    key = name.strip().upper()
    return BROADCAST_ALIASES.get(key, key)

def classify_broadcast(raw_broadcast):
    """
    Given a raw (possibley slash-concateneted) broadcast string, return a tuple of:
        (display_name, is_national, is_accessible)

    is_national / is_accessible are each True if ANY component broadcast feed qualifities

    display_name is picked using a 5-level rank per item (lower wins):
        0 = accessible AND broadcast/cable
        1 = accessible AND streaming
        2 = broadcast/cable (not accessible)
        3 = national streaming (not accessible)
        4 = local / unrecognized
    """
    if not raw_broadcast or pd.isna(raw_broadcast):
        return None, False, False

    tokens = [t.strip() for t in str(raw_broadcast).split('/') if t.strip()]
    if not tokens:
        return None, False, False

    is_national = False
    is_accessible = False
    best_rank = 6
    best_token = tokens[0]
    for token in tokens:
        canon = canon_network(token)
        token_broadcast_cable = canon in BROADCAST_CABLE_NETWORKS
        token_streaming = canon in STREAMING_NETWORKS
        token_national = token_broadcast_cable or token_streaming
        token_accessible = canon in ACCESSIBLE_NETWORKS
        is_national = is_national or token_national
        is_accessible = is_accessible or token_accessible

        if token_accessible and token_broadcast_cable:
            rank = 0
        elif token_accessible and token_streaming:
            rank = 1
        elif token_broadcast_cable:
            rank = 2
        elif token_streaming:
            rank = 3
        elif token_accessible:
            rank = 4
        else:
            rank = 5
        if rank < best_rank:
            best_rank = rank
            best_token = DISPLAY_NAMES.get(canon, canon) if canon != token.strip().upper() else token

    return best_token, is_national, is_accessible


# --- TENNIS TOURNEY MAPPING ---
TOURNEY_MAP = {
    'National Bank Open presented by Rogers': 'Canadian Open',
    'Guadalajara Open presentado por Santander': 'Guadalajara Open',
    'SP Open': 'Sao Paulo Open',
    'Singapore Tennis Open presented by BNP Paribas': 'Singapore Open',
    'AITO Hangzhou Open': 'Hangzhou Open',
    'Kinoshita Group Japan Open Tennis Championships': 'Japan Open',
    'Rolex Shanghai Masters': 'Shanghai Masters',
    'Dongfeng Voyah Wuhan Open': 'Wuhan Open',
    'Grand Prix Auvergne-Rhône-Alpes': 'Lyon Open',
    'BNP Paribas Fortis European Open': 'European Open',
    'Kinoshita Group Japan Open': 'Japan Open',
    'BNB Ningbo Open': 'Ningbo Open',
    'Rolex Paris Masters': 'Paris Masters',
    'Prudential Hong Kong Tennis Open': 'Hong Kong Tennis Open',
    'Bybit Stockholm Open': 'Stockholm Open',
    'FAGE WTA Finals Indian Wells': 'WTA Finals',
    'Nitto ATP Finals': 'ATP Finals',
}

# --- ODDS API AND CACHING DETAILS ---
API_KEY = st.secrets.get('odds_api', {}).get('api_key', None)
REGIONS = 'us'  # uk | us | eu | au. Multiple can be specified if comma delimited
MARKETS = 'h2h'  # h2h | spreads | totals. Multiple can be specified if comma-delimited
ODDS_FORMAT = 'american'  # decimal | american
DATE_FORMAT = 'iso'  # iso | unix
LIVE_CACHE_TTL_SECONDS = 60 # 1 minute for live ESPN events
ODDS_API_SEMAPHORE = threading.Semaphore(2) # cap concurrent Odds API requests
GIST_WRITE_LOCK = threading.Lock()
#======================================================================================================================#
# Read in data
try:
    mults = pd.read_csv('mults.csv')
    tennis_mults = pd.read_csv('tennis_mults.csv')
    contrib = pd.read_csv('rank_contribution.csv') # Mapping ranks to contributions
    vb_ranks = pd.read_csv('volleyball_rankings.csv') # NCAA VB rankings
    mlb_rank = pd.read_csv('mlb_rank.csv') # MLB rankings
    wnba_rank = pd.read_csv('wnba_rank.csv') # WNBa rankings
    nfl_rank = pd.read_csv('nfl_rank.csv') # NFL rankings
    nhl_rank = pd.read_csv('nhl_rank.csv')
    nba_rank = pd.read_csv('nba_rank.csv')
    ncaa = pd.read_csv('ncaa_map.csv')  # NCAA ranks and name mapping
    atp_rank = pd.read_csv('atp_rankings.csv')
    wta_rank = pd.read_csv('wta_rankings.csv')
    fifa_rank = pd.read_csv('fifa_rank.csv')
    tv_data = pd.read_csv('broadcast_data.csv') # TV broadcast data
    ncaavb_winprob = pd.read_csv('ncaavb_wp\\ncaavb_winprob.csv')
    atp_winprob = pd.read_csv('tennis_wp/atp_2020s_wp_matrix.csv')
    wta_winprob = pd.read_csv('tennis_wp/wta_2020s_wp_matrix.csv')
except Exception as e:
    st.warning(f"Warning: Could not load one or more configuration CSVs. Error: {e}")

# Calculate "coarse" table for ATP and WTA winprobs
def build_coarse_table(exact_df, best_of_col='Best of', key_col='score_key',
                        wins_col='wins', n_col='total_matches'):
    coarse = exact_df.copy()
    # Drop only the trailing serve/receive flag (last underscore-token).
    # Works identically whether the key is 5 parts (sets/games) or
    # 7 parts (sets/games/tiebreak-score) -- everything before the last
    # token is preserved either way.
    coarse['coarse_key'] = coarse[key_col].str.rsplit('_', n=1).str[0]

    grouped = coarse.groupby([best_of_col, 'coarse_key'], as_index=False).agg(
        wins=(wins_col, 'sum'), n=(n_col, 'sum'))
    grouped['win_prob'] = grouped['wins'] / grouped['n']
    grouped['lookup_key'] = grouped[best_of_col].astype(str) + '_' + grouped['coarse_key']
    return grouped.set_index('lookup_key')['win_prob']

# at load time, once, next to atp_winprob / wta_winprob:
atp_coarse = build_coarse_table(atp_winprob)
wta_coarse = build_coarse_table(wta_winprob)

# Manual corrections for ATP and WTA player names in ranking data (to match ESPN data)
atp_dict = {'Botic van de Zandschulp': 'Botic Van De Zandschulp',
            'Coleman Wong': 'Chak Lam Coleman Wong',
            'Juncheng Shang': 'Shang Juncheng',
            'Jan Lennard Struff': 'Jan-Lennard Struff',
            'Yibing Wu': 'Wu Yibing',
            'Yunchaokete Bu': 'Bu Yunchaokete'}
wta_dict = {'Caty McNally': 'Catherine McNally',
            'Ludmilla Samsonova': 'Liudmila Samsonova',
            'Yulia Starodubtseva': 'Yuliia Starodubtseva',
            'Xinyu Wang': 'Wang Xinyu',
            'Xiyu Wang': 'Wang Xiyu',
            'Shuai Zhang': 'Zhang Shuai',
            'Mccartney Kessler': 'McCartney Kessler',
            'Carol Lee': 'Carol Young Suh Lee',
            'Qinwen Zheng': 'Zheng Qinwen',
            'Xiaodi You': 'You Xiaodi',
            'Hanyu Guo': 'Guo Hanyu'}
atp_rank['Player'] = atp_rank['Player'].replace(atp_dict)
wta_rank['Player'] = wta_rank['Player'].replace(wta_dict)

BASELINE_COLS = ['id', 'Total', 'home_odds_pre', 'away_odds_pre', 'Closeness_Score',
                 'commence_time_ET', 'merge_date', 'Game', 'startDate_UTC', 'odds_hint']

# Manual corrections for ATP and WTA player names in odds data (to match ESPN data)
TENNIS_PLAYER_MAP = {
    'aguilar daniel merida': 'daniel merida',
}

# Manual corrections for women's basketball teams
WBB_TEAM_MAP = {
    'Oklahoma St Cowgirls': 'Oklahoma St Cowboys',
    'Massachusetts Minutewomen': 'Massachusetts Minutemen'
}

#======================================================================================================================#
#  FUNCTIONS
#======================================================================================================================#
# --- Helper function to recursively flatten a dict ---
def flatten(obj, parent_key='', sep='_'):
    """Recursively flattens dicts and lists of unknown depth."""
    items = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            items.extend(flatten(v, new_key, sep=sep).items())
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
            items.extend(flatten(v, new_key, sep=sep).items())
    else:
        items.append((parent_key, obj))
    return dict(items)

def remove_diacritics(text):
    nfkd_form = unicodedata.normalize('NFKD', text)
    return "".join([c for c in nfkd_form if not unicodedata.category(c) == 'Mn'])

def normalize_name(name):
    # lowercase
    name = name.lower().strip()

    # remove accents ("Świątek" -> "swiatek")
    name = unicodedata.normalize('NFKD', name)
    name = ''.join(c for c in name if not unicodedata.combining(c))

    # remove punctuation
    name = re.sub(r"[^a-z\s]", "", name)

    # remove suffixes
    name = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", name)

    # collapse multiple spaces
    name = re.sub(r"\s+", " ", name)

    # split into words and sort alphabetically
    words = name.split()
    words.sort()

    return " ".join(words)

def name_key(name):
    name = normalize_name(name)
    parts = name.split()

    if len(parts) == 1:
        return parts[0]

    first = parts[0]
    last = parts[1]

    return f"{first[0]}_{last}"

def last_name(name):
    parts = name.split()
    last = parts[-1]

    return last

# A flexible function that accepts the row object AND the names of the columns to sort
def sort_specific_teams(row, col1_name, col2_name):
    team_a = str(row[col1_name] if pd.notna(row[col1_name]) else "")
    team_b = str(row[col2_name] if pd.notna(row[col2_name]) else "")
    # Place both team names in a list and sort them
    sorted_teams_list = sorted([team_a, team_b])
    # Join the sorted names with a separator
    return f"{sorted_teams_list[0]}_{sorted_teams_list[1]}"

def compute_late_game_bonus(game_per, per_diff, tiebreak_bonus):
    """
    Late game excitement bonus = how late the game is X how close it is, plus any tiebreak bonuses.
    "How late" is tiered (OT / extra periods = 20, final regulation period = 15, ~last two thirds = 8, else 0)
    "How close" is essentially just a blowout exclusion: full bonus unless the outcomes is essentially decided
        (>90% win prob), decaying to zero only by true near-certainty (97% win prob)
    """
    period_conditions = [game_per > 1, game_per >= 1, game_per >= 0.75]
    period_choices = [20, 15, 8]
    base_bonus = np.select(period_conditions, period_choices, default=0)

    per_diff_filled = per_diff.fillna(1.0) # unknown closeness --> treat as not close, no bonus
    closeness_mult = np.clip(1 - np.clip(per_diff_filled - 0.80, 0, None) / 0.14, 0, 1)

    return base_bonus * closeness_mult + tiebreak_bonus.fillna(0)

def compute_decisiveness_multiplier(per_diff_live, floor=0.2):
    """
    Discount for Quality_Score and Preference_Bonus once the live outcome is largely decided. These
    two components represent "how good/appealing is this matchup on paper" - currently disconnected
    from how the game is actually going, so a maxed-out quality+preference combo can keep a blowout
    sitting near the top of the board regardless of score. Full weight through ~90% win prob, decaying
    linearly to `floor` (not all the way to zero - a personal favorite or a great matchup arguably
    deserves some residual credit even in a blowout) by ~99%.
    """
    per_diff_filled = per_diff_live.fillna(0)
    return np.clip(1 - np.clip(per_diff_filled - 0.80, 0, None) / 0.18, floor, 1)

def normalize_rank_for_contrib(raw_rank, league, rank_map):
    try:
        rank = float(raw_rank)
        if pd.isna(rank): return 30
    except:
        return 30 # default to anchor floor if missing

    # Dynamically determine the max rank for specific leagues
    max_rank = 30
    if league in rank_map and not rank_map[league].empty:
        df_league = rank_map[league]
        if league == 'mens-college-basketball' and 'mbb_rank' in df_league.columns:
            max_rank = df_league['mbb_rank'].max()
        elif league == 'womens-college-basketball' and 'wbb_rank' in df_league.columns:
            max_rank = df_league['wbb_rank'].max()
        elif 'Rank' in df_league.columns:
            max_rank = df_league['Rank'].max()

    # Cap mak rank for tennis to avoid over-compression
    if league in ['atp', 'wta']:
        max_rank = min(max_rank, 150)
    if league in ['womens-college-volleyball']:
        max_rank = min(max_rank, 100)

    if pd.isna(max_rank) or max_rank <= 1:
        max_rank = 30 # Safe fallback

    # Cap player's actual rank so ranks > max_rank don't break the math
    rank = min(rank, max_rank)

    closed_leagues = ['wnba', 'nfl', 'nba', 'mlb', 'nhl']

    if league in closed_leagues:
        scaled_rank = 1 + (rank - 1) * (29) / (max_rank - 1)
        return round(min(30, max(1, scaled_rank)))
    else:
        scaled_rank = 1 + (np.sqrt(rank) - 1) * 29 / (np.sqrt(max_rank) - 1)
        return round(max(1, min(30, scaled_rank)))

@st.cache_data(ttl=LIVE_CACHE_TTL_SECONDS)
def fetch_active_tennis_keys(tour: str):
    """tour = 'atp' or 'wta'. Returns odds-api sport_keys for currently active tournaments on that tour."""
    if not API_KEY:
        return []
    try:
        r = requests.get('https://api.the-odds-api.com/v4/sports/', params={'apiKey': API_KEY}, timeout=15)
        r.raise_for_status()
        sports = r.json()
        prefix = f'tennis_{tour}_'
        return [s['key'] for s in sports if s.get('key', '').startswith(prefix) and s.get('active')]
    except Exception as e:
        print(f"[fetch_active_tennis_keys] {tour} failed: {type(e).__name__}: {e}")
        return []

@st.cache_data(ttl=LIVE_CACHE_TTL_SECONDS)
def fetch_odds_api_quota():
    """Free quota check - hits /v4/sports just to read rate-limit headers, no cost."""
    if not API_KEY:
        return np.nan, np.nan
    try:
        r = requests.get('https://api.the-odds-api.com/v4/sports/', params={'apiKey': API_KEY}, timeout=10)
        r.raise_for_status()
        return float(r.headers.get('x-requests-remaining', np.nan)), float(r.headers.get('x-requests-used', np.nan))
    except Exception as e:
        print(f"[fetch_odds_api_quota] failed: {type(e).__name__}: {e}")
        return np.nan, np.nan

@st.cache_data
def fetch_odds_api(sport: str, league: str) -> DataFrame | tuple[DataFrame, str, str]:
    if not API_KEY:
        st.warning('Odds API key not found in .streamlit/secrets.toml')
        return pd.DataFrame(), np.nan, np.nan

    if 'Football' in sport: sport_key = 'americanfootball'
    elif 'Hockey' in sport: sport_key = 'icehockey'
    elif 'Tennis' in sport: sport_key = 'tennis'
    else: sport_key = sport[2:].lower()

    if league == 'college-football': league_key = 'ncaaf'
    elif league == 'mens-college-basketball': league_key = 'ncaab'
    elif league == 'womens-college-basketball': league_key = 'wncaab'
    elif league == 'fifa.world': league_key = 'fifa_world_cup'
    else: league_key = league

    if 'Tennis' in sport:
        keys = fetch_active_tennis_keys(league)  # league is 'atp' or 'wta' here
        if not keys:
            return pd.DataFrame(), np.nan, np.nan
    else:
        keys = [sport_key + '_' + league_key]

    def flatten_odds(api_data: list):
        rows = []

        for game in api_data:
            base = {
                'id': game['id'],
                'sport_key': game['sport_key'],
                'sport_title': game['sport_title'],
                'commence_time': game['commence_time'],
                'home_team': game['home_team'],
                'away_team': game['away_team']
            }

            home_team = game['home_team']
            away_team = game['away_team']

            # Add bookmaker odds
            for bookmaker in game.get('bookmakers', []):
                book_key = bookmaker['key']

                for market in bookmaker.get('markets', []):
                    if market['key'] != 'h2h': continue  # only care about head-to-head odds

                    for outcome in market.get('outcomes', []):
                        team_name = outcome['name']
                        price = outcome['price']

                        if team_name == home_team:
                            col_name = f'{book_key}_home_price'
                        elif team_name == away_team:
                            col_name = f'{book_key}_away_price'
                        else:
                            # fallback in case of mismatch
                            col_name = f'{book_key}_{team_name}_price'

                        base[col_name] = price

            rows.append(base)

        return pd.DataFrame(rows)

    try:
        all_rows = []
        r_remain, r_used = np.nan, np.nan

        for key in keys:
            url = f'https://api.the-odds-api.com/v4/sports/{key}/odds'
            params = {
                'api_key': API_KEY,
                'regions': REGIONS,
                'markets': MARKETS,
                'oddsFormat': ODDS_FORMAT,
                'dateFormat': DATE_FORMAT,
            }
            with ODDS_API_SEMAPHORE:
                r = requests.get(url, params=params, timeout=15)
                r.raise_for_status()
                odds_json = r.json()

            all_rows.extend(odds_json)

            this_remain = float(r.headers['x-requests-remaining'])
            this_used = float(r.headers['x-requests-used'])
            r_remain = this_remain if pd.isna(r_remain) else min(r_remain, this_remain)
            r_used = this_used if pd.isna(r_used) else max(r_used, this_used)

        df = flatten_odds(all_rows)
        if df.empty:
            return df, r_remain, r_used

        away_prices = [col for col in df.columns if col[-10:] == 'away_price']
        if away_prices:
            for col in away_prices:
                df.loc[df[col] > 0, col + '_per'] = 100 / (df[col] + 100)
                df.loc[df[col] <= 0, col + '_per'] = (-df[col] / (-df[col] + 100))

            away_prices_per = [col + '_per' for col in away_prices]
            df['h2h_away_avg'] = df[away_prices_per].mean(axis=1)

        home_prices = [col for col in df.columns if col[-10:] == 'home_price']
        if home_prices:
            for col in home_prices:
                df.loc[df[col] > 0, col + '_per'] = 100 / (df[col] + 100)
                df.loc[df[col] <= 0, col + '_per'] = (-df[col] / (-df[col] + 100))

            home_prices_per = [col + '_per' for col in home_prices]
            df['h2h_home_avg'] = df[home_prices_per].mean(axis=1)

        draw_prices = [col for col in df.columns if col[-10:] == 'Draw_price']
        if draw_prices:
            for col in draw_prices:
                df.loc[df[col] > 0, col + '_per'] = 100 / (df[col] + 100)
                df.loc[df[col] <= 0, col + '_per'] = (-df[col] / (-df[col] + 100))

            draw_prices_per = [col + '_per' for col in draw_prices]
            df['h2h_draw_avg'] = df[draw_prices_per].mean(axis=1)

        # Normalize player / team names
        df['away_team'] = df['away_team'].apply(lambda x: remove_diacritics(x))
        df['home_team'] = df['home_team'].apply(lambda x: remove_diacritics(x))

        # Format start times and create indices for mapping
        df['commence_time_UTC'] = pd.to_datetime(df['commence_time'], errors='coerce', utc=True)
        df['commence_time_ET'] = df['commence_time_UTC'].dt.tz_convert('US/Eastern')
        df['commence_merge_date'] = (df['commence_time_ET'] - timedelta(hours=1)).dt.date

        if league == 'womens-college-basketball':
            df['away_team'] = df['away_team'].replace(WBB_TEAM_MAP)
            df['home_team'] = df['home_team'].replace(WBB_TEAM_MAP)

        if 'basketball' in league:
            df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                     'away_team',
                                                                     'home_team'), axis=1) +
                            df['commence_merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        elif 'Tennis' in sport:
            df['away_team'] = df['away_team'].apply(normalize_name)
            df['home_team'] = df['home_team'].apply(normalize_name)
            df['away_team'] = df['away_team'].replace(TENNIS_PLAYER_MAP)
            df['home_team'] = df['home_team'].replace(TENNIS_PLAYER_MAP)
            df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                     'away_team',
                                                                     'home_team'), axis=1) +
                            df['commence_merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        else:
            df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                     'away_team',
                                                                     'home_team'), axis=1) +
                            df['commence_merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        # df.to_csv('odds_api_output_' + key + '.csv')

        return df, r_remain, r_used

    except Exception as e:
        print(f"[fetch_odds_api] {sport}/{league} failed: {type(e).__name__}: {e}")
        return pd.DataFrame(), np.nan, np.nan

@st.cache_data(ttl=LIVE_CACHE_TTL_SECONDS)
def fetch_espn_events(sport, league, mode):
    print(f"Fetching ESPN data for {sport} ({league}) — mode: {mode}")
    # Dates to gather data from
    today = datetime.now(ZoneInfo('US/Mountain'))
    if mode == 'Pre-Event':
        seven_days = today + timedelta(days=1)
        dates = pd.date_range(today, seven_days, freq='d').strftime('%Y%m%d')
    elif mode == 'Look-Back':
        yesterday = today - timedelta(days=1)
        dates = [yesterday.strftime('%Y%m%d')]
    else:
        tomorrow = today + timedelta(days=1)
        dates = [today.strftime('%Y%m%d'), tomorrow.strftime('%Y%m%d')]

    sport_parse = sport[2:].lower()
    all_df = pd.DataFrame()

    for date in dates:
        if league == 'mens-college-basketball':
            url = f'https://site.api.espn.com/apis/site/v2/sports/{sport_parse}/{league}/scoreboard?dates={date}&groups=50'
        else:
            url = f'https://site.api.espn.com/apis/site/v2/sports/{sport_parse}/{league}/scoreboard?dates={date}'

        try:
            r = requests.get(url, impersonate="chrome110", timeout=10)
            r.raise_for_status()
            events_json = r.json()
            # Grab league name
            league1 = events_json.get('leagues')[0].get('abbreviation')

            rows = []
            for event in events_json.get('events', []):
                # Handle tennis groupings vs standard sports
                groupings = event.get('groupings', [])
                competitions = []

                if groupings: # Tennis: extract matches from inside the groupings
                    for g in groupings:
                        group_name = g.get('grouping', {}).get('displayName', '')
                        for c in g.get('competitions', []):
                            c['_group_name'] = group_name # Stash stage name
                            c['_tournament_name'] = event.get('name', '') # Stash tournament name
                            competitions.append(c)
                else: # Standard sports: Just grab the first competition
                    comps = event.get('competitions', [None])
                    if comps and comps[0]:
                        competitions.append(comps[0])

                for comp in competitions: # Process every competition
                    if not comp: continue

                    # Use the competition ID to prevent tournament matches from overwriting each other
                    match_id = comp.get('id')

                    # Format a nice stage name for tennis (e.g., Roland Garros (Women's Singles))
                    tourney = comp.get('_tournament_name', '')
                    group = comp.get('_group_name', '')
                    stage_val = f"{tourney} ({group})" if tourney and group else comp.get('type', {}).get('abbreviation')

                    # Extract headline, regardless of whether it uses 'headline' (other sports) or 'text' (tennis)
                    notes = comp.get('notes', [])
                    raw_headline = notes[0].get('headline') or notes[0].get('text') if notes else None
                    clean_headline = raw_headline.rsplit('- ', 1)[-1] if raw_headline else None

                    # Broadcast extractor (to handle different formats for different sports)
                    espn_broadcast = comp.get('broadcast')
                    if not espn_broadcast: # If standard string missing or empty
                        espn_broadcast = None
                        b_names = []
                        for b_obj in comp.get('broadcasts', []):
                            b_names.extend(b_obj.get('names', [])) # Grab the list of names from each object
                        if b_names:
                            espn_broadcast = "/".join(b_names) # Join them into a clean string
                        else:
                            espn_broadcast = None

                    # Extract live win probabilities (if available)
                    sit = comp.get('situation', {})
                    prob = sit.get('lastPlay', {}).get('probability', {})
                    espn_home_prob = prob.get('homeWinPercentage')
                    espn_away_prob = prob.get('awayWinPercentage')

                    # Check Core API if game is Live and extraction above fails
                    game_state = comp.get('status', {}).get('type', {}).get('state', '')
                    if espn_home_prob is None and game_state == 'in':
                        core_url = (f"https://sports.core.api.espn.com/v2/sports/{sport_parse}/leagues/{league}/"
                                    f"events/{match_id}/competitions/{match_id}/probabilities")
                        try:
                            prob_req = requests.get(core_url, timeout=2) # keep timeout very short
                            if prob_req.status_code == 200:
                                prob_data = prob_req.json()
                                page_count = prob_data.get('pageCount', 1)

                                # If there are multiple pages, fetch the last page
                                if page_count > 1:
                                    last_page_url = f"{core_url}?page={page_count}"
                                    last_page_req = requests.get(last_page_url, timeout=2)
                                    if last_page_req.status_code == 200:
                                        prob_data = last_page_req.json()

                                if prob_data.get('items'):
                                    last_prob = prob_data['items'][-1]
                                    espn_home_prob = last_prob.get('homeWinPercentage')
                                    espn_away_prob = last_prob.get('awayWinPercentage')
                        except Exception:
                            pass # Fails gracefully if sport doesn't support

                    # Normalize ESPN formats in case of mismatches (e.g., 55.5 instead of 0.555)
                    if espn_home_prob is not None:
                        espn_home_prob = float(espn_home_prob)
                        if espn_home_prob > 1.0: espn_home_prob /= 100.0
                    if espn_away_prob is not None:
                        espn_away_prob = float(espn_away_prob)
                        if espn_away_prob > 1.0: espn_away_prob /= 100.0

                    row = {
                        'id': match_id,
                        'major': event.get('major', {}),
                        'season_slug': event.get('season', {}).get('slug', None),
                        'startDate': comp.get('startDate'),
                        'espn_broadcast': espn_broadcast,
                        'Sport': sport,
                        'league': league1,
                        'tourney': tourney,
                        'stage': stage_val,
                        'round': comp.get('round', {}).get('displayName', {}),
                        'status_description': comp.get('status', {}).get('type', {}).get('description'),
                        'status_shortDetail': comp.get('status', {}).get('type', {}).get('shortDetail', ""),
                        'period': comp.get('status', {}).get('period'),
                        'max_periods': comp.get('format', {}).get('regulation', {}).get('periods', {}),
                        'displayClock': comp.get('status', {}).get('displayClock'),
                        'headline': clean_headline,
                        'headline_full': raw_headline,
                        'series_summary': comp.get('series', {}).get('summary') or event.get('series', {}).get('summary'),
                        'Home_Win_Prob': float(espn_home_prob) if espn_home_prob is not None else np.nan,
                        'Away_Win_Prob': float(espn_away_prob) if espn_away_prob is not None else np.nan
                        }

                    away_ls = []
                    home_ls = []
                    for competitor in comp.get('competitors', []):
                        home_away = competitor.get('homeAway')

                        if 'athlete' in competitor: # For tennis matches
                            team_name = competitor.get('athlete', {}).get('displayName')
                            team_abbrev = competitor.get('athlete', {}).get('shortName')
                        else:
                            team_name = competitor.get('team', {}).get('displayName')
                            team_abbrev = competitor.get('team', {}).get('abbreviation')

                        team_rank = competitor.get('curatedRank', {}).get('current')
                        score = competitor.get('score')

                        row[f'{home_away}_team_displayName'] = team_name
                        row[f'{home_away}_team_abbrev'] = team_abbrev
                        row[f'{home_away}_team_rank'] = team_rank
                        row[f'{home_away}_team_score'] = score
                        row[f'{home_away}_serving'] = competitor.get('possession', False)
                        row[f'{home_away}_winner'] = competitor.get('winner')

                        # Grab the linescore array to process below (for tennis primarily)
                        if home_away == 'away':
                            away_ls = competitor.get('linescores', [])
                        else:
                            home_ls = competitor.get('linescores', [])

                        for ls in competitor.get('linescores', []): # Standard per-period scoring
                            if ls.get('period'):
                                row[f'period{ls.get('period')}_{home_away}_score'] = ls.get('value')

                        if 'tennis' in sport.lower() and (away_ls or home_ls): # Tennis scoring builder
                            sets = []

                            # Counts how many sets have a 'winner' key set to True
                            away_sets_won = sum(1 for ls in away_ls if ls.get('winner') is True)
                            home_sets_won = sum(1 for ls in home_ls if ls.get('winner') is True)

                            # Overwrite the top-level scores with our calculated totals
                            row['away_team_score'] = away_sets_won
                            row['home_team_score'] = home_sets_won

                            total_games = 0
                            for idx in range(max(len(away_ls), len(home_ls))):
                                a_set = away_ls[idx] if idx < len(away_ls) else {}
                                h_set = home_ls[idx] if idx < len(home_ls) else {}

                                a_val = int(a_set.get('value', 0))
                                h_val = int(h_set.get('value', 0))
                                total_games += a_val + h_val

                                a_tb = a_set.get('tiebreak')
                                h_tb = h_set.get('tiebreak')

                                set_score = f'{a_val}-{h_val}'

                                a_tb_val, h_tb_val = [None, None]
                                if a_tb is not None and h_tb is not None:
                                    a_tb_val = int(a_tb) if a_tb is not None else 0
                                    h_tb_val = int(h_tb) if h_tb is not None else 0
                                    set_score += f' [{a_tb_val}-{h_tb_val}]'

                                sets.append(set_score)

                                row['current_set_games_away'] = a_val
                                row['current_set_games_home'] = h_val
                                row['current_tb_away'] = a_tb_val
                                row['current_tb_home'] = h_tb_val
                            row['tennis_score_string'] = " ".join(sets)
                            row['total_games'] = total_games

                        rows.append(row)

            df = pd.DataFrame(rows)

            # Remove preseason / exhibition games
            if ((league == 'wnba') | (league == 'nhl') | (league == 'nba')) and 'season_slug' in df.columns:
                df = df[df['season_slug'] != 'preseason']
            if league == 'mlb': df = df[df['stage'] != 'EXH']

        except Exception as e:
            st.write(f'Failed to fetch ESPN events: {e}')
            df = pd.DataFrame()

        all_df = pd.concat([all_df, df])

        # Filter out matches / games that don't match given dates (e.g., given tennis tournament bloat)
        if not all_df.empty:
            mountain = pytz.timezone('US/Mountain')

            # Convert the raw startDate into a Mountain Time YYYYMMDD string
            all_df['match_date_str'] = pd.to_datetime(all_df['startDate'], utc=True).dt.tz_convert(
                mountain).dt.strftime('%Y%m%d')

            # Only keep matches that explicitly match the dates we asked for
            all_df = all_df[all_df['match_date_str'].isin(dates)].copy()

            # Clean up the temporary column
            all_df = all_df.drop(columns=['match_date_str'])

    return all_df

def process_espn_events(df, sport, league, run, run_odds=True):
    # Remove duplicates
    df = df.drop_duplicates(subset=['id']).copy()
    if len(df) == 0:
        return pd.DataFrame(), np.nan, np.nan

    # Additional filtering for tennis matches
    if 'tennis' in sport.lower():
        df = df[~df['round'].astype(str).str.contains('Qualifying')]
        df['tourney_key'] = df['tourney'].apply(normalize_name)
        if 'atp' in league:
            df = df[df['stage'].str.contains("Men's Singles")]

            # Merge with tourney-specific data
            atp_tourneys = pd.read_csv('atp_tourneys.csv')
            atp_tourneys['tourney_key'] = atp_tourneys['Tourney Name'].apply(normalize_name)
            df = df.merge(atp_tourneys[['tourney_key', 'Point Level']], how='left', on='tourney_key')

        elif 'wta' in league:
            df = df[df['stage'].str.contains("Women's Singles")]

            # Merge with tourney-specific data and filter out WTA 125 matches
            wta_tourneys = pd.read_csv('wta_tourneys.csv')
            wta_tourneys['tourney_key'] = wta_tourneys['Tourney Name'].apply(normalize_name)
            df = df.merge(wta_tourneys[['tourney_key', 'Point Level']], how='left', on='tourney_key')
            df = df[df['Point Level'] != 'WTA 125']

    if len(df) == 0:
        return pd.DataFrame(), np.nan, np.nan

    # Clean top-25 ranking data
    df['home_team_rank'] = df['home_team_rank'].replace(99, np.nan).astype(float)
    df['away_team_rank'] = df['away_team_rank'].replace(99, np.nan).astype(float)

    # Merge with respective mappings to get ranks
    rank_map = {
        'college-football': ncaa,
        'mens-college-basketball': ncaa,
        'womens-college-basketball': ncaa,
        'womens-college-volleyball': vb_ranks,
        'mlb': mlb_rank,
        'wnba': wnba_rank,
        'nfl': nfl_rank,
        'nhl': nhl_rank,
        'nba': nba_rank,
        'atp': atp_rank,
        'wta': wta_rank,
        'fifa.world': fifa_rank
    }

    if league in rank_map:
        rank_df = rank_map[league]
        left_merge_stem = 'displayName' if 'Tennis' in sport else 'abbrev'
        right_merge_col = 'Team' if 'college' in league else 'Player' if 'Tennis' in sport else 'Abbrev'
        df = pd.merge(df, rank_df, how='left', left_on=f'away_team_{left_merge_stem}', right_on=right_merge_col)
        df = pd.merge(df, rank_df, how='left', left_on=f'home_team_{left_merge_stem}', right_on=right_merge_col,
                      suffixes=('_away', '_home'))

    if 'volleyball' in sport.lower():
        # Merge with NCAA data
        df = pd.merge(df, ncaa, how='left', left_on=f'away_team_abbrev', right_on='Team')
        df = pd.merge(df, ncaa, how='left', left_on=f'home_team_abbrev', right_on='Team',
                      suffixes=('_away2', '_home2'))

    # Clean up team and game names - add rankings in brackets
    if 'college' in league:
        df['Away'] = df.get('Team (Full)_away', pd.Series(index=df.index, dtype=object)).fillna(df['away_team_displayName'])
        df['Home'] = df.get('Team (Full)_home', pd.Series(index=df.index, dtype=object)).fillna(df['home_team_displayName'])
    elif league == 'mlb':
        df['Away'] = df.get('Team2_away', pd.Series(index=df.index, dtype=object)).fillna(df['away_team_displayName'])
        df['Home'] = df.get('Team2_home', pd.Series(index=df.index, dtype=object)).fillna(df['home_team_displayName'])
    else:
        df['Away'] = df.get('Team_away', pd.Series(index=df.index, dtype=object)).fillna(df['away_team_displayName'])
        df['Home'] = df.get('Team_home', pd.Series(index=df.index, dtype=object)).fillna(df['home_team_displayName'])

    df.loc[df['away_team_rank'].notnull(), 'Away'] = \
        (df['Away'].astype(str) + ' [' + df['away_team_rank'].astype('Int64').astype(str) + ']')
    df.loc[df['home_team_rank'].notnull(), 'Home'] = \
        (df['Home'].astype(str) + ' [' + df['home_team_rank'].astype('Int64').astype(str) + ']')
    df['Game'] = df['Away'] + ' @ ' + df['Home']

    # Format start times
    df['startDate_UTC'] = pd.to_datetime(df['startDate'], errors='coerce', utc=True)
    df['startDate_ET'] = df['startDate_UTC'].dt.tz_convert('US/Eastern')
    df['Start Time (MT)'] = df['startDate_UTC'].dt.tz_convert('US/Mountain')
    df['Date'] = df['startDate_ET'].dt.date
    df['merge_date'] = (df['startDate_ET'] - timedelta(hours=1)).dt.date # shifted cutoff

    # Format score and game clock
    df['Away Score'] = df['away_team_score'].replace({'': np.nan})
    df['Home Score'] = df['home_team_score'].replace({'': np.nan})
    df['Total Score'] = df['Away Score'].astype('Int64') + df['Home Score'].astype('Int64')

    df['away_abbrev'] = df['away_team_abbrev']
    df.loc[df['away_team_rank'].notnull(), 'away_abbrev'] = df['away_team_abbrev'].astype(str) + ' [' + df[
        'away_team_rank'].astype('Int64').astype(str) + ']'
    df['home_abbrev'] = df['home_team_abbrev']
    df.loc[df['home_team_rank'].notnull(), 'home_abbrev'] = df['home_team_abbrev'].astype(str) + ' [' + df[
        'home_team_rank'].astype('Int64').astype(str) + ']'

    df['Score'] = (df['away_abbrev'] + ' ' + df['Away Score'].astype('Int64').astype(str) + '-' +
                   df['Home Score'].astype('Int64').astype(str) + ' ' + df['home_abbrev'])
    df['Score_Compact'] = (df['Away Score'].astype('Int64').astype(str) + '-' +
                           df['Home Score'].astype('Int64').astype(str))
    is_abnormal = df['status_description'].str.contains('Postponed|Canceled|Delayed|Walkover', case=False, na=False)
    df.loc[is_abnormal, 'Score'] = df['away_abbrev'] + ' vs ' + df['home_abbrev'] + ' (' + df[
        'status_description'] + ')'
    df.loc[is_abnormal, 'Score_Compact'] = df['status_description']

    # Merge with multipliers data
    if 'tennis' in sport.lower():
        tennis_points = {
            'GRAND SLAM': 2000,
            'Grand Slam': 2000,
            'ATP FINALS': 1500,
            'WTA Finals': 1500,
            'ATP MASTERS 1000': 1000,
            'WTA 1000': 1000,
            'ATP 500': 500,
            'WTA 500': 500,
            'ATP 250': 250,
            'WTA 250': 250,
        }
        df['points'] = df['Point Level'].map(tennis_points)
        df.loc[df['Point Level'] != 'GRAND SLAM', 'best_of'] = 3
        df.loc[(df['Point Level'] == 'GRAND SLAM') & ('atp' in league), 'best_of'] = 5
        df.loc[~((df['Point Level'] == 'GRAND SLAM') & ('atp' in league)), 'best_of'] = 3
        df['league_stage'] = df['league'] + df['points'].astype('Int64').astype(str) + '_' + df['round']
        df['tourney'] = df['tourney'].replace(TOURNEY_MAP)
        df['Stage'] = df['tourney'] + ' (' + df['round'] + ')'
    elif 'soccer' in sport.lower():
        df['league_stage'] = df['league'] + '_' + df['season_slug']
        df['Stage'] = df['season_slug'].str.replace('-', ' ').str.title()
    else:
        full_key = df['league'].astype(str) + '_' + df['headline_full'].astype(str)
        short_key = df['league'].astype(str) + '_' + df['headline'].astype(str)
        stage_key = df['league'].astype(str) + '_' + df['stage'].astype(str)
        known_keys = set(mults['league_stage'])

        df['league_stage'] = np.select(
            [df['headline_full'].notna() & full_key.isin(known_keys),
             df['headline'].notna() & short_key.isin(known_keys)],
            [full_key, short_key],
            default=stage_key)

        hit = df['league_stage'] != stage_key  # matched an exact headline key
        for _, p in mults.dropna(subset=['pattern']).iterrows():
            m = (~hit & (df['league'] == p['league']) &
                 df['headline_full'].str.contains(p['pattern'], case=False, regex=True, na=False))
            df.loc[m, 'league_stage'] = p['league_stage']
            hit |= m

        label_map = mults.set_index('league_stage')['stage_label'].dropna()
        df['Stage'] = df['league_stage'].map(label_map).fillna(df['headline']).fillna(df['stage'])

    # Safely merge the series summary without duplicating text
    def format_stage(row):
        stage = str(row['Stage']) if pd.notna(row['Stage']) else ''
        summary = str(row['series_summary']) if pd.notna(row['series_summary']) else ''

        # If there's a summary and it isn't already part of the headline
        if summary and summary not in stage:
            return f'{stage} ({summary})' if stage else summary
        return stage

    df['Stage'] = df.apply(format_stage, axis=1)
    if league == 'nfl' and 'season_slug' in df.columns:
        df.loc[(df['league_stage'] == 'NFL_STD') & (df['season_slug'] == 'preseason'), 'Stage'] = 'Preseason'
        df.loc[(df['league_stage'] == 'NFL_STD') & (df['season_slug'] == 'preseason'), 'league_stage'] = 'NFL_PRE'
        df.loc[(df['league_stage'] == 'NFL_STD') & (df['season_slug'] != 'preseason'), 'Stage'] = 'Regular Season'
    else:
        df.loc[df['Stage'] == 'STD', 'Stage'] = 'Regular Season'
    df = pd.merge(df, mults[['league_stage', 'mult_new']], how='left', on='league_stage')
    df['Base_Stakes'] = df['mult_new']

    df['Tiebreak_Bonus'] = 0
    if 'tennis_score_string' in df.columns: # Overwrite for tennis scores (pre-calculated when fetched)
        is_tennis = df['tennis_score_string'].notna() & (df['tennis_score_string'] != '')
        is_live = ~df['status_shortDetail'].str.contains(r'\b(?:final|finished|postponed|walkover|FT)\b', case=False, na=False)

        # Determine server from live flags -- exactly one flag True, else ambiguous
        home_flag = df.get('home_serving', False)
        away_flag = df.get('away_serving', False)

        server_conditions = [
            is_tennis & (home_flag == True) & (away_flag != True),
            is_tennis & (away_flag == True) & (home_flag != True),
        ]
        server_choices = ['home', 'away']
        df['server'] = np.select(server_conditions, server_choices, default=None)
        df['home_is_serving'] = df['server'].map({'home': True, 'away': False}) # for lookup

        away_serve = pd.Series(np.where((df.get('away_serving', False) == True) & is_live, ' 🔴', ''), index=df.index,
                               dtype=object)
        home_serve = pd.Series(np.where((df.get('home_serving', False) == True) & is_live, ' 🔴', ''), index=df.index,
                               dtype=object)
        df.loc[is_tennis, 'Score'] = (
                df['away_abbrev'] + away_serve + ' ' +
                df['Away Score'].astype('Int64').astype(str) + '-' +
                df['Home Score'].astype('Int64').astype(str) + ' ' +
                home_serve + df['home_abbrev'] + ' (' +
                df['tennis_score_string'] + ')')
        df.loc[is_tennis, 'Score_Compact'] = (
                away_serve + ' ' +
                df['Away Score'].astype('Int64').astype(str) + '-' +
                df['Home Score'].astype('Int64').astype(str) +
                home_serve +  ' (' +
                df['tennis_score_string'] + ')')

        # Handle tennis retirements
        is_retired = (df['status_description'].str.contains('Retired|Walkover', case=False, na=False) &
                      df['Sport'].str.contains('Tennis', case=False, na=False))
        if is_retired.any():
            df.loc[is_retired & (df['away_winner'] == True), 'retire_tag'] = '(' + df['home_team_abbrev'].astype(
                str) + ' Ret.)'
            df.loc[is_retired & (df['home_winner'] == True), 'retire_tag'] = '(' + df['away_team_abbrev'].astype(
                str) + ' Ret.)'
            df.loc[is_retired, 'Score'] = (
                    df['away_abbrev'] + ' ' +
                    df['Away Score'].astype('Int64').astype(str) + '-' +
                    df['Home Score'].astype('Int64').astype(str) + ' ' +
                    df['home_abbrev'] + ' ' +
                    df['retire_tag']
            )
            df.loc[is_retired, 'Score_Compact'] = (
                    df['Away Score'].astype('Int64').astype(str) + '-' +
                    df['Home Score'].astype('Int64').astype(str) + ' ' + df['retire_tag'])

        # Create tiebreak excitement bonus for tennis matches
        active_tiebreak = (
                df['tennis_score_string'].str.contains(r'6-6 \[\d+-\d+\]$', na=False) &
                (df['Sport'].str.contains('Tennis', case=False, na=False)) &
                is_live
        )
        df.loc[active_tiebreak, 'Tiebreak_Bonus'] = 10

    df['Clock'] = '' if league in ['womens-college-volleyball', 'mlb'] else df['displayClock']
    df['Progress'] = df['status_shortDetail']

    # Map game progress to game completion statuses
    sport_type = sport[2:]
    # period_mults = {1: 0.11, 2: 0.22, 3: 0.33, 4: 0.44, 5: 0.55, 6: 0.66, 7: 1.75, 8: 2, 9: 2, 10: 2, 11: 2.25, 12: 2.25,
    #                 13: 2.5, 14: 2.5}
    if sport_type == 'Baseball':
        # period_mults = {1: 0.33, 2: 0.33, 3: 0.33, 4: 0.67, 5: 0.67, 6: 0.67, 7: 1, 8: 1, 9: 1, 10: 1.33, 11: 1.33,
        #                 12: 1.33, 13: 1.5, 14: 1.5, 15: 1.5, 16: 1.67, 17: 1.67, 18: 1.67, 19: 1.8, 20: 1.8}
        df['game_per'] = df['period'] / 9
    elif sport_type == 'Volleyball':
        # period_mults = {1: 0.33, 2: 0.5, 3: 0.75, 4: 1, 5: 1.25}
        df['game_per'] = df['period'] / 4 # view 5th period as an OT period
    elif sport_type == 'Hockey':
        # period_mults = {1: 0.33, 2: 0.67, 3: 1, 4: 1.33, 5: 1.5, 6: 1.75, 7: 1.88, 8: 2}
        df['game_per'] = df['period'] / 3
    elif league == 'mens-college-basketball':
        # period_mults = {1: 0.5, 2: 1, 3: 1.25, 4: 1.5, 5: 1.75, 6: 2, 7: 2, 8: 2}
        df['game_per'] = df['period'] / 2
    elif sport_type == 'Tennis': # NEED TO ADJUST POST-MAJORS?
        df['game_per'] = df['period'] / (df['best_of'] - 1) # view 3rd (WTA / ATP) / 5th (APT Majors) as an OT period
    elif sport_type == 'Soccer':
        df['game_per'] = df['period'] / df['max_periods']
    else:
        df['game_per'] = df['period'] / 4

    # df['game_per'] = df['period'].map(period_mults).fillna(1)

    # Create indices to merge broadcast and odds data
    if league == 'mlb':
        df['index'] = (df['Team2_away'] + df['Team2_home'] +
                       df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        df['index2'] = (df.apply(lambda row: sort_specific_teams(row, 'Team_away', 'Team_home'), axis=1) +
                        df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
    elif 'college' in league:
        if 'volleyball' in sport.lower():
            df['index'] = (df['Team (Full)_away2'] + df['Team (Full)_home2'] +
                           df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            df['index2'] = np.nan
        else:
            df['index'] = (df['Team (Full)_away'] + df['Team (Full)_home'] +
                           df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            if 'basketball' in league:
                df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                        'Team (Odds API BB)_away',
                                                                        'Team (Odds API BB)_home'), axis=1) +
                                df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
                    # (df['Team (Odds API BB)_away'] + df['Team (Odds API BB)_home'] +
                    #             df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            else:
                df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                         'Team (Odds API)_away',
                                                                         'Team (Odds API)_home'), axis=1) +
                                df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
    elif league == 'nhl':
        df['index'] = (df['Team_away'] + df['Team_home'] +
                       df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                 'Team (Odds API)_away',
                                                                 'Team (Odds API)_home'), axis=1) +
                        df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
    elif (league == 'nba') | (league == 'fifa.world'):
        df['index'] = (df['Team (Odds API)_away'] + df['Team (Odds API)_home'] +
                       df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                 'Team (Odds API)_away',
                                                                 'Team (Odds API)_home'), axis=1) +
                        df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
    elif 'tennis' in sport.lower():
        df['Player_away_index'] = df['away_team_displayName'].fillna('').apply(normalize_name)
        df['Player_home_index'] = df['home_team_displayName'].fillna('').apply(normalize_name)
        df['index'] = (df['Player_away_index'] + df['Player_home_index'] +
                       df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        df['index2'] = (df.apply(lambda row:
                                 sort_specific_teams(row,'Player_away_index','Player_home_index'), axis=1) +
                        df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
    else:
        df['index'] = (df['Team_away'] + df['Team_home'] +
                       df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        df['index2'] = (df.apply(lambda row: sort_specific_teams(row, 'Team_away', 'Team_home'), axis=1) +
                        df['merge_date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))

    rem, use = np.nan, np.nan

    if league == 'womens-college-volleyball':
        # Merge with Massey VB ranking data
        df = pd.merge(df, vb_ranks, how='left', left_on='Team (Massey VB)_away2', right_on='Team')
        df = pd.merge(df, vb_ranks, how='left', left_on='Team (Massey VB)_home2', right_on='Team',
                      suffixes=('_away3', '_home3'))

        # Compress ranks onto 1-30 scale
        if 'Rank_away3' in df.columns:
            df['Rank_away3'] = df['Rank_away3'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))
        if 'Rank_home3' in df.columns:
            df['Rank_home3'] = df['Rank_home3'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))

        # Merge with rank contribution data
        df = pd.merge(df, contrib, how='left', left_on='Rank_away3', right_on='Rank')
        df = pd.merge(df, contrib, how='left', left_on='Rank_home3', right_on='Rank', suffixes=('_away4', '_home4'))

        # Filter - only include matchups involving at least one Top 25 team or PSU
        df = df.loc[(df['home_team_rank'] <= 25) | (df['away_team_rank'] <= 25) |
                    (df['home_team_abbrev'] == 'PSU') | (df['away_team_abbrev'] == 'PSU')]

        # Merge with historic win percentage data
        ncaavb_winprob['score_index'] = (ncaavb_winprob['home_sets_won'].astype(int).astype(str) + '_' +
                                         ncaavb_winprob['away_sets_won'].astype(int).astype(str) +  '_' +
                                         ncaavb_winprob['home_score'].astype(int).astype(str) + '_' +
                                         ncaavb_winprob['away_score'].astype(int).astype(str))
        df['home_team_points'] = df.apply(lambda r: r.get(f"period{r['period']}_home_score", 0), axis=1)
        df['away_team_points'] = df.apply(lambda r: r.get(f"period{r['period']}_away_score", 0), axis=1)
        df['home_team_score'] = df['home_team_score'].astype(int)
        df['away_team_score'] = df['away_team_score'].astype(int)

        def fix_nan_set_transition(row):
            # CASE: Set beginning incorrectly reported as 0-0 OR NaN-NaN, or period ahead of score
            bad_zero = (row['home_team_points'] == 0 and row['away_team_points'] == 0)
            bad_nan = (pd.isna(row['home_team_points']) and pd.isna(row['away_team_points']))
            bad_period = ('End' in row['Progress'])

            if bad_zero or bad_nan or bad_period:
                prev_set = row['period'] - 1

                if bad_zero or bad_nan:
                    # Pull the previous set’s scores
                    ph = row.get(f"period{prev_set}_home_score", 0)
                    pa = row.get(f"period{prev_set}_away_score", 0)

                    # Replace current period scores with previous set final scores (if applicable)
                    row['home_team_points'] = ph
                    row['away_team_points'] = pa
                else:
                    ph = row['home_team_points']
                    pa = row['away_team_points']

                # Roll back set counts based on winner
                if ph > pa:
                    row['home_team_score'] -= 1
                else:
                    row['away_team_score'] -= 1

            return row

        df = df.apply(fix_nan_set_transition, axis=1)

        df = df.copy()
        df['score_index'] = (df['home_team_score'].astype(int).astype(str) + '_' +
                             df['away_team_score'].astype(int).astype(str) + '_' +
                             df['home_team_points'].astype(int).astype(str) + '_' +
                             df['away_team_points'].astype(int).astype(str))

        df = pd.merge(df, ncaavb_winprob[['score_index', 'home_win_prob']], how='left', on='score_index')

        # Include set scores in score output
        for p in range(1, 6):  # volleyball max sets = 5
            for side in ["home", "away"]:
                col = f"period{p}_{side}_score"
                if col not in df.columns:
                    df[col] = np.nan

        def build_set_summary(row, max_sets=5):
            sets = []
            for p in range(1, max_sets + 1):
                a_col, h_col = f"period{p}_away_score", f"period{p}_home_score"
                if (
                        a_col in row and h_col in row
                        and pd.notna(row[a_col]) and pd.notna(row[h_col])
                ):
                    sets.append(f"{int(row[a_col])}-{int(row[h_col])}")
            return " ".join(sets) if sets else ""

        df['set_summary'] = df.apply(build_set_summary, axis=1)
        df['Score'] = df['Score'] + ' (' + df['set_summary'] + ')'
        df['Score_Compact'] = df['Score_Compact'] + ' (' + df['set_summary'] + ')'

        # Calculate excitement ranking
        df['Contribution_home4'] = df.get('Contribution_home4', 0) / 100.0
        df['Contribution_away4'] = df.get('Contribution_away4', 0) / 100.0
        df['rank_contrib_total'] = df['Contribution_home4'] + df['Contribution_away4']
        # df['rank_contrib_diff'] = 1 - abs(df['Contribution_home3'] - df['Contribution_away3'])

        # Preference bonuses and quality scores
        df['Preference_Bonus'] = (df.get('like_dislike_vb_home2', 0) +
                                  df.get('like_dislike_vb_away2', 0)).clip(upper=15)
        df['Quality_Score'] = (df['rank_contrib_total'] * 15).clip(upper=30)

        if run == 'Pre-Event':
            df['Closeness_Score'] = 15  # assume mid-point since we don't have pre-event odds
            df['Total'] = df['Base_Stakes'] + df['Quality_Score'] + df['Closeness_Score'] + df['Preference_Bonus']
        else: # Live
            # Dynamic contributions to excitement rank - needed for live calculation
            df['away_win_prob'] = 1 - df.get('home_win_prob', 0.5)
            df['per_diff_live'] = abs(df.get('home_win_prob', 0.5) - df['away_win_prob'])

            # Map game completion statuses to late-game excitement bonuses
            df['Late_Game_Bonus'] = compute_late_game_bonus(df['game_per'], df['per_diff_live'], df['Tiebreak_Bonus'])
            df['Live_Closeness'] = 30 * (1 - (df['per_diff_live'] ** 0.5))

            # Handle missing odds / NaN propogation
            if 'Live_Closeness' in df.columns:
                df['Live_Closeness'] = df['Live_Closeness'].fillna(15) # midpoint

            decisiveness_mult = compute_decisiveness_multiplier(df['per_diff_live'])
            df['Quality_Score_Base'] = df['Quality_Score']
            df['Preference_Bonus_Base'] = df['Preference_Bonus']
            df['Quality_Score'] = df['Quality_Score'] * decisiveness_mult
            df['Preference_Bonus'] = df['Preference_Bonus'] * decisiveness_mult
            df['Live'] = (df['Base_Stakes'] + df['Quality_Score'] + df['Live_Closeness'] +
                          df['Late_Game_Bonus'] + df['Preference_Bonus'])
            # df['Live'] = (df['mult'] * (df['rank_contrib_total'] * df['rank_contrib_diff'] + df['game_per'] * (
            #             1 - df['rank_contrib_total'] * df['rank_contrib_diff']) + df['bonus'] + df['score_mult']) * (
            #                           (1 - df['per_diff_live']) * df['game_per']) * (
            #                           (1 + (df['upset'] - 0.5)) * df['game_per']))

    elif 'tennis' in sport.lower():
        # Compress ranks onto 1-30 scale
        if 'Rank_away' in df.columns:
            df['Rank_away'] = df['Rank_away'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))
        if 'Rank_home' in df.columns:
            df['Rank_home'] = df['Rank_home'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))

        # Merge with rank contribution data
        df = pd.merge(df, contrib, how='left', left_on='Rank_away', right_on='Rank')
        df = pd.merge(df, contrib, how='left', left_on='Rank_home', right_on='Rank',
                      suffixes=('_away2', '_home2'))

        # Merge with historic win percentage data, by league
        for col in ('current_tb_away', 'current_tb_home',
                    'current_set_games_away', 'current_set_games_home'):
            if col not in df.columns:
                df[col] = np.nan
        mask = ~df['current_tb_away'].isna()
        df.loc[mask, 'tb_format'] = (
                df.loc[mask, 'current_tb_home'].astype(int).astype(str) + '_' +
                df.loc[mask, 'current_tb_away'].astype(int).astype(str) + '_')
        df.loc[~mask, 'tb_format'] = ''

        is_live = ~df['status_shortDetail'].str.contains(r'\b(?:final|finished|postponed|walkover|FT)\b', case=False,
                                                         na=False)

        # True when ESPN gave us neither flag -- the case we actually want to treat as ambiguous
        is_in_progress = ~df['status_shortDetail'].str.contains(
            r'\b(?:final|finished|postponed|walkover|FT|scheduled|EDT|EST|Not started)\b',
            case=False, na=False)

        serve_known = df.get('home_serving', False).fillna(False) | df.get('away_serving', False).fillna(False)
        df['serve_ambiguous'] = is_in_progress & ~serve_known

        # Fix set score not updating at set conclusion
        def fix_stale_set_score(row):
            games_h, games_a = row.get('current_set_games_home'), row.get('current_set_games_away')
            # Detect a set that's actually over: standard 6+ with 2-game margin, or a completed breaker
            set_over = pd.notna(games_h) and pd.notna(games_a) and (
                    (max(games_h, games_a) >= 6 and abs(games_h - games_a) >= 2) or
                    max(games_h, games_a) == 7
            )
            if set_over:
                if games_h > games_a:
                    row['home_team_score'] += 1
                else:
                    row['away_team_score'] += 1
                row['current_set_games_home'] = 0
                row['current_set_games_away'] = 0
            return row

        df = df.apply(fix_stale_set_score, axis=1)

        # Build score indices for merge with win prob data
        base_index = (
                df['best_of'].astype('Int64').astype(str) + '_' +
                df['home_team_score'].astype('Int64').astype(str) + '_' +
                df['away_team_score'].astype('Int64').astype(str) + '_' +
                df['current_set_games_home'].astype('Int64').astype(str) + '_' +
                df['current_set_games_away'].astype('Int64').astype(str) + '_' +
                df['tb_format']
        )

        df.loc[is_live, 'score_index_home_serve'] = base_index + '1'
        df.loc[is_live, 'score_index_away_serve'] = base_index + '0'
        # keep the "real" index for rows where we actually know who's serving
        serve_digit = df['home_serving'].fillna(False).map({True: '1', False: '0'})
        df.loc[is_live, 'score_index'] = (base_index + serve_digit)[is_live]

        if 'atp' in league.lower():
            atp_winprob['score_index'] = (atp_winprob['Best of'].astype(int).astype(str) + '_' +
                                             atp_winprob['score_key'])
            df = pd.merge(df, atp_winprob[['score_index', 'win_probability']], how='left', on='score_index')

        elif 'wta' in league.lower():
            wta_winprob['score_index'] = (wta_winprob['Best of'].astype(int).astype(str) + '_' +
                                             wta_winprob['score_key'])
            df = pd.merge(df, wta_winprob[['score_index', 'win_probability']], how='left', on='score_index')

        winprob_table = atp_winprob if 'atp' in league.lower() else wta_winprob

        df = pd.merge(df, winprob_table[['score_index', 'win_probability']].rename(
            columns={'score_index': 'score_index_home_serve', 'win_probability': 'win_prob_if_home_serves'}),
                      how='left', on='score_index_home_serve')
        df = pd.merge(df, winprob_table[['score_index', 'win_probability']].rename(
            columns={'score_index': 'score_index_away_serve', 'win_probability': 'win_prob_if_away_serves'}),
                      how='left', on='score_index_away_serve')

        # Coarse lookup - if server ambiguous
        # coarse_index = everything except the trailing serve digit
        df.loc[is_live, 'coarse_index'] = df.loc[is_live, 'score_index'].str.rsplit('_', n=1).str[0]

        coarse_table = atp_coarse if 'atp' in league.lower() else wta_coarse  # built earlier via build_coarse_table
        coarse_lookup = coarse_table.reset_index().rename(columns={'lookup_key': 'coarse_index',
                                                                   'win_prob': 'coarse_win_prob'})
        df = pd.merge(df, coarse_lookup, how='left', on='coarse_index')

        df.loc[df['serve_ambiguous'], 'win_prob_if_home_serves'] = df['win_prob_if_home_serves'].fillna(
            df['coarse_win_prob'])
        df.loc[df['serve_ambiguous'], 'win_prob_if_away_serves'] = df['win_prob_if_away_serves'].fillna(
            df['coarse_win_prob'])

        df['win_probability'] = df['win_probability'].fillna(df['coarse_win_prob'])

        # Calculate excitement ranking
        df['Contribution_home2'] = df.get('Contribution_home2', 0) / 100.0
        df['Contribution_away2'] = df.get('Contribution_away2', 0) / 100.0
        df['rank_contrib_total'] = df['Contribution_home2'] + df['Contribution_away2']

        # Establish player bonuses
        bonus_map = {'carlos alcaraz': 15, 'coco gauff': 15, 'novak djokovic': 12.5, 'naomi osaka': 12.5,
                     'frances tiafoe': 7.5, 'alexandra eala': 10, 'ben shelton': 10, 'jasmine paolini': 7.5,
                     'joao fonseca': 7.5, 'taylor fritz': 5, 'jessica pegula': 5, 'danielle collins': 5,
                     'madison keys': 5, 'taylor townsend': 5, 'learner tien': 5, 'karolina muchova': 2.5,
                     'elina svitolina': 2.5, 'victoria azarenka': -2.5, 'aryna sabalenka': -2.5,
                     'jannik sinner': -2.5, 'andrey rublev': -5}
        df['bonus_home'] = df['Player_home_index'].map(bonus_map)
        df['bonus_away'] = df['Player_away_index'].map(bonus_map)
        df['bonus_home'] = df['bonus_home'].fillna(0)
        df['bonus_away'] = df['bonus_away'].fillna(0)

        # Preference bonuses and quality scores
        df['Preference_Bonus'] = (df['bonus_home'] + df['bonus_away']).clip(upper=15)
        df['Quality_Score'] = (df['rank_contrib_total'] * 15).clip(upper=30)

        if run == 'Pre-Event':
            odds, rem, use = fetch_odds_api(sport=sport, league=league)
            if not odds.empty:
                odds = odds.drop(columns=['id'], errors='ignore')
                df = pd.merge(df, odds, how='left', on='index2')
            else:
                df['h2h_home_avg'] = np.nan
                df['h2h_away_avg'] = np.nan

            home_pre = pd.to_numeric(df.get('h2h_home_avg', pd.Series(np.nan, index=df.index)), errors='coerce')
            away_pre = pd.to_numeric(df.get('h2h_away_avg', pd.Series(np.nan, index=df.index)), errors='coerce')
            df['home_odds_pre'] = home_pre
            df['away_odds_pre'] = away_pre
            per_diff_pre = abs(home_pre - away_pre)

            # 'commence_time_ET' only exists on rows where odds API matches via index2.
            # If it's present but per_diff_pre is still NaN, the game was found but no bookmaker
            # is offering a h2h line on it - usually because it's a lopsided mismatch.
            # Treat that as a likely blowout (low closeness) rather than the neutral midpoint
            # used for genuine merge failures.
            odds_matched = df['commence_time_ET'].notna() if 'commence_time_ET' in df.columns \
                else pd.Series(False, index=df.index)
            no_line_offered = odds_matched & per_diff_pre.isna()

            df['Closeness_Score'] = 30 * (1 - (per_diff_pre ** 0.5))
            df.loc[no_line_offered, 'Closeness_Score'] = 3 # no line offered --> assume lopsided
            df['Closeness_Score'] = df['Closeness_Score'].fillna(15) # true unknowns --> assume neutral midpoint
            df['Total'] = df['Base_Stakes'] + df['Quality_Score'] + df['Closeness_Score'] + df['Preference_Bonus']
        else: # Live
            # Shade primitive live win-probablities towards pre-game odds probabilities, where they exist.
            #   Shrink towards the pre-game prior early, let live evidence increasingly override it as the match
            #   progresses. Uses total games played so far (not game_per) as the progress signal for greater
            #   fidelity.
            expected_total_games = df['best_of'].map({3: 20, 5:33}).fillna(20)
            tennis_progress = (df.get('total_games', 0).fillna(0) / expected_total_games).clip(upper=1.0)
            live_weight = tennis_progress ** 1.5
            prior_weight = 1 - live_weight
            pregame_prob_raw = df.get('home_odds_pre', pd.Series(np.nan, index=df.index))

            for col in ['win_probability', 'win_prob_if_home_serves', 'win_prob_if_away_serves']:
                df[col] = prior_weight * pregame_prob_raw.fillna(df[col]) + live_weight * df[col]

            # Dynamic contributions to excitement rank - needed for live calculation
            df['away_win_prob'] = 1 - df.get('win_probability', 0.5)
            df['per_diff_live'] = abs(df.get('win_probability', 0.5) - df['away_win_prob'])

            # Output variables
            df['home_odds_live'] = df['win_probability']
            df['away_odds_live'] = df['away_win_prob']

            # Map game completion statuses to late-game excitement bonuses
            df['Late_Game_Bonus'] = compute_late_game_bonus(df['game_per'], df['per_diff_live'], df['Tiebreak_Bonus'])
            df['Live_Closeness'] = 30 * (1 - (df['per_diff_live'] ** 0.5))

            # Handle missing odds / NaN propogation
            if 'Live_Closeness' in df.columns:
                df['Live_Closeness'] = df['Live_Closeness'].fillna(15) # midpoint

            decisiveness_mult = compute_decisiveness_multiplier(df['per_diff_live'])
            df['Quality_Score_Base'] = df['Quality_Score']
            df['Preference_Bonus_Base'] = df['Preference_Bonus']
            df['Quality_Score'] = df['Quality_Score'] * decisiveness_mult
            df['Preference_Bonus'] = df['Preference_Bonus'] * decisiveness_mult
            df['Live'] = (df['Base_Stakes'] + df['Quality_Score'] + df['Live_Closeness'] +
                          df['Late_Game_Bonus'] + df['Preference_Bonus'])

            for label, wp_col in [('home_serve', 'win_prob_if_home_serves'), ('away_serve', 'win_prob_if_away_serves')]:
                per_diff = abs(df[wp_col] - (1 - df[wp_col]))
                df[f'Live_Closeness_{label}'] = (30 * (1 - (per_diff ** 0.5))).fillna(15)

                df[f'Late_Game_Bonus_{label}'] = compute_late_game_bonus(df['game_per'], per_diff, df['Tiebreak_Bonus'])
                df[f'Live_{label}'] = df['Base_Stakes'] + df['Quality_Score'] + df[f'Live_Closeness_{label}'] + df[
                    f'Late_Game_Bonus_{label}'] + df['Preference_Bonus']

            df['Live_low'] = df[['Live_home_serve', 'Live_away_serve']].min(axis=1)
            df['Live_high'] = df[['Live_home_serve', 'Live_away_serve']].max(axis=1)
            df['Live_Closeness_low'] = df[['Live_Closeness_home_serve', 'Live_Closeness_away_serve']].min(axis=1)
            df['Live_Closeness_high'] = df[['Live_Closeness_home_serve', 'Live_Closeness_away_serve']].max(axis=1)
            df['Late_Game_Bonus_low'] = df[['Late_Game_Bonus_home_serve', 'Late_Game_Bonus_away_serve']].min(axis=1)
            df['Late_Game_Bonus_high'] = df[['Late_Game_Bonus_home_serve', 'Late_Game_Bonus_away_serve']].max(axis=1)
            df['Home_Win_Pct_low'] = df[['win_prob_if_home_serves', 'win_prob_if_away_serves']].min(axis=1)
            df['Home_Win_Pct_high'] = df[['win_prob_if_home_serves', 'win_prob_if_away_serves']].max(axis=1)
            df['Away_Win_Pct_low'] = 1 - df['Home_Win_Pct_high']
            df['Away_Win_Pct_high'] = 1 - df['Home_Win_Pct_low']

    else:
        # Compress ranks dynamically onto 1-30 scale
        if league == 'mens-college-basketball':
            df['mbb_rank_away'] = df['mbb_rank_away'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))
            df['mbb_rank_home'] = df['mbb_rank_home'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))
        elif league == 'womens-college-basketball':
            df['wbb_rank_away'] = df['wbb_rank_away'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))
            df['wbb_rank_home'] = df['wbb_rank_home'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))
        else:
            if 'Rank_away' in df.columns:
                df['Rank_away'] = df['Rank_away'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))
            if 'Rank_home' in df.columns:
                df['Rank_home'] = df['Rank_home'].apply(lambda x: normalize_rank_for_contrib(x, league, rank_map))

        # Merge with rank contributions data
        if league == 'mens-college-basketball':
            df = pd.merge(df, contrib, how='left', left_on='mbb_rank_away', right_on='Rank')
            df = pd.merge(df, contrib, how='left', left_on='mbb_rank_home', right_on='Rank',
                          suffixes=('_away2', '_home2'))
        elif league == 'womens-college-basketball':
            df = pd.merge(df, contrib, how='left', left_on='wbb_rank_away', right_on='Rank')
            df = pd.merge(df, contrib, how='left', left_on='wbb_rank_home', right_on='Rank',
                          suffixes=('_away2', '_home2'))
        else:
            df = pd.merge(df, contrib, how='left', left_on='Rank_away', right_on='Rank')
            df = pd.merge(df, contrib, how='left', left_on='Rank_home', right_on='Rank',
                             suffixes=('_away2', '_home2'))

        if 'college-basketball' in league:
            # Filter - only include matchups involving at least one Top 25 team or PSU
            df = df.loc[(df['home_team_rank'] <= 25) | (df['away_team_rank'] <= 25) |
                        (df['home_team_abbrev'] == 'PSU') | (df['away_team_abbrev'] == 'PSU')]
        
        # Initialize home/away win probability columns if not already created
        if 'Home_Win_Prob' not in df.columns: df['Home_Win_Prob'] = np.nan
        if 'Away_Win_Prob' not in df.columns: df['Away_Win_Prob'] = np.nan
        if 'Draw_Prob' not in df.columns: df['Draw_Prob'] = np.nan

        if run_odds:
            if run == 'Pre-Event':
                needs_odds = True # ESPN doesn't include pre-event win probabilities
            else:
                # Active / live games filter
                is_live_game = ~df['status_shortDetail'].str.contains(r'\b(?:final|finished|postponed|scheduled|EDT|EST|Not started|walkover|FT)\b', case=False, na=False)

                # Only trigger API call if any game is active and missing ESPN win probabilities
                needs_odds = (df.loc[is_live_game, 'Home_Win_Prob'].isna().any() or
                              df.loc[is_live_game, 'Away_Win_Prob'].isna().any())

            # Pull odds data (from Odds API) and merge
            if needs_odds:
                odds, rem, use = fetch_odds_api(sport=sport, league=league)
                if not odds.empty:
                    # Drop the Odds API to prevent 'id' collisions
                    odds = odds.drop(columns=['id'], errors='ignore')

                    if run == 'Pre-Event':
                        df['odds_hint'] = build_odds_hints(df, odds)

                    df = pd.merge(df, odds, how='left', on='index2')
                    df['time_diff'] = (df['commence_time_ET'] - df['startDate_ET']).abs()
                    df = df.sort_values('time_diff').groupby('id', as_index=False).first()
        else:
            df['h2h_home_avg'] = np.nan
            df['h2h_away_avg'] = np.nan

        # Prioritize Odds API odds only if ESPN probabilities don't exist
        if 'h2h_away_avg' in df.columns:
            df['Away_Win_Prob'] = df['Away_Win_Prob'].fillna(df['h2h_away_avg'])
        if 'h2h_home_avg' in df.columns:
            df['Home_Win_Prob'] = df['Home_Win_Prob'].fillna(df['h2h_home_avg'])
            # df['Home_Win_Prob'] = df['Home_Win_Prob'].fillna(1 - df['h2h_away_avg'])
        if 'h2h_draw_avg' in df.columns:
            df['Draw_Prob'] = df['Draw_Prob'].fillna(df['h2h_draw_avg'])

        if run == 'Live':
            df['home_odds_live'] = df['Home_Win_Prob']
            df['away_odds_live'] = df['Away_Win_Prob']
            df['draw_odds_live'] = df['Draw_Prob']

        # Static contributions to rank - calculate pre-event
        df['Contribution_home2'] = df.get('Contribution_home2', 0) / 100.0
        df['Contribution_away2'] = df.get('Contribution_away2', 0) / 100.0
        df['rank_contrib_total'] = df['Contribution_home2'] + df['Contribution_away2']
        # df['rank_contrib_diff'] = 1 - abs(df['Contribution_home2'] - df['Contribution_away2'])

        if league == 'college-football':
            df['bonus'] = df.get('like_dislike_fb_home', 0) + df.get('like_dislike_fb_away', 0)
        elif league == 'mens-college-basketball':
            df['bonus'] = df.get('like_dislike_mbb_home', 0) + df.get('like_dislike_mbb_away', 0)
        elif league == 'womens-college-basketball':
            df['bonus'] = df.get('like_dislike_wbb_home', 0) + df.get('like_dislike_wbb_away', 0)
        else:
            df['bonus'] = df.get('Bonus_home', 0) + df.get('Bonus_away', 0)

        # Preference bonuses and quality scores
        df['Preference_Bonus'] = df['bonus'].clip(upper=15)
        df['Quality_Score'] = (df['rank_contrib_total'] * 15).clip(upper=30)

        if run == 'Pre-Event':
            # Dynamic contributions to excitement rank - calculated pre-event
            home_pre = pd.to_numeric(df.get('h2h_home_avg', pd.Series(np.nan, index=df.index)), errors='coerce')
            away_pre = pd.to_numeric(df.get('h2h_away_avg', pd.Series(np.nan, index=df.index)), errors='coerce')
            df['home_odds_pre'] = home_pre
            df['away_odds_pre'] = away_pre
            per_diff_pre = abs(home_pre - away_pre)

            # 'commence_time_ET' only exists on rows where odds API matches via index2.
            # If it's present but per_diff_pre is still NaN, the game was found but no bookmaker
            # is offering a h2h line on it - usually because it's a lopsided mismatch.
            # Treat that as a likely blowout (low closeness) rather than the neutral midpoint
            # used for genuine merge failures.
            odds_matched = df['commence_time_ET'].notna() if 'commence_time_ET' in df.columns \
                else pd.Series(False, index=df.index)
            no_line_offered = odds_matched & per_diff_pre.isna()

            df['Closeness_Score'] = 30 * (1 - (per_diff_pre ** 0.5))
            df.loc[no_line_offered, 'Closeness_Score'] = 3  # no line offered --> assume lopsided
            df['Closeness_Score'] = df['Closeness_Score'].fillna(15)  # true unknowns --> assume neutral midpoint
            df['Total'] = df['Base_Stakes'] + df['Quality_Score'] + df['Closeness_Score'] + df['Preference_Bonus']

        if run == 'Live':
            # Calculate total game score component of excitement index
            # df['score_mult'] = df['Total Score'] / 50 if league == 'college-football' else 0

            df['per_diff_live'] = abs(df.get('home_odds_live') - df.get('away_odds_live'))

            home_pre = pd.to_numeric(df.get('home_odds_pre'), errors='coerce')
            away_pre = pd.to_numeric(df.get('away_odds_pre'), errors='coerce')
            per_diff_pre_fallback = abs(home_pre - away_pre)

            per_diff_final = df['per_diff_live'].fillna(per_diff_pre_fallback)
            df['Live_Closeness'] = (30 * (1 - (per_diff_final ** 0.5))).fillna(15)

            # Map game completion statuses to late-game excitement bonuses
            df['Late_Game_Bonus'] = compute_late_game_bonus(df['game_per'], df['per_diff_live'], df['Tiebreak_Bonus'])

            decisiveness_mult = compute_decisiveness_multiplier(df['per_diff_live'])
            df['Quality_Score_Base'] = df['Quality_Score']
            df['Preference_Bonus_Base'] = df['Preference_Bonus']
            df['Quality_Score'] = df['Quality_Score'] * decisiveness_mult
            df['Preference_Bonus'] = df['Preference_Bonus'] * decisiveness_mult
            df['Live'] = (df['Base_Stakes'] + df['Quality_Score'] + df['Live_Closeness'] +
                          df['Late_Game_Bonus'] + df['Preference_Bonus'])

    tv_league_map = {'womens-college-volleyball': 'CVB', 'college-football': 'CFB', 'mens-college-basketball': 'MCBB',
                     'womens-college-basketball': 'WCBB'}
    tv_league = tv_league_map.get(league, df['league'].iloc[0] if len(df) > 0 else '')

    df['Broadcast'] = None
    # Merge with TV data to pull in broadcast data
    tv_data_sport = tv_data.loc[tv_data['league'] == tv_league].copy()
    tv_data_sport['sm_time'] = pd.to_datetime(tv_data_sport['sm_time'], errors='coerce')
    bcols = [col for col in tv_data_sport if col.startswith('broadcaster')]
    if not tv_data_sport.empty:
        df = pd.merge(df, tv_data_sport[bcols + ['index', 'sm_time']], how='left', on='index')
        df['time_diff2'] = (df['sm_time'] - df['startDate_ET']).abs()
        df = df.sort_values('time_diff2').groupby('id').first().reset_index()
        df['Broadcast'] = df['broadcaster_1']
        df['Broadcast'] = df['Broadcast'].replace('', None)

    df.loc[(df['Broadcast'].isnull()) & ~(df['espn_broadcast'].isnull()), 'Broadcast'] = df['espn_broadcast']
    df.loc[df['Broadcast'].isnull() & df['Sport'].str.contains('Tennis', na=False), 'Broadcast'] = 'TC+'
    df['League'] = df['league']

    # Classify the (possibly multi-broadcast) broadcast string down to a single best display name
    #   plus national/accessible flags
    classified = df['Broadcast'].apply(classify_broadcast)
    df['Broadcast_Display'] = classified.apply(lambda x: x[0])
    df['is_national'] = classified.apply(lambda x: x[1])
    df['is_accessible'] = classified.apply(lambda x: x[2])

    if run == 'Live':
        df['Home Win Pre %'] = df.get('home_odds_pre', np.nan)
        df['Away Win Pre %'] = df.get('away_odds_pre', np.nan)
        df['Home Win %'] = df.get('home_odds_live', df.get('home_win_prob', np.nan))
        df['Away Win %'] = df.get('away_odds_live', df.get('away_win_prob', np.nan))
        df['Draw %'] = df.get('draw_odds_live', np.nan)

    if run == 'Pre-Event':
        today_et = datetime.now(ZoneInfo('US/Eastern')).date()
        candidates = df[(df['Sport'] != '🏐 Volleyball') & (df['Date'] == today_et)]
        missing = candidates[candidates.get('home_odds_pre', pd.Series(np.nan, index=candidates.index)).isna() &
                             candidates.get('away_odds_pre', pd.Series(np.nan, index=candidates.index)).isna()]
    # else:
    #     missing = df[df.get('home_odds_live', pd.Series(np.nan, index=df.index)).isna() &
    #                  df.get('away_odds_live', pd.Series(np.nan, index=df.index)).isna()]
        if not missing.empty:
            print(f"[missing {run.lower()} odds] {sport} ({league}): " +
                  ", ".join(missing['Game'].fillna('(unknown matchup)').tolist()))

    return df, rem, use

def get_espn_daily_baseline(sport, league, force_refresh=False):
    # Setup GitHub Gist variables
    gist_id = st.secrets['github']['gist_id']
    github_token = st.secrets['github']['token']

    gist_url = f'https://api.github.com/gists/{gist_id}'
    headers = {
        'Authorization': f'token {github_token}',
        'Accept': 'application/vnd.github.v3+json',
        'User-Agent': 'UnifiedSportsDashboard/1.0'
    }
    filename = f'sports_cache_{sport}_{league}.json'

    mountain = pytz.timezone('US/Mountain')
    today_str = datetime.now(mountain).strftime('%Y-%m-%d')
    league_key = f'{sport}_{league}'

    league_data = {}

    # Fetch this league's own cached Gist data (not the whole Gist)
    try:
        req = requests.get(gist_url, headers=headers, timeout=10)
        req.raise_for_status()
        gist_content = req.json()

        # Extract the specific file's content
        if filename in gist_content.get('files', {}):
            file_info = gist_content['files'][filename]
            file_content = file_info.get('content') or ''
            if file_info.get('truncated') or not file_content:
                file_content = requests.get(file_info['raw_url'], timeout=10).text
            if file_content:
                league_data = json.loads(file_content)
    except Exception as e:
        print(f'Failed to read cached data for {league_key}: {e}')
        if not force_refresh:
            return pd.DataFrame()

    # Check if there is valid, fresh data for this league
    if not force_refresh and league_data.get('date') == today_str:
        return pd.DataFrame(league_data['data'])

    # Clear cache to ensure the app is using today's fresh data, not old caches
    fetch_odds_api.clear(sport, league)
    if 'Tennis' in sport:
        fetch_active_tennis_keys.clear(league)

    # If stale, missing, or corrupted, fetch new baseline
    sp_df = fetch_espn_events(sport=sport, league=league, mode='Pre-Event')
    if sp_df.empty: return pd.DataFrame()

    sp_df_pre, _, _ = process_espn_events(sp_df, sport=sport, league=league, run='Pre-Event')
    if sp_df_pre.empty: return pd.DataFrame()

    # Filter for today - use Mountain time  ## old - Eastern time to match across datasets
    # eastern = pytz.timezone('US/Eastern')
    today_mt = datetime.now(mountain).date()
    today_df = sp_df_pre.loc[sp_df_pre['Start Time (MT)'].dt.date == today_mt]
    today_df = today_df[[c for c in BASELINE_COLS if c in today_df.columns]]

    # Save fresh data back to the Gist
    # Use pandas to safely serialize Timestamps, then load back to dict
    safe_data = json.loads(today_df.to_json(orient='records', date_format='iso'))

    # Format payload specifically for Github Gist API (using PATCH to update)
    payload = {
        "files": {
            filename: {
                "content": json.dumps({'date': today_str, 'data': safe_data})
            }
        }
    }
    try:
        with GIST_WRITE_LOCK:
            resp = requests.patch(gist_url, json=payload, headers=headers, timeout=10)
            resp.raise_for_status()
    except Exception as e:
        print(f'Failed to save to GitHub cache for {league_key}: {e}')

    return today_df

def build_odds_hints(df, odds, window_min=20):
    """For ESPN rows whose index2 has no Odds API match, show our key names plus nearby Odds API games."""
    hints = pd.Series(None, index=df.index, dtype=object)
    unmatched = ~df['index2'].isin(odds['index2'])
    for i in df.index[unmatched]:
        key = str(df.at[i, 'index2'])
        espn_names = key[:-10].split('_')          # strip the mm/dd/YYYY suffix
        ours = ' / '.join(n if n else '(no mapping)' for n in espn_names)

        start = df.at[i, 'startDate_UTC']
        near = odds[(odds['commence_time_UTC'] - start).abs() <= pd.Timedelta(minutes=window_min)] \
            if pd.notna(start) else odds.iloc[0:0]
        shared = near[near['away_team'].isin(espn_names) | near['home_team'].isin(espn_names)]
        if not shared.empty:
            near = shared

        theirs = '; '.join(near['away_team'] + ' @ ' + near['home_team']) if not near.empty \
            else f'no Odds API game within ±{window_min} min'
        hints[i] = f'ours: {ours} | Odds API: {theirs}'
    return hints

def find_missing_pre_odds(pre_df_date, league, finished_ids=()):
    """Games in today's baseline with no pre-event odds merged in."""
    if league == 'womens-college-volleyball' or pre_df_date.empty:
        return []
    if 'home_odds_pre' not in pre_df_date.columns:
        return []
    no_odds = pre_df_date['home_odds_pre'].isna() & pre_df_date['away_odds_pre'].isna()
    if 'commence_time_ET' in pre_df_date.columns:
        merge_failed = no_odds & pre_df_date['commence_time_ET'].isna()
    else:
        merge_failed = no_odds
    today_key = (datetime.now(ZoneInfo('US/Eastern')) - timedelta(hours=1)).date()
    is_today = pd.to_datetime(pre_df_date['merge_date']).dt.date == today_key
    has_players = ~pre_df_date['Game'].str.contains(r'\bTBD\b', case=False, na=False)
    start_et = pd.to_datetime(pre_df_date['startDate_UTC'], utc=True, errors='coerce').dt.tz_convert('US/Eastern')
    has_real_time = (start_et.dt.hour != 0) | (start_et.dt.minute != 0)
    merge_failed = merge_failed & ~pre_df_date['id'].isin(finished_ids) & is_today & has_players & has_real_time
    out = pre_df_date.loc[merge_failed & pre_df_date['Game'].notna()]
    hints = out['odds_hint'] if 'odds_hint' in out.columns else pd.Series(None, index=out.index)
    return list(zip(out['Game'], hints))

# Process league data in parallel to boost speed efficiency
def process_one_league(sport, league, force_rebuild):
    """Body of the old per-iteration for-loop, for a single sport-league"""
    pre_df_date = get_espn_daily_baseline(sport, league, force_refresh=force_rebuild)

    if pre_df_date.empty:
        return None

    sp_df = fetch_espn_events(sport=sport, league=league, mode='Live')

    if sp_df.empty:
        return None

    is_done = sp_df['status_description'].str.contains(r'\b(?:final|retired|walkover|FT)\b', case=False, na=False)
    finished_ids = set(sp_df.loc[is_done, 'id'])
    missing_odds = find_missing_pre_odds(pre_df_date, league, finished_ids)

    is_live_mask = (
        ~sp_df['status_description'].str.contains(r'\b(?:final|scheduled|EDT|EST|FT)\b', case=False, na=False))
    sp_df_live = sp_df.loc[is_live_mask] if 'status_description' in sp_df.columns else sp_df

    # Determine if we should attempt to pull odds
    # 1. Must have a live game today (len(sp_df_live) > 0)
    # 2. Must not be Volleyball match
    should_run_odds = len(sp_df_live) > 0 and league != 'womens-college-volleyball'

    # Active / live games filter
    live_game_mask = ~sp_df['status_shortDetail'].str.contains(
        r'\b(?:final|finished|postponed|scheduled|EDT|EST|Not started|walkover|FT)\b', case=False, na=False)

    # Only trigger API call if any game is active and missing ESPN win probabilities
    needs_live_odds = (should_run_odds and 'Tennis' not in sport and (
        sp_df.loc[live_game_mask, 'Home_Win_Prob'].isna().any() or
        sp_df.loc[live_game_mask, 'Away_Win_Prob'].isna().any()
    ))

    # Setup base data for merge
    merge_cols = ['id', 'Total']
    if 'home_odds_pre' in pre_df_date.columns: merge_cols.extend(['home_odds_pre', 'away_odds_pre'])
    if 'Closeness_Score' in pre_df_date.columns: merge_cols.append('Closeness_Score')
    live_df = pd.merge(sp_df, pre_df_date[merge_cols], on='id', suffixes=(None, '_pre'))

    # Call processing function, setting run_odds based on whether the sport has live games
    # Only call Odds API if 'should_run_odds' is True
    live_sp_df, rem_sp, used_sp = process_espn_events(
        live_df,
        sport=sport,
        league=league,
        run='Live',
        run_odds=should_run_odds  # <--- Crucial to limit API calls during auto-refresh
    )

    # Usage statistics
    usage = (rem_sp, used_sp) if should_run_odds else None

    return live_sp_df, usage, missing_odds, needs_live_odds

def process_yesterday_league(sport, league):
    sp_df = fetch_espn_events(sport=sport, league=league, mode='Look-Back')
    if sp_df.empty:
        return None
    df, _, _ = process_espn_events(sp_df, sport=sport, league=league, run='Live', run_odds=False)
    if df.empty:
        return None
    is_final = df['Progress'].str.contains(
        r'\b(?:final|ended|retired|postponed|canceled|walkover|FT)\b', case=False, na=False)
    return df.loc[is_final]

def process_tomorrow_league(sport, league):
    sp_df = fetch_espn_events(sport=sport, league=league, mode='Pre-Event')
    if sp_df.empty:
        return None
    df, _, _ = process_espn_events(sp_df, sport=sport, league=league, run='Pre-Event', run_odds=False)
    if df.empty:
        return None
    dates_utc = pd.to_datetime(sp_df.drop_duplicates('id').set_index('id')['startDate'], utc=True)
    mountain = pytz.timezone('US/Mountain')
    df['Date'] = df['id'].map(dates_utc).dt.tz_convert(mountain).dt.strftime('%Y-%m-%d')
    tomorrow_str = (datetime.now(mountain) + timedelta(days=1)).strftime('%Y-%m-%d')
    return df.loc[df['Date'] == tomorrow_str]

@st.fragment
def render_details_button(row):
    if st.button("Details", key=f"details_{row['id']}", width='stretch'):
        show_game_detail(row)

@st.dialog("Game details")
def show_game_detail(row):
    st.markdown(f"**{row['Game']}**")
    if pd.notna(row.get('Stage')):
        st.caption(row['Stage'])
    score_val = row.get('Score_Compact', row.get('Score'))
    if pd.notna(score_val):
        st.write(score_val)

    st.divider()
    st.markdown("**Win probability**")
    if bool(row.get('serve_ambiguous')) and pd.notna(row.get('Home_Win_Pct_low')):
        st.caption("Server unclear — showing range across both scenarios")
        col1, col2 = st.columns(2)
        col1.metric("Away", f"{row['Away_Win_Pct_low'] * 100:.0f}–{row['Away_Win_Pct_high'] * 100:.0f}%")
        col2.metric("Home", f"{row['Home_Win_Pct_low'] * 100:.0f}–{row['Home_Win_Pct_high'] * 100:.0f}%")
    elif pd.notna(row.get('Home Win %')) or pd.notna(row.get('Away Win %')):
        col1, col2 = st.columns(2)
        if pd.notna(row.get('Away Win %')):
            col1.metric("Away", f"{row['Away Win %'] * 100:.0f}%")
        if pd.notna(row.get('Home Win %')):
            col2.metric("Home", f"{row['Home Win %'] * 100:.0f}%")
        if pd.notna(row.get('Draw %')):
            st.metric("Draw", f"{row['Draw %'] * 100:.0f}%")
        if pd.notna(row.get('Home Win Pre %')):
            st.caption(f"Pre-game home win: {row['Home Win Pre %'] * 100:.0f}%")
    elif pd.notna(row.get('Home Win Pre %')) or pd.notna(row.get('Away Win Pre %')):
        col1, col2 = st.columns(2)
        if pd.notna(row.get('Away Win Pre %')):
            col1.metric("Away (pre-game)", f"{row['Away Win Pre %'] * 100:.0f}%")
        if pd.notna(row.get('Home Win Pre %')):
            col2.metric("Home (pre-game)", f"{row['Home Win Pre %'] * 100:.0f}%")
    else:
        st.caption("No win probability data available.")

    st.divider()
    st.markdown("**Excitement index breakdown**")
    progress_str = str(row.get('Progress', ''))
    is_delayed = bool(re.search(r'Delayed|Delay|Rain Delay|Interrupted|Suspended', progress_str, re.IGNORECASE))
    start_time = row.get('Start Time (MT)')
    is_pregame = (
                         bool(re.search(r'EST|EDT|Scheduled|Not started', progress_str, re.IGNORECASE)) or
                         (pd.notna(start_time) and start_time > pd.Timestamp.now(tz='US/Mountain'))
                 ) and not is_delayed

    closeness_label = 'Pre-game closeness' if is_pregame else 'Live closeness'
    closeness_val = row.get('Closeness_Score') if is_pregame else row.get('Live_Closeness')
    if bool(row.get('serve_ambiguous')) and pd.notna(row.get('Live_low')):
        st.caption("Server unclear — showing range across both scenarios")
        components = [
            ('Base stakes', row.get('Base_Stakes'), row.get('Base_Stakes'), None),
            ('Quality score', row.get('Quality_Score'), row.get('Quality_Score'), row.get('Quality_Score_Base')),
            ('Live closeness', row.get('Live_Closeness_low'), row.get('Live_Closeness_high'), None),
            ('Late-game bonus', row.get('Late_Game_Bonus_low'), row.get('Late_Game_Bonus_high'), None),
            ('Preference bonus', row.get('Preference_Bonus'), row.get('Preference_Bonus'), row.get('Preference_Bonus_Base')),
        ]
        for label, low, high, base in components:
            if pd.notna(low) and pd.notna(high):
                line = f"{label}: {low:.1f}" if abs(high - low) < 0.05 else f"{label}: {low:.1f}-{high:.1f}"
                if pd.notna(base) and abs(base - low) >= 0.1:
                    line += f" (base: {base:.1f})"
                st.write(line)
    else:
        components = [
            ('Base stakes', row.get('Base_Stakes'), None),
            ('Quality score', row.get('Quality_Score'), row.get('Quality_Score_Base')),
            (closeness_label, closeness_val, None),
            ('Late-game bonus', row.get('Late_Game_Bonus'), None),
            ('Preference bonus', row.get('Preference_Bonus'), row.get('Preference_Bonus_Base')),
        ]
        for label, val, base in components:
            if pd.notna(val):
                line = f"{label}: {val:.1f}"
                if pd.notna(base) and abs(base - val) >= 0.1:
                    line += f" (base: {base:.1f})"
                st.write(line)

def excitement_color(value, vmin=0, vmax=100):
    """Interpolate background color from white (low) to red (high)."""
    t = max(0, min(1, (value - vmin) / (vmax - vmin)))
    r1, g1, b1 = 255, 255, 255   # white
    r2, g2, b2 = 200, 40, 40     # red
    r = int(r1 + (r2 - r1) * t)
    g = int(g1 + (g2 - g1) * t)
    b = int(b1 + (b2 - b1) * t)
    return r, g, b

def text_color_for_bg(r, g, b):
    """Pick dark or light text based on background luminance."""
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return '#1a1a1a' if luminance > 0.6 else '#ffffff'

def get_finished_score_display(row):
    away_score, home_score = row.get('Away Score'), row.get('Home Score')
    tennis_str = row.get('tennis_score_string')
    set_summary = row.get('set_summary') # volleyball per-set scores

    if pd.isna(away_score) or pd.isna(home_score):
        return row.get('Score_Compact')  # fallback for postponed/abnormal statuses

    if row.get('home_winner') == True:
        result = f"{int(home_score)}-{int(away_score)}"
        if pd.notna(tennis_str) and tennis_str != '':
            flipped_sets = re.sub(r'(\d+)-(\d+)', lambda m: f"{m.group(2)}-{m.group(1)}", tennis_str)
            result += f" ({flipped_sets})"
        elif pd.notna(set_summary) and set_summary != '':
            flipped_sets = re.sub(r'(\d+)-(\d+)', lambda m: f"{m.group(2)}-{m.group(1)}", set_summary)
            result += f" ({flipped_sets})"
    else:
        result = f"{int(away_score)}-{int(home_score)}"
        if pd.notna(tennis_str) and tennis_str != '':
            result += f" ({tennis_str})"
        elif pd.notna(set_summary) and set_summary != '':
            result += f" ({set_summary})"

    extra = re.search(r'Final/(\w+)', str(row.get('Progress', '')))
    if extra:
        result += f" ({extra.group(1)})"

    return result

def render_game_card(row, index_col='Live', show_score=True,
                     use_start_time_label=False, is_live=False, show_details=True):
    idx_val = row.get(index_col)

    if is_live:
        border_color = '#c82828'
        border_width = '2px'
    else:
        border_color = 'rgba(128,128,128,0.4)'
        border_width = '1px'

    if use_start_time_label:
        start_time = row.get('Start Time (MT)')
        progress = start_time.tz_convert(USER_TZ).strftime('%I:%M %p').lstrip('0') if pd.notna(start_time) else ''
    else:
        progress = row.get('Progress', '')
        if pd.notna(progress) and 'Tennis' in str(row.get('Sport', '')):
            if re.match(r'^\d+(st|nd|rd|th)$', str(progress).strip()):
                progress = f"{progress} Set"

    if is_live:
        live_badge = ("<span style='display:inline-flex;align-items:center;gap:4px;'>"
                      "<span style='width:6px;height:6px;border-radius:50%;background:#c82828;"
                      "display:inline-block;'></span><span>Live</span></span>")
        top_right_html = f"{live_badge} · {progress}" if progress else live_badge
    else:
        top_right_html = progress

    top_left_text = f"{row['Sport']} · {row['League']}"
    if pd.notna(row.get('Stage')):
        top_left_text += f" · {row['Stage']}"

    broadcast_label = row.get('Broadcast_Display') if pd.notna(row.get('Broadcast_Display')) else row.get('Broadcast')
    broadcast_html = (f"<span style='font-size:12px;background:rgba(59,130,246,0.18);color:#3b82f6;"
                      f"padding:3px 8px;border-radius:6px;display:inline-block;font-weight:500;'>{broadcast_label}</span>"
                      if pd.notna(broadcast_label) else '')
    score_html = (f"<div style='font-size:17px;font-weight:500;color:var(--text-color);margin-top:4px;'>{row['Score_Compact']}</div>"
                  if show_score and pd.notna(row.get('Score_Compact')) else '')

    index_html = ''
    is_ambiguous = (
            bool(row.get('serve_ambiguous')) and
            pd.notna(row.get('Live_low')) and pd.notna(row.get('Live_high'))
    )

    if is_ambiguous:
        low, high = row['Live_low'], row['Live_high']
        r, g, b = excitement_color((low + high) / 2)  # color by midpoint
        txt_color = text_color_for_bg(r, g, b)
        index_html = (f"<span title='Server unclear \u2014 range across both scenarios' "
                      f"style='background:rgb({r},{g},{b});color:{txt_color};"
                      f"font-size:20px;font-weight:700;padding:4px 12px;border-radius:8px;"
                      f"display:inline-block;'>{low:.0f}\u2013{high:.0f}</span>")
    elif pd.notna(idx_val):
        r, g, b = excitement_color(idx_val)
        txt_color = text_color_for_bg(r, g, b)
        index_html = (f"<span style='background:rgb({r},{g},{b});color:{txt_color};"
                      f"font-size:22px;font-weight:700;padding:4px 14px;border-radius:8px;"
                      f"display:inline-block;'>{idx_val:.0f}</span>")

    card_html = (
        f"<div style='border:{border_width} solid {border_color};border-radius:12px;padding:14px 18px 18px;margin-bottom:12px;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;width:100%;'>"
        f"<span style='font-size:13px;color:var(--text-color);opacity:0.6;'>{top_left_text}</span>"
        f"<span style='font-size:12px;color:var(--text-color);opacity:0.6;text-align:right;'>{top_right_html}</span>"
        f"</div>"
        f"<div style='font-weight:600;font-size:15px;color:var(--text-color);margin-top:6px;'>{row['Game']}</div>"
        f"{score_html}"
        f"<div style='display:flex;justify-content:space-between;align-items:center;margin-top:10px;margin-bottom:6px;'>"
        f"<span>{broadcast_html}</span>"
        f"<span style='margin-top:-4px;'>{index_html}</span>"
        f"</div>"
        f"</div>"
    )

    st.markdown(card_html, unsafe_allow_html=True)

    if show_details:
        render_details_button(row)


def render_card_grid(df, index_col='Live', n_cols=3, show_score=True,
                     use_start_time_label=False, is_live=False, show_details=True):
    rows = list(df.iterrows())
    for row_start in range(0, len(rows), n_cols):
        row_chunk = rows[row_start:row_start + n_cols]
        cols = st.columns(n_cols)
        for col, (_, row) in zip(cols, row_chunk):
            with col:
                render_game_card(row, index_col=index_col, show_score=show_score,
                                 use_start_time_label=use_start_time_label, is_live=is_live,
                                 show_details=show_details)

def render_finished_card(row):
    game_val = row['Game'] if pd.notna(row['Game']) else f"{row.get('Away', '')} @ {row.get('Home', '')}"
    away_name, home_name = game_val.split(' @ ', 1) if ' @ ' in game_val else (game_val, '')

    if row.get('away_winner') == True:
        game_html = (f"<span style='font-weight:600;color:var(--text-color);'>{away_name}</span> "
                    f"<span style='opacity:0.5;font-size:12px;'>defeated</span> "
                    f"<span style='opacity:0.55;color:var(--text-color);'>{home_name}</span>")
    elif row.get('home_winner') == True:
        game_html = (f"<span style='font-weight:600;color:var(--text-color);'>{home_name}</span> "
                    f"<span style='opacity:0.5;font-size:12px;'>defeated</span> "
                    f"<span style='opacity:0.55;color:var(--text-color);'>{away_name}</span>")
    else:
        game_html = f"<span style='color:var(--text-color);'>{away_name}</span> <span style='opacity:0.5;'>vs</span> <span style='color:var(--text-color);'>{home_name}</span>"

    score_text = get_finished_score_display(row)
    score_html = (
        f"<div style='font-size:15px;font-weight:500;color:var(--text-color);margin-top:4px;'>{score_text}</div>"
        if pd.notna(score_text) else '')

    stage = row.get('Stage')
    is_tennis = 'ATP' in str(row.get('League', '')) or 'WTA' in str(row.get('League', ''))
    show_stage = (pd.notna(stage) and str(stage).strip() != '' and not is_tennis
                  and not re.search(r'regular season|preseason', str(stage), re.I))
    stage_html = (f"<div style='font-size:12px;color:var(--text-color);opacity:0.6;margin-top:2px;'>{stage}</div>"
                  if show_stage else '')

    start_time = row.get('Start Time (MT)')
    time_str = start_time.tz_convert(USER_TZ).strftime('%I:%M %p').lstrip('0') if pd.notna(start_time) else ''

    card_html = (
        f"<div style='border:1px solid rgba(128,128,128,0.25);border-radius:12px;padding:10px 16px;margin-bottom:10px;opacity:0.7;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;width:100%;'>"
        f"<span style='font-size:12px;color:var(--text-color);opacity:0.6;'>{time_str}</span>"
        f"<span style='font-size:11px;color:var(--text-color);opacity:0.5;text-transform:uppercase;letter-spacing:0.03em;'>Final</span>"
        f"</div>"
        f"<div style='font-size:14px;margin-top:4px;'>{game_html}</div>"
        f"{score_html}"
        f"{stage_html}"
        f"</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_finished_card_grid(df, n_cols=4):
    rows = list(df.iterrows())
    for row_start in range(0, len(rows), n_cols):
        row_chunk = rows[row_start:row_start + n_cols]
        cols = st.columns(n_cols)
        for col, (_, row) in zip(cols, row_chunk):
            with col:
                render_finished_card(row)

def render_upcoming_sort_control(state_key):
    """Render a Start Time / Excitement Index sort radio and return (sort_cols, sort_ascending)."""
    mode = st.radio("Sort by", ('Start Time', 'Excitement Index'),
                     index=('Start Time', 'Excitement Index').index(st.session_state[state_key]),
                     horizontal=True, key=f'{state_key}_radio')
    st.session_state[state_key] = mode
    if mode == 'Excitement Index':
        return ['Total', 'Start Time (MT)'], [False, True]
    return ['Start Time (MT)', 'Total'], [True, False]

#======================================================================================================================#
#  MAIN EXECUTION AND UI
#======================================================================================================================#
st.set_page_config(page_title='Unified Sports Dashboard', layout='wide')
st.title('Unified Sports Dashboard')
USER_TZ = st.context.timezone or 'US/Mountain'

if 'filter_nonnational' not in st.session_state: st.session_state['filter_nonnational'] = False
if 'filter_unavailable' not in st.session_state: st.session_state['filter_unavailable'] = False
if 'soon_sort_mode' not in st.session_state: st.session_state['soon_sort_mode'] = 'Start Time'
if 'later_sort_mode' not in st.session_state: st.session_state['later_sort_mode'] = 'Start Time'

if 'day_selector' not in st.session_state:
    now_mt = datetime.now(pytz.timezone('US/Mountain'))
    st.session_state['day_selector'] = 'Yesterday' if now_mt.hour < 9 else 'Today'

DAYS = ['Yesterday', 'Today', 'Tomorrow']

def step_day(delta):
    current = st.session_state.get('day_selector', 'Today')
    idx = DAYS.index(current)
    st.session_state['day_selector'] = DAYS[max(0, min(2, idx + delta))]

idx = DAYS.index(st.session_state['day_selector'])
prev_day = DAYS[idx - 1] if idx > 0 else None
next_day = DAYS[idx + 1] if idx < len(DAYS) - 1 else None

col_l, col_mid, col_r = st.columns([1, 2, 1])
with col_l:
    if prev_day:
        st.button(f'⬅️ {prev_day}', on_click=step_day, args=(-1,), width='stretch')
with col_mid:
    st.markdown(f"<h3 style='text-align:center;'>{st.session_state['day_selector']}</h3>", unsafe_allow_html=True)
with col_r:
    if next_day:
        st.button(f'{next_day} ➡️', on_click=step_day, args=(1,), width='stretch')

st.caption(f"Times shown in {USER_TZ}")

st.divider()
col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    filter_unavailable = st.checkbox('🚫 Show Only Accessible Games', value=st.session_state.get('filter_unavailable'))
    st.session_state['filter_unavailable'] = filter_unavailable
    filter_nonnational = st.checkbox('🎥 Show Only National Games', value=st.session_state.get('filter_nonnational'))
    st.session_state['filter_nonnational'] = filter_nonnational
with col2:
    if st.button('🔄 Refresh Game Data'):
        fetch_espn_events.clear()
        st.rerun()
    if st.button('⚠️ Rebuild Daily Baseline'):
        # Clean the odds API cache just in case the nulls are stuck there
        fetch_odds_api.clear()
        fetch_active_tennis_keys.clear()
        # Set a flag to trigger the rebuild on the next rerun
        st.session_state['force_rebuild'] = True
        st.rerun()

selected_day = st.session_state['day_selector']
odds_refresh_targets = []
if selected_day == 'Today':
    # Catch the rebuild flag (defaults to False, resets to False after popping)
    force_rebuild = st.session_state.pop('force_rebuild', False)

    # Process today's games/matches
    all_df = pd.DataFrame()
    remaining, used = [], []
    all_missing_odds = []

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(process_one_league, sport, league, force_rebuild): (sport, league)
            for sport, league in SPORT_LEAGUES
        }
        for future in as_completed(futures):
            sport, league = futures[future]
            try:
                result = future.result()
            except Exception as e:
                import traceback
                st.warning(f"Failed to process {sport} ({league}): {e}")
                st.code(traceback.format_exc())
                continue
            if result is None:
                continue
            live_sp_df, usage, missing_odds, needs_live_odds = result
            if needs_live_odds:
                odds_refresh_targets.append((sport, league))
            all_missing_odds.extend(missing_odds)
            all_df = live_sp_df.copy() if all_df.empty else pd.concat([all_df, live_sp_df])
            if usage:
                remaining.append(usage[0])
                used.append(usage[1])
    if all_missing_odds:
        with st.expander(f"⚠️ Missing pre-event odds for {len(all_missing_odds)} game(s)"):
            lines = []
            for game, hint in all_missing_odds:
                lines.append(f"- {game}")
                if pd.notna(hint) and hint:
                    lines.append(f"    - {hint}")
            st.warning("\n".join(lines))

    # ------------------------------------------
    # Filter and categorize view
    # ------------------------------------------
    with col2:
        if st.button('🔄 Refresh Odds', disabled=not odds_refresh_targets,
                     help='Re-fetch odds for live games with no real-time win probability'):
            for sport_to_refresh, league_to_refresh in odds_refresh_targets:
                fetch_odds_api.clear(sport_to_refresh, league_to_refresh)
            st.rerun()

    if not all_df.empty:
        all_df = all_df.reset_index(drop=True)

        available_leagues = sorted(all_df['League'].dropna().unique().tolist())

        if 'leagues_filter_stored' not in st.session_state:
            st.session_state['leagues_filter_stored'] = available_leagues

        # Reconcile against what's actually present right now, so a stale entry
        # never gets passed as an invalid default
        stored_selection = [lg for lg in st.session_state['leagues_filter_stored'] if lg in available_leagues]

        with col3:
            selected_leagues = st.multiselect("Filter by League",
                                              options=available_leagues,
                                              default=stored_selection)

            excitement_cutoff = st.number_input("Minimum Excitement Index",
                                                min_value=0, max_value=150, value=0, step=5)

        st.session_state['leagues_filter_stored'] = selected_leagues

        # Apply global filters - but exempt completed games, which should always display
        is_final_pre = all_df['Progress'].str.contains(r'\b(?:final|ended|retired|postponed|canceled|walkover|FT)\b',
                                                       case=False, na=False)

        if st.session_state['filter_unavailable']:
            all_df = all_df[is_final_pre | (all_df['is_accessible'] & all_df['Broadcast'].notna())]
        if st.session_state['filter_nonnational']:
            all_df = all_df[is_final_pre | (all_df['is_national'] & all_df['Broadcast'].notna())]

        all_df = all_df[all_df['League'].isin(selected_leagues)]

        # Tennis next day filtering
        tennis_next_filter = (
                (all_df['Sport'].str.contains('Tennis')) &
                (all_df['Start Time (MT)'].dt.hour == 22) &
                (all_df['Start Time (MT)'].dt.minute == 0)
        )

        all_df = all_df[~tennis_next_filter]

        # Time boundaries and status filters
        now = pd.Timestamp.now(tz='US/Mountain')
        one_hour_later = now + pd.Timedelta(hours=1)

        is_final = all_df['Progress'].str.contains(r'\b(?:final|ended|retired|postponed|canceled|walkover|FT)\b',
                                                   case=False, na=False)
        is_delayed = ((all_df['Progress'].str.contains(
            'Delayed|Delay|Rain Delay|Interrupted|Suspended', case=False, na=False)) &
                      (all_df['Start Time (MT)'] <= now))
        is_unstarted = (all_df['Progress'].str.contains('EST|EDT|Scheduled|Not started', case=False, na=False) |
                        (all_df['Start Time (MT)'] > now)) & ~is_delayed
        is_live = ~is_final & ~is_unstarted & ~is_delayed

        all_df_live = all_df.loc[is_live & ((all_df['Live'] >= excitement_cutoff) | all_df['Live'].isna())].sort_values(
            'Live', ascending=False)
        all_df_delayed = all_df.loc[is_delayed].sort_values('Total', ascending=False)
        all_df_final = all_df.loc[is_final].sort_values('Start Time (MT)', ascending=False)

        future_games = all_df.loc[is_unstarted]
        all_df_soon_raw = future_games.loc[future_games['Start Time (MT)'] <= one_hour_later]
        all_df_later_raw = future_games.loc[future_games['Start Time (MT)'] > one_hour_later]

        # Set colormap
        colors = ['dimgray', 'darkgreen']
        gra_gre = LinearSegmentedColormap.from_list("GrayToGreen", colors)

        if not all_df_live.empty:
            st.subheader('🔴 Live Now')
            render_card_grid(all_df_live, index_col='Live', n_cols=4, is_live=True, show_details=True)

        else:
            st.write('No live games at this time')

        if not all_df_delayed.empty:
            st.subheader('⏸️ Weather Delay / Paused')
            render_card_grid(all_df_delayed, index_col='Total', n_cols=4, show_details=True)

        if not all_df_soon_raw.empty:
            st.subheader('⏳ Starting in the next hour')
            sort_cols, sort_asc = render_upcoming_sort_control('soon_sort_mode')
            all_df_soon = all_df_soon_raw.sort_values(sort_cols, ascending=sort_asc)
            render_card_grid(all_df_soon, index_col='Total', n_cols=3, show_score=False,
                             use_start_time_label=True, show_details=True)

        if not all_df_later_raw.empty:
            st.subheader('📅 Later Today')
            sort_cols, sort_asc = render_upcoming_sort_control('later_sort_mode')
            all_df_later = all_df_later_raw.sort_values(sort_cols, ascending=sort_asc)
            render_card_grid(all_df_later, index_col='Total', n_cols=3, show_score=False,
                             use_start_time_label=True, show_details=True)

        if not all_df_final.empty:
            st.subheader('✅ Finished')
            finished_leagues = (all_df_final['League'].dropna().unique().tolist())
            finished_leagues.sort()

            for lg in finished_leagues:
                lg_df = all_df_final[all_df_final['League'] == lg].copy()

                if lg_df.empty:
                    continue

                if 'ATP' in lg or 'WTA' in lg:
                    finished_tourneys = lg_df['Stage'].unique().tolist()
                    for trny in finished_tourneys:
                        trny_df = lg_df[lg_df['Stage'] == trny].copy()
                        lg_trny = f'{lg}: {trny}'

                        st.markdown(f'### {lg_trny}')
                        trny_df = trny_df.sort_values('Start Time (MT)', ascending=False)
                        render_finished_card_grid(trny_df)
                else:
                    st.markdown(f'### {lg}')
                    lg_df = lg_df.sort_values('Start Time (MT)', ascending=False)
                    render_finished_card_grid(lg_df)

        quota_remain, quota_used = fetch_odds_api_quota()
        if not np.isnan(quota_remain):
            st.caption(f"Odds API Requests Remaining: {quota_remain:.0f} (used: {quota_used:.0f})")

    else:
        st.write('No games scheduled for today (or waiting for baseline to cache)')

elif selected_day == 'Yesterday':
    # Process yesterday's games/matches
    all_df_yesterday = pd.DataFrame()

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(process_yesterday_league, sport, league): (sport, league)
            for sport, league in SPORT_LEAGUES
        }
        for future in as_completed(futures):
            sport, league = futures[future]
            try:
                result = future.result()
            except Exception as e:
                import traceback
                st.warning(f"Failed to process {sport} ({league}): {e}")
                st.code(traceback.format_exc())
                continue
            if result is None:
                continue
            yest_sp_df = result
            all_df_yesterday = yest_sp_df.copy() if all_df_yesterday.empty else pd.concat([all_df_yesterday, yest_sp_df])

    all_df_yesterday = all_df_yesterday.reset_index(drop=True)

    st.subheader('✅ Finished')
    finished_leagues = (all_df_yesterday['League'].dropna().unique().tolist())
    finished_leagues.sort()

    for lg in finished_leagues:
        lg_df = all_df_yesterday[all_df_yesterday['League'] == lg].copy()

        if lg_df.empty:
            continue

        if 'ATP' in lg or 'WTA' in lg:
            finished_tourneys = lg_df['Stage'].unique().tolist()
            for trny in finished_tourneys:
                trny_df = lg_df[lg_df['Stage'] == trny].copy()
                lg_trny = f'{lg}: {trny}'

                st.markdown(f'### {lg_trny}')
                trny_df = trny_df.sort_values('Start Time (MT)', ascending=True)
                render_finished_card_grid(trny_df)
        else:
            st.markdown(f'### {lg}')
            lg_df = lg_df.sort_values('Start Time (MT)', ascending=True)
            render_finished_card_grid(lg_df)

else: # tomorrow
    # Process tomorrow's games/matches
    all_df_tomorrow = pd.DataFrame()

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(process_tomorrow_league, sport, league): (sport, league)
            for sport, league in SPORT_LEAGUES
        }
        for future in as_completed(futures):
            sport, league = futures[future]
            try:
                result = future.result()
            except Exception as e:
                import traceback

                st.warning(f"Failed to process {sport} ({league}): {e}")
                st.code(traceback.format_exc())
                continue
            if result is None:
                continue
            tmrw_sp_df = result
            all_df_tomorrow = tmrw_sp_df.copy() if all_df_tomorrow.empty else pd.concat(
                [all_df_tomorrow, tmrw_sp_df])

    all_df_tomorrow = all_df_tomorrow.reset_index(drop=True)

    # Apply TV filters
    if st.session_state['filter_unavailable']:
        all_df_tomorrow = all_df_tomorrow[all_df_tomorrow['is_accessible'] & all_df_tomorrow['Broadcast'].notna()]
    if st.session_state['filter_nonnational']:
        all_df_tomorrow = all_df_tomorrow[all_df_tomorrow['is_national'] & all_df_tomorrow['Broadcast'].notna()]

    st.subheader('📅 Tomorrow')
    tomorrow_leagues = (all_df_tomorrow['League'].dropna().unique().tolist())
    tomorrow_leagues.sort()

    for lg in tomorrow_leagues:
        lg_df = all_df_tomorrow[all_df_tomorrow['League'] == lg].copy()

        if lg_df.empty:
            continue

        if 'ATP' in lg or 'WTA' in lg:
            tomorrow_tourneys = lg_df['Stage'].unique().tolist()
            for trny in tomorrow_tourneys:
                trny_df = lg_df[lg_df['Stage'] == trny].copy()
                lg_trny = f'{lg}: {trny}'

                st.markdown(f'### {lg_trny}')
                trny_df = trny_df.sort_values('Start Time (MT)', ascending=True)
                render_card_grid(trny_df, index_col=None, show_score=False, use_start_time_label=True, show_details=True)
        else:
            st.markdown(f'### {lg}')
            lg_df = lg_df.sort_values('Start Time (MT)', ascending=True)
            render_card_grid(lg_df, index_col=None, show_score=False, use_start_time_label=True, show_details=True)