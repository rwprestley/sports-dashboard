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

# Limit OpenMP/BLAS threads to avoid C-level thread explosion
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from pandas import DataFrame

pd.set_option('future.no_silent_downcasting', True)

# -------------------------
# Persistent Daily Cache for Pre-Event Data
# -------------------------

CACHE_DIR = "daily_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def get_cache_path(league):
    # Each league gets its own daily cache file
    today_str = datetime.now(pytz.timezone("US/Mountain")).strftime("%Y-%m-%d")
    return os.path.join(CACHE_DIR, f"{league}_pre_{today_str}.csv")

#======================================================================================================================#
#  USER VARIABLES - UPDATE AS NEEDED
#======================================================================================================================#
sports = ['🏐 Volleyball' , '🏈 Football', '⚾ Baseball', '🏀 Basketball', '🏈 Football', '🏀 Basketball',
           '🏒 Hockey', '🏀 Basketball', '🏀 Basketball', '🎾 Tennis', '🎾 Tennis']
lgs = ['womens-college-volleyball', 'college-football', 'mlb', 'nba', 'nfl', 'wnba',
        'nhl', 'mens-college-basketball', 'womens-college-basketball', 'atp', 'wta']
non_nat_networks = ['ESPN+', 'SEC+', 'SECN+', 'Big 12 Now', 'ACC Network Extra', 'ACCNX', 'NBA League Pass',
                    'NFL+', 'BTN+', 'B1G+', 'Flosports', 'NHL Power Play on ESPN+', 'NEC Front Row',
                    'ESPN+/Hulu', 'ACC Extra', 'MW Network', 'Flo Hoops']
non_access_networks = ['Big 12 Now', 'NBA League Pass', 'BTN+', 'B1G+', 'Flosports', 'CBSSN', 'NEC Front Row',
                       'NHL Network', 'NHLN', 'NHL Net', 'NBA TV', 'MW Network', 'Flo Hoops']

API_KEY = st.secrets.get('odds_api', {}).get('api_key', None)
REGIONS = 'us'  # uk | us | eu | au. Multiple can be specified if comma delimited
MARKETS = 'h2h'  # h2h | spreads | totals. Multiple can be specified if comma-delimited
ODDS_FORMAT = 'american'  # decimal | american
DATE_FORMAT = 'iso'  # iso | unix

DATA_CACHE_TTL_SECONDS = 30 * 60 # 30 minutes cache for schedule/odds
LIVE_CACHE_TTL_SECONDS = 60 # 1 minute for live ESPN events
AUTO_REFRESH_MS_DEFAULT = 10 * 60 * 1000 # 10 minutes for optional auto-refresh in Live mode

ESPN_SNAPSHOT_FILE = 'espn_last_snapshot.csv'
ESPN_FINALIZED_FILE = 'espn_finalized_times.csv'
TENNIS_SNAPSHOT_FILE = 'tennis_last_snapshot.csv'
TENNIS_FINALIZED_FILE = 'tennis_finalized_times.csv'
#======================================================================================================================#

# Read in data
mults = pd.read_csv('mults.csv')
tennis_mults = pd.read_csv('tennis_mults.csv')
contrib = pd.read_csv('rank_contribution.csv') # Mapping ranks to contributions
vb_ranks = pd.read_csv('volleyball_rankings.csv') # NCAA VB rankings
mlb_rank = pd.read_csv('mlb_rank.csv') # MLB rankings
wnba_rank = pd.read_csv('wnba_rank.csv') # WNBa rankings
nfl_rank = pd.read_csv('nfl_rank.csv') # NFL rankings
nhl_rank = pd.read_csv('nhl_rank.csv')
nba_rank = pd.read_csv('nba_rank.csv')
atp_rank = pd.read_csv('atp_rankings.csv')
wta_rank = pd.read_csv('wta_rankings.csv')
tv_data = pd.read_csv('broadcast_data.csv') # TV broadcast data
ncaavb_winprob = pd.read_csv('ncaavb_winprob.csv')

#======================================================================================================================#
#  FUNCTIONS
#======================================================================================================================#
def safe_load_cache(file_path):
    """
    Attempts to load a CSV. If it's missing, empty, or corrupted,
    it deletes the file and returns None.
    """
    if os.path.exists(file_path):
        if os.path.getsize(file_path) > 0:
            try:
                df = pd.read_csv(file_path)
                if not df.empty:
                    return df
            except Exception:
                pass
        # If we reach here, the file is invalid, empty, or size 0
        try:
            os.remove(file_path)
        except OSError:
            pass
    return None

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

    return name.strip()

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

def detect_new_final_games(current_df, snapshot_file, status_colname):
    # Load old snapshots, if they exist
    if os.path.exists(snapshot_file):
        prev_df = pd.read_csv(snapshot_file)
    else:
        prev_df = pd.DataFrame(columns=['id', status_colname])

    # Save the new snapshots for next time
    current_df[['id', status_colname]].to_csv(snapshot_file, index=False)

    # If no previous snapshot, nothing to compare
    if prev_df.empty:
        return pd.DataFrame()

    # Merge previous + current
    current_df['id'] = current_df['id'].astype('str')
    prev_df['id'] = prev_df['id'].astype('str')
    merged = current_df.merge(prev_df, on='id', how='left', suffixes=('', '_prev'))

    # Find games that just became final
    mask = (merged[status_colname + '_prev'].notna() &
            ~merged[status_colname + '_prev'].str.contains('final', case=False, na=False) &
            ((merged[status_colname].str.contains('final', case=False, na=False)) |
              (merged[status_colname].str.contains('retired', case=False, na=False))))

    newly_final = merged.loc[mask, ['id']].copy()
    newly_final['finalized_at'] = datetime.now()

    return newly_final

def update_finalized_log(newly_final, finalized_file):
    if newly_final.empty:
        return

    if os.path.exists(finalized_file):
        log_df = pd.read_csv(finalized_file)
        log_df = pd.concat([log_df, newly_final], ignore_index=True)
    else:
        log_df = newly_final

    log_df.to_csv(finalized_file, index=False)

def merge_finalized_times(all_df, finalized_file):
    if not os.path.exists(finalized_file):
        all_df['finalized_at'] = pd.NaT
        return all_df

    log_df = pd.read_csv(finalized_file)
    return all_df.merge(log_df, on='id', how='left')


def fetch_tennis_matches():   # date_str = "2025-02-20"
    # 1. Setup Headers to look like a real browser
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://www.sofascore.com/",
        "Origin": "https://www.sofascore.com"
    }

    today = datetime.now(ZoneInfo('US/Mountain'))
    days = today + timedelta(days=1)
    dates = pd.date_range(today, days, freq='d').strftime('%Y-%m-%d')

    all_events = []
    for date_str in dates:
        url = f"https://api.sofascore.com/api/v1/sport/tennis/scheduled-events/{date_str}"
        try:
            response = requests.get(url, headers=headers, impersonate='chrome', timeout=15)
            if response.status_code == 200:
                data = response.json()
                events = data.get('events', [])
                all_events.extend(events)
            else:
                st.error(f"Error {response.status_code}: Access denied")
        except Exception as e:
            st.error(f"Error fetching data for {date_str}: {e}")

    parsed_data = []
    for m in all_events:
        parsed_data.append({
            "tournament": m.get("tournament", {}).get("uniqueTournament", {}).get("name", ''),
            "league": m.get("tournament", {}).get("uniqueTournament", {}).get("category", {}).get("name", ''),
            "surface": m.get("tournament", {}).get("uniqueTournament", {}).get("groundType", ''),
            "points": m.get("tournament", {}).get("uniqueTournament", {}).get("tennisPoints", ''),
            "round": m.get("roundInfo", {}).get("name", ''),
            "status": m.get("status", {}).get("description", ''),
            "home_name": m.get("homeTeam", {}).get("name", ''),
            "away_name": m.get("awayTeam", {}).get("name", ''),
            "home_sets": m.get("homeScore", {}).get("current", np.nan),
            "away_sets": m.get("awayScore", {}).get("current", np.nan),
            "home_period1": m.get("homeScore", {}).get("period1", np.nan),
            "home_period2": m.get("homeScore", {}).get("period2", np.nan),
            "home_period3": m.get("homeScore", {}).get("period3", np.nan),
            "home_period4": m.get("homeScore", {}).get("period4", np.nan),
            "home_period5": m.get("homeScore", {}).get("period5", np.nan),
            "away_period1": m.get("awayScore", {}).get("period1", np.nan),
            "away_period2": m.get("awayScore", {}).get("period2", np.nan),
            "away_period3": m.get("awayScore", {}).get("period3", np.nan),
            "away_period4": m.get("awayScore", {}).get("period4", np.nan),
            "away_period5": m.get("awayScore", {}).get("period5", np.nan),
            "startTime": m.get("startTimestamp", '')
            })

    output = pd.DataFrame(parsed_data)
    output['id'] = (output['tournament'] + output['league'] + output['round'] +
                       output['home_name'] + output['away_name'])
    return output

@st.cache_data
def fetch_odds_api(sport: str, league: str) -> DataFrame | tuple[DataFrame, str, str]:
    if not API_KEY:
        st.warning('Odds API key not found in .streamlit/secrets.toml')
        return pd.DataFrame()
    if 'Football' in sport:
        sport_key = 'americanfootball'
    elif 'Hockey' in sport:
        sport_key = 'icehockey'
    elif 'tennis' in sport:
        sport_key = sport
    else:
        sport_key = sport[2:].lower()

    if league == 'college-football':
        league_key = 'ncaaf'
    elif league == 'mens-college-basketball':
        league_key = 'ncaab'
    elif league == 'womens-college-basketball':
        league_key = 'wncaab'
    else:
        league_key = league

    if 'tennis' in sport:
        key = sport_key
    else:
        key = sport_key + '_' + league_key
    print(key)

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
                    if market['key'] != 'h2h':
                        continue  # only care about head-to-head odds

                    for outcome in market.get('outcomes', []):
                        team_name = outcome['name']
                        price = outcome['price']

                        if team_name == home_team:
                            col_name = f'{book_key}_home_price'
                        elif team_name == away_team:
                            col_name = f'{book_key}_away_price'
                        else:
                            # fallback in case of mismatch
                            col_name = f'{book_key}_{team_name}'

                        base[col_name] = price

            rows.append(base)

        return pd.DataFrame(rows)

    try:
        url = f'https://api.the-odds-api.com/v4/sports/{key}/odds'
        params = {
            'api_key': API_KEY,
            'regions': REGIONS,
            'markets': MARKETS,
            'oddsFormat': ODDS_FORMAT,
            'dateFormat': DATE_FORMAT,
        }
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        odds_json = r.json()

        df = flatten_odds(odds_json)
        away_prices = [col for col in df.columns if col[-10:] == 'away_price']
        if away_prices:
            for col in away_prices:
                df.loc[df[col] > 0, col + '_per'] = 100 / (df[col] + 100)
                df.loc[df[col] <= 0, col + '_per'] = (-df[col] / (-df[col] + 100))

            away_prices_per = [col + '_per' for col in away_prices]
            df['h2h_away_avg'] = df[away_prices_per].mean(axis=1)

        # Format start times and create index for merging
        def strip_accents(s):
            return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')

        df['away_team'] = df['away_team'].apply(lambda x: strip_accents(x))
        df['home_team'] = df['home_team'].apply(lambda x: strip_accents(x))
        df['commence_time_UTC'] = pd.to_datetime(df['commence_time'], errors='coerce', utc=True)
        df['commence_time_ET'] = df['commence_time_UTC'].dt.tz_convert('US/Eastern')
        if 'basketball' in league:
            df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                     'away_team',
                                                                     'home_team'), axis=1) +
                            df['commence_time_ET'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        elif 'tennis' in sport:
            df['away_team'] = df['away_team'].apply(normalize_name)
            df['home_team'] = df['home_team'].apply(normalize_name)
            df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                     'away_team',
                                                                     'home_team'), axis=1) +
                            df['commence_time_ET'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        else:
            df['index2'] = (df['away_team'] + df['home_team'] + df['commence_time_ET'].apply(
                lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        df.to_csv('odds_api_output_' + key + '.csv')

        # Format headers to note rate limit progress
        r_remain = float(r.headers['x-requests-remaining'])
        r_used = float(r.headers['x-requests-used'])

        return df, r_remain, r_used

    except requests.exceptions.HTTPError as e:
        # if r.status_code == 402:
        #     st.warning('Odds API limit reached')
        # else:
        #     st.error(f'Error fetching odds: {e}')
        odds_json = pd.DataFrame()
        r_remain = 0
        r_used = 500
        return odds_json, r_remain, r_used

    except Exception as e:
        # st.error(f'Unexpected error: {e}')
        odds_json = pd.DataFrame()
        r_remain = np.nan
        r_used = np.nan
        return odds_json, r_remain, r_used

@st.cache_data(ttl=LIVE_CACHE_TTL_SECONDS)
def fetch_espn_events(sport, league, mode):
    print(f"Fetching ESPN data for {sport} ({league}) — mode: {mode}")
    # Dates to gather data from
    today = datetime.now(ZoneInfo('US/Mountain'))
    if mode == 'Pre-Event':
        seven_days = today + timedelta(days=1)
        dates = pd.date_range(today, seven_days, freq='d').strftime('%Y%m%d')
    else:
        dates = [today.strftime('%Y%m%d')]

    sport_parse = sport[2:].lower()

    all_df = pd.DataFrame()
    for date in dates:
        if league == 'mens-college-basketball':
            url = f'https://site.api.espn.com/apis/site/v2/sports/{sport_parse}/{league}/scoreboard?dates={date}&groups=50'
        else:
            url = f'https://site.api.espn.com/apis/site/v2/sports/{sport_parse}/{league}/scoreboard?dates={date}'
        print(url)
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            events_json = r.json()
            # Grab league name
            league1 = events_json.get('leagues')[0].get('abbreviation')

            rows = []
            for event in events_json.get('events', []):
                comp = event.get('competitions', [None])[0]
                if not comp:
                    continue

                row = {
                    'id': event.get('id'),
                    'startDate': comp.get('startDate'),
                    'espn_broadcast': comp.get('broadcast'),
                    'Sport': sport,
                    'league': league1,
                    'stage': comp.get('type', {}).get('abbreviation'),
                    'status_description': comp.get('status', {}).get('type', {}).get('description'),
                    'status_shortDetail': comp.get('status', {}).get('type', {}).get('shortDetail', ""),
                    'period': comp.get('status', {}).get('period'),
                    'displayClock': comp.get('status', {}).get('displayClock'),
                    'headline': comp.get('notes', [{}])[0].get('headline').rsplit('- ', 1)[-1] if comp.get('notes') else None
                    }

                for competitor in comp.get('competitors', []):
                    home_away = competitor.get('homeAway')
                    team_name = competitor.get('team', {}).get('displayName')
                    team_abbrev = competitor.get('team', {}).get('abbreviation')
                    team_rank = competitor.get('curatedRank', {}).get('current')
                    score = competitor.get('score')

                    row[f'{home_away}_team_displayName'] = team_name
                    row[f'{home_away}_team_abbrev'] = team_abbrev
                    row[f'{home_away}_team_rank'] = team_rank
                    row[f'{home_away}_team_score'] = score

                    linescores = competitor.get('linescores', [])
                    for ls in linescores:
                        period = ls.get('period')
                        val = ls.get('value')
                        row[f'period{period}_{home_away}_score'] = val

                    rows.append(row)

            df = pd.DataFrame(rows)

            if league1 == 'MLB':
                df = df[df['stage'] != 'EXH']

        except Exception as e:
            st.write(f'Failed to fetch ESPN events: {e}')
            df = pd.DataFrame()

        all_df = pd.concat([all_df, df])

    return all_df

def process_espn_events(df, sport, league, run, run_odds=True):
    # Remove duplicates
    df = df.drop_duplicates(subset=['id'])

    if len(df) > 0:
        # Clean top-25 ranking data
        df['home_team_rank'] = df['home_team_rank'].replace(99, np.nan).astype(float)
        df['away_team_rank'] = df['away_team_rank'].replace(99, np.nan).astype(float)
        # df = df.rename(columns={'game_startTime': 'Start Time', 'game_finalMessage': 'Progress',
        #                         'game_home_score': 'Home Score', 'game_away_score': 'Away Score',
        #                         'game_startDate': 'Date', 'game_contestClock': 'Clock'})

        if 'college' in league:
            # Merge with NCAA mapping to have consistent team names
            ncaa = pd.read_csv('ncaa_map.csv')  # NCAA ranks and name mapping
            df = pd.merge(df, ncaa, how='left', left_on='away_team_abbrev', right_on='Team')
            df = pd.merge(df, ncaa, how='left', left_on='home_team_abbrev', right_on='Team',
                          suffixes=('_away', '_home'))
        if league == 'mlb':
            # Merge with MLB mapping to get ranks
            df = pd.merge(df, mlb_rank, how='left', left_on='away_team_abbrev', right_on='Abbrev')
            df = pd.merge(df, mlb_rank, how='left', left_on='home_team_abbrev', right_on='Abbrev',
                                     suffixes=('_away', '_home'))
        if league == 'wnba':
            # Merge with WNBA mapping to get ranks
            df = pd.merge(df, wnba_rank, how='left', left_on='away_team_abbrev', right_on='Abbrev')
            df = pd.merge(df, wnba_rank, how='left', left_on='home_team_abbrev', right_on='Abbrev',
                               suffixes=('_away', '_home'))
        if league == 'nfl':
            # Merge with NFL mapping to get ranks
            df = pd.merge(df, nfl_rank, how='left', left_on='away_team_abbrev', right_on='Abbrev')
            df = pd.merge(df, nfl_rank, how='left', left_on='home_team_abbrev', right_on='Abbrev',
                               suffixes=('_away', '_home'))
        if league == 'nhl':
            # Merge with NHL mapping to get ranks
            df = pd.merge(df, nhl_rank, how='left', left_on='away_team_abbrev', right_on='Abbrev')
            df = pd.merge(df, nhl_rank, how='left', left_on='home_team_abbrev', right_on='Abbrev',
                          suffixes=('_away', '_home'))
        if league == 'nba':
            # Merge with NBA mapping to get ranks
            df = pd.merge(df, nba_rank, how='left', left_on='away_team_abbrev', right_on='Abbrev')
            df = pd.merge(df, nba_rank, how='left', left_on='home_team_abbrev', right_on='Abbrev',
                          suffixes=('_away', '_home'))

        # Clean up team and game names - add rankings in brackets
        if 'college' in league:
            df['Away'] = df['Team (Full)_away']
            df['Home'] = df['Team (Full)_home']
        elif league == 'mlb':
            df['Away'] = df['Team2_away']
            df['Home'] = df['Team2_home']
        else:
            df['Away'] = df['Team_away']
            df['Home'] = df['Team_home']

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

        # Format score and game clock
        df['Away Score'] = df['away_team_score'].replace({'': np.nan})
        df['Home Score'] = df['home_team_score'].replace({'': np.nan})
        df['Total Score'] = df['Away Score'].astype('Int64') + df['Home Score'].astype('Int64')

        df.loc[df['away_team_rank'].notnull(), 'away_abbrev'] = \
            (df['away_team_abbrev'].astype(str) + ' [' + df['away_team_rank'].astype('Int64').astype(str) + ']')
        df.loc[df['away_team_rank'].isnull(), 'away_abbrev'] = df['away_team_abbrev']
        df.loc[df['home_team_rank'].notnull(), 'home_abbrev'] = \
            (df['home_team_abbrev'].astype(str) + ' [' + df['home_team_rank'].astype('Int64').astype(str) + ']')
        df.loc[df['home_team_rank'].isnull(), 'home_abbrev'] = df['home_team_abbrev']
        df['Score'] = (df['away_abbrev'] + ' ' + df['Away Score'].astype('Int64').astype(str) + '-' +
                       df['Home Score'].astype('Int64').astype(str) + ' ' + df['home_abbrev'])

        if (league == 'womens-college-volleyball') | (league == 'mlb'):
            df['Clock'] = ''
        else:
            df['Clock'] = df['displayClock']

        # Map game progress to excitement multipliers
        df['Progress'] = df['status_shortDetail']
        if sport[2:] == 'Baseball':
            df['game_per'] = df['period'].map(
                {1.0: 0.33, 2.0: 0.33, 3.0: 0.33, 4.0: 0.67, 5.0: 0.67, 6.0: 0.67, 7.0: 1,
                 8.0: 1, 9.0: 1, 10.0: 1.33, 11.0: 1.33, 12.0: 1.33, 13.0: 1.5,
                 14.0: 1.5, 15.0: 1.5, 16.0: 1.67, 17.0: 1.67, 18.0: 1.67, 19.0: 1.8,
                 20.0: 1.8, 21.0: 1.8, 22.0: 1.9, 23.0: 1.9, 24.0: 1.9, 25.0: 2,
                 26.0: 2, 27.0: 2})
        elif sport[2:] == 'Volleyball':
            df['game_per'] = df['period'].map({1: 0.33, 2: 0.5, 3: 0.75, 4: 1, 5: 1.25})
        elif sport[2:] == 'Hockey':
            df['game_per'] = df['period'].map({1: 0.33, 2: 0.67, 3: 1, 4: 1.33, 5: 1.5, 6: 1.75, 7: 1.88, 8: 2})
        elif league == 'mens-college-basketball':
            df['game_per'] = df['period'].map({1: 0.5, 2: 1, 3: 1.25, 4: 1.5, 5: 1.75, 6: 2, 7: 2, 8: 2})
        else:
            df['game_per'] = df['period'].map({
                1: 0.25, 2: 0.5, 3: 0.75, 4: 1, 5: 1.25, 6: 1.5,
                7: 1.75, 8: 2, 9: 2, 10: 2, 11: 2.25, 12: 2.25, 13: 2.5, 14: 2.5})

        # Merge with multipliers data
        df.loc[~df['headline'].isna(), 'league_stage'] = df['league'] + '_' + df['headline']
        df.loc[df['headline'].isna(), 'league_stage'] = df['league'] + '_' + df['stage']
        df['Stage'] = df['headline']
        df = pd.merge(df, mults[['league_stage', 'mult']], how='left', on='league_stage')

        # Create indices to merge broadcast and odds data
        if league == 'mlb':
            df['index'] = (df['Team2_away'] + df['Team2_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            df['index2'] = (df['Team_away'] + df['Team_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        elif 'college' in league:
            df['index'] = (df['Team (Full)_away'] + df['Team (Full)_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            if 'basketball' in league:
                df['index2'] = (df.apply(lambda row: sort_specific_teams(row,
                                                                        'Team (Odds API BB)_away',
                                                                        'Team (Odds API BB)_home'), axis=1) +
                                df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
                    # (df['Team (Odds API BB)_away'] + df['Team (Odds API BB)_home'] +
                    #             df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            else:
                df['index2'] = (df['Team (Odds API)_away'] + df['Team (Odds API)_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        elif league == 'nhl':
            df['index'] = (df['Team_away'] + df['Team_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            df['index2'] = (df['Team (Odds API)_away'] + df['Team (Odds API)_home'] +
                            df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        elif league == 'nba':
            df['index'] = (df['Team (Odds API)_away'] + df['Team (Odds API)_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            df['index2'] = df['index']
        else:
            df['index'] = (df['Team_away'] + df['Team_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            df['index2'] = (df['Team_away'] + df['Team_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))

        if league == 'womens-college-volleyball':
            # Merge with Massey VB ranking data
            df = pd.merge(df, vb_ranks, how='left', left_on='Team (Massey VB)_away', right_on='Team')
            df = pd.merge(df, vb_ranks, how='left', left_on='Team (Massey VB)_home', right_on='Team',
                          suffixes=('_away2', '_home2'))

            # Merge with rank contribution data
            df = pd.merge(df, contrib, how='left', left_on='Rank_away2', right_on='Rank')
            df = pd.merge(df, contrib, how='left', left_on='Rank_home2', right_on='Rank', suffixes=('_away3', '_home3'))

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

            # Calculate excitement ranking
            df['Contribution_home3'] = df['Contribution_home3'] / 100.0
            df['Contribution_away3'] = df['Contribution_away3'] / 100.0
            df['rank_contrib_total'] = df['Contribution_home3'] + df['Contribution_away3']
            df['rank_contrib_diff'] = 1 - abs(df['Contribution_home3'] - df['Contribution_away3'])
            df['bonus'] = df['like_dislike_vb_home'] + df['like_dislike_vb_away']

            if run == 'Pre-Event':
                df['Total'] = (df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) * 0.6 / 1.5

            # Filter - only include matchups involving at least one Top 25 team or PSU
            df = df.loc[(df['home_team_rank'] <= 25) | (df['away_team_rank'] <= 25) |
                        (df['home_team_abbrev'] == 'PSU') | (df['away_team_abbrev'] == 'PSU')]

            rem = np.nan
            use = np.nan

            if run == 'Live':
                # Dynamic contributions to excitement rank - needed for live calculation
                df['score_mult'] = 0
                df['away_win_prob'] = 1 - df['home_win_prob']
                df['per_diff_live'] = abs(df['home_win_prob'] - df['away_win_prob'])
                df.loc[df['Rank_away2'] > df['Rank_home2'], 'upset'] = df['away_win_prob']
                df.loc[df['Rank_away2'] < df['Rank_home2'], 'upset'] = df['home_win_prob']
                df['Live'] = (df['mult'] *
                              (df['rank_contrib_total'] * df['rank_contrib_diff'] + df['game_per'] *
                               (1 - df['rank_contrib_total'] * df['rank_contrib_diff']) +
                               df['bonus'] + df['score_mult']) *
                              ((1 - df['per_diff_live']) * df['game_per']) *
                              ((1 + (df['upset'] - 0.5)) * df['game_per']))

        else:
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

            if run_odds is True:
                # Pull odds data (from Odds API) and merge
                odds, rem, use = fetch_odds_api(sport=sport, league=lgs[i])
                if not odds.empty:
                    df = pd.merge(df, odds, how='left', on='index2')
                    df['time_diff'] = (df['commence_time_ET'] - df['startDate_ET']).abs()
                    df = df.sort_values('time_diff').groupby('index2').first().reset_index()
            else:
                df = df.copy()
                df['h2h_home_avg'] = np.nan
                df['h2h_away_avg'] = np.nan
                df['h2h_diff'] = np.nan
                rem = np.nan
                use = np.nan

            # if 'college' in league:
            #     df = pd.merge(df, odds, how='left', left_on='Team (Odds API)_away', right_on='away_team')
            # else:
            #     df = pd.merge(df, odds, how='left', left_on='Team_away', right_on='away_team')
            if run == 'Pre-Event':
                if 'h2h_away_avg' in df.columns:
                    df = df.rename(columns={'h2h_away_avg': 'away_odds_pre'})
                    df['home_odds_pre'] = 1 - df['away_odds_pre']
                else:
                    df['away_odds_pre'] = np.nan
                    df['home_odds_pre'] = np.nan

            else: # Live
                if 'h2h_away_avg' in df.columns:
                    df = df.rename(columns={'h2h_away_avg': 'away_odds_live'})
                    df['home_odds_live'] = 1 - df['away_odds_live']

            # Static contributions to rank - calculate pre-event
            df['Contribution_home2'] = df['Contribution_home2'] / 100.0
            df['Contribution_away2'] = df['Contribution_away2'] / 100.0
            df['rank_contrib_total'] = df['Contribution_home2'] + df['Contribution_away2']
            df['rank_contrib_diff'] = 1 - abs(df['Contribution_home2'] - df['Contribution_away2'])

            if league == 'college-football':
                df['bonus'] = df['like_dislike_fb_home'] + df['like_dislike_fb_away']
            elif league == 'mens-college-basketball':
                df['bonus'] = df['like_dislike_mbb_home'] + df['like_dislike_mbb_away']
            elif league == 'womens-college-basketball':
                df['bonus'] = df['like_dislike_wbb_home'] + df['like_dislike_wbb_away']
            else:
                df['bonus'] = df['Bonus_home'] + df['Bonus_away']


            if run == 'Pre-Event':
                # Dynamic contributions to excitement rank - calculated pre-event
                df['per_diff_pre'] = abs(df['home_odds_pre'] - df['away_odds_pre'])
                df['Total'] = ((df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) / 1.5 *
                               (1 - df['per_diff_pre']))

            if run == 'Live':
                # Calculate total game score component of excitement index
                if league == 'college-football':
                    df['score_mult'] = df['Total Score'] / 50
                else:
                    df['score_mult'] = 0

                if 'away_odds_live' in df.columns:
                    # Dynamic contributions to excitement rank - needed for live calculation
                    df['per_diff_live'] = abs(df['home_odds_live'] - df['away_odds_live'])
                    df.loc[df['home_odds_pre'] > 0.5, 'upset'] = df['away_odds_live']
                    df.loc[df['home_odds_pre'] <= 0.5, 'upset'] = df['home_odds_live']
                    df['per_diff_pre'] = abs(df['home_odds_pre'] - df['away_odds_pre'])

                    df['pre'] = ((df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) *
                                 (1 - df['per_diff_pre']))
                    df['lve'] = ((df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) *
                                 (1 - df['per_diff_live']) * (1 + df['upset']))
                    df['Live'] = ((1 - df['game_per']) * df['pre']) + (df['game_per'] * df['lve']) + df['score_mult']

                    # df['Live'] = (df['mult'] *
                    #               (df['rank_contrib_total'] * df['rank_contrib_diff'] +
                    #                df['game_per'] * (1 - df['rank_contrib_total'] * df['rank_contrib_diff']) +
                    #                df['bonus'] +
                    #                df['score_mult']
                    #                ) *
                    #               (1 - df['per_diff_live']) * (1 + (df['upset'] - 0.5)))
                else:
                    df['Live'] = 0

        if len(df) > 0:
            if league == 'womens-college-volleyball':
                tv_league = 'CVB'
            elif league == 'college-football':
                tv_league = 'CFB'
            elif league == 'mens-college-basketball':
                tv_league = 'MCBB'
            elif league == 'womens-college-basketball':
                tv_league = 'WCBB'
            else:
                tv_league = df['league'][0]

        else:
            tv_league = ''

        df['Broadcast'] = None
        # Merge with TV data to pull in broadcast data
        tv_data_sport = tv_data.loc[tv_data['league'] == tv_league]
        tv_data_sport['sm_time'] = pd.to_datetime(tv_data_sport['sm_time'], errors='coerce')
        bcols = [col for col in tv_data_sport if col.startswith('broadcaster')]
        if len(tv_data_sport) > 0:
            df = pd.merge(df, tv_data_sport[bcols + ['index', 'sm_time']], how='left', on='index')
            df['time_diff2'] = (df['sm_time'] - df['startDate_ET']).abs()
            df = df.sort_values('time_diff2').groupby('index').first().reset_index()
            df['Broadcast'] = df['broadcaster_1']

        df.loc[(df['Broadcast'].isnull()) & ~(df['espn_broadcast'].isnull()), 'Broadcast'] = df['espn_broadcast']

        df['League'] = df['league']
        # df['Stage'] = np.nan


        # Sort and simplify output for display
        if run == 'Pre-Event':
            # Output - for use in live data plotting
            # df.to_csv(league + '_pre.csv')
            show_cols = ['Sport', 'League', 'Stage', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Total']
        else:
            df['Home Win Pre %'] = df['home_odds_pre']
            df['Home Win %'] = df['home_odds_live']

            show_cols = ['Sport', 'League', 'Stage', 'Game', 'Broadcast', 'Score', 'Progress', 'Total', 'Live',
                         'Start Time (MT)', 'Home Win %', 'Home Win Pre %', 'game_per', 'upset', 'pre', 'lve', 'mult']

        df = df[show_cols]

    else:
        df = pd.DataFrame()
        rem = np.nan
        use = np.nan

    return df, rem, use

def process_tennis_matches(results, run, run_odds=True):
    # Remove duplicates
    results = results.drop_duplicates(subset=['id'])

    if len(results) > 0:
        # Filter output
        results = results[(results['league'] == 'ATP') | (results['league'] == 'WTA')]
        results = results[~results['tournament'].str.contains('Doubles')]
        results = results[~results['round'].str.contains('Qualif')]
        results = results[results['status'] != 'Canceled']
        results['home_name'] = results['home_name'].apply(remove_diacritics)
        results['away_name'] = results['away_name'].apply(remove_diacritics)

        # Format start times
        results['startTime_utc'] = pd.to_datetime(results['startTime'], unit='s', utc=True)
        results['startDate_ET'] = results['startTime_utc'].dt.tz_convert('US/Eastern')
        results['Start Time (MT)'] = results['startTime_utc'].dt.tz_convert('US/Mountain')
        results['Date'] = results['startDate_ET'].dt.date

        # Merge with ATP / WTA rankings data
        results['away_name_merge'] = results['away_name'].apply(normalize_name)
        results['away_name_key'] = results['away_name'].apply(name_key)
        results['home_name_merge'] = results['home_name'].apply(normalize_name)
        results['home_name_key'] = results['home_name'].apply(name_key)
        atp_rank['Player'] = atp_rank['Player'].apply(normalize_name)
        atp_rank['Player_key'] = atp_rank['Player'].apply(name_key)
        results_atp = results[results['league'] == 'ATP']

        # First pass - merge on normalized names
        results_atp = pd.merge(results_atp, atp_rank[['Rank', 'Player']], how='left',
                               left_on='away_name_merge', right_on='Player')
        results_atp = pd.merge(results_atp, atp_rank[['Rank', 'Player']], how='left',
                               left_on='home_name_merge', right_on='Player', suffixes=('_away', '_home'))

        # Pull unmatched entries and perform second pass merge (on name key)
        matched = results_atp[(~results_atp['Rank_away'].isna()) & (~results_atp['Rank_home'].isna())]
        unmatched = results_atp[(results_atp['Rank_away'].isna()) | (results_atp['Rank_home'].isna())].copy()
        unmatched = unmatched.drop(columns=['Rank_away', 'Rank_home', 'Player_away', 'Player_home'])
        unmatched = pd.merge(unmatched, atp_rank[['Rank', 'Player', 'Player_key']], how='left',
                                      left_on='away_name_key', right_on='Player_key')
        unmatched = pd.merge(unmatched, atp_rank[['Rank', 'Player', 'Player_key']], how='left',
                                      left_on='home_name_key', right_on='Player_key', suffixes=('_away', '_home'))

        results_atp = pd.concat([matched, unmatched])

        # Same for WTA data
        results_wta = results[results['league'] == 'WTA']
        wta_rank['Player'] = wta_rank['Player'].apply(normalize_name)
        wta_rank['Player_key'] = wta_rank['Player'].apply(name_key)

        # First pass - merge on normalized names
        results_wta = pd.merge(results_wta, wta_rank[['Rank', 'Player']], how='left', left_on='away_name_merge', right_on='Player')
        results_wta = pd.merge(results_wta, wta_rank[['Rank', 'Player']], how='left', left_on='home_name_merge', right_on='Player',
                      suffixes=('_away', '_home'))

        # Second pass - pull unmatched entries and merge on name key
        matched = results_wta[(~results_wta['Rank_away'].isna()) & (~results_wta['Rank_home'].isna())]
        unmatched = results_wta[(results_wta['Rank_away'].isna()) | (results_wta['Rank_home'].isna())].copy()
        unmatched = unmatched.drop(columns=['Rank_away', 'Rank_home', 'Player_away', 'Player_home'])
        unmatched = pd.merge(unmatched, wta_rank[['Rank', 'Player', 'Player_key']], how='left',
                                      left_on='away_name_key', right_on='Player_key')
        unmatched = pd.merge(unmatched, wta_rank[['Rank', 'Player', 'Player_key']], how='left',
                                      left_on='home_name_key', right_on='Player_key', suffixes=('_away', '_home'))

        results_wta = pd.concat([matched, unmatched])

        # Merge ATP and WTA data together
        results = pd.concat([results_atp, results_wta])

        # Merge with mults data
        results['league_level_stage'] = results['league'] + results['points'].astype('str') + '_' + results['round']
        results = pd.merge(results, tennis_mults, how='left', on='league_level_stage')

        # Clean up player / match names
        results.loc[results['Rank_away'].notnull(), 'Away'] = \
            (results['away_name'].astype(str) + ' [' + results['Rank_away'].astype('Int64').astype(str) + ']')
        results.loc[results['Rank_away'].isnull(), 'Away'] = results['away_name'].astype(str)
        results.loc[results['Rank_home'].notnull(), 'Home'] = \
            (results['home_name'].astype(str) + ' [' + results['Rank_home'].astype('Int64').astype(str) + ']')
        results.loc[results['Rank_home'].isnull(), 'Home'] = results['home_name'].astype(str)
        results['Game'] = results['Away'] + ' vs ' + results['Home']

        # Format score and game clock
        results['current_set'] = results['home_sets'].astype('Int64') + results['away_sets'].astype('Int64') + 1
        results.loc[results['status'] != 'Ended', 'Clock'] = 'Set ' + results['current_set'].astype('str')
        results.loc[results['status'] == 'Ended', 'Clock'] = 'Final'

        def build_set_summary_tennis(row, max_sets=5):
            sets = []
            for p in range(1, max_sets + 1):
                a_col, h_col = f"away_period{p}", f"home_period{p}"
                if (
                        a_col in row and h_col in row
                        and pd.notna(row[a_col]) and pd.notna(row[h_col])
                ):
                    sets.append(f"{int(row[a_col])}-{int(row[h_col])}")
            return " ".join(sets) if sets else ""


        results.loc[results['Rank_away'].notnull(), 'away_lastname'] = \
            (results['away_name'].apply(last_name) + ' [' + results['Rank_away'].astype('Int64').astype(str) + ']')
        results.loc[results['Rank_away'].isnull(), 'away_lastname'] = results['away_name'].apply(last_name)
        results.loc[results['Rank_home'].notnull(), 'home_lastname'] = \
            (results['home_name'].apply(last_name) + ' [' + results['Rank_home'].astype('Int64').astype(str) + ']')
        results.loc[results['Rank_home'].isnull(), 'home_lastname'] = results['home_name'].apply(last_name)
        results['Score'] = (results['away_lastname'] + ' ' + results['away_sets'].astype('Int64').astype(str) + '-'
                            + results['home_sets'].astype('Int64').astype(str) + ' ' + results['home_lastname'])
        results['set_summary'] = results.apply(build_set_summary_tennis, axis=1)
        results['Score'] = results['Score'] + ' (' + results['set_summary'] + ')'

        # Map game progress to excitement multipliers
        results['Progress'] = results['status']
        results.loc[(results['points'] > 1000) & (results['league'] == 'ATP'), 'game_per'] = (
            results['current_set'].map({1.0: 0.33, 2.0: 0.5, 3.0: 1.0, 4.0: 1.25, 5.0: 1.5}))
        results.loc[~((results['points'] > 1000) & (results['league'] == 'ATP')), 'game_per'] = (
            results['current_set'].map({1.0: 0.5, 2.0: 1, 3.0: 1.5}))

        # Map to broadcasters
        results.loc[(results['tournament'] == 'Australian Open') |
                    (results['tournament'] == 'Wimbledon') |
                    (results['tournament'] == 'US Open'), 'Broadcast'] = 'ESPN/ESPN+'
        results.loc[results['tournament'] == 'French Open', 'Broadcast'] = 'TNT/TBS/truTV/HBO Max'
        results.loc[results['points'] < 2000, 'Broadcast'] = 'Tennis Channel/TC2/TC+'

        # Merge with rank contributions data
        results = pd.merge(results, contrib, how='left', left_on='Rank_away', right_on='Rank')
        results = pd.merge(results, contrib, how='left', left_on='Rank_home', right_on='Rank',
                      suffixes=('_away2', '_home2'))

        # Create index for merging odds data
        results['index2'] = (results.apply(lambda row: sort_specific_teams(row,
                                                                 'away_name_merge',
                                                                 'home_name_merge'), axis=1) +
                        results['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))

        if run_odds is True:
            # Pull odds data (from Odds API) and merge
            results_atp = results[results['league'] == 'ATP']
            results_wta = results[results['league'] == 'WTA']
            # ATP odds
            odds, rem, use = fetch_odds_api(sport='tennis_atp_miami_open', league='')
            if not odds.empty:
                results_atp = pd.merge(results_atp, odds, how='left', on='index2')
                # results['time_diff'] = (results['commence_time_ET'] - results['startDate_ET']).abs()
                # results = results.sort_values('time_diff').groupby('index2').first().reset_index()

            # WTA odds
            odds, rem, use = fetch_odds_api(sport='tennis_wta_miami_open', league='')
            if not odds.empty:
                results_wta = pd.merge(results_wta, odds, how='left', on='index2')

            results = pd.concat([results_atp, results_wta])
            results = results.reset_index()

        else:
            results = results.copy()
            results['h2h_home_avg'] = np.nan
            results['h2h_away_avg'] = np.nan
            results['h2h_diff'] = np.nan
            rem = np.nan
            use = np.nan

        if run == 'Pre-Event':
            if 'h2h_away_avg' in results.columns:
                results = results.rename(columns={'h2h_away_avg': 'away_odds_pre'})
                results['home_odds_pre'] = 1 - results['away_odds_pre']
            else:
                results['away_odds_pre'] = np.nan
                results['home_odds_pre'] = np.nan

        else:  # Live
            if 'h2h_away_avg' in results.columns:
                results = results.rename(columns={'h2h_away_avg': 'away_odds_live'})
                results['home_odds_live'] = 1 - results['away_odds_live']

        # Static contributions to rank - calculate pre-event
        results['Contribution_home2'] = results['Contribution_home2'] / 100.0
        results['Contribution_away2'] = results['Contribution_away2'] / 100.0
        results['rank_contrib_total'] = results['Contribution_home2'] + results['Contribution_away2']
        results['rank_contrib_diff'] = 1 - abs(results['Contribution_home2'] - results['Contribution_away2'])

        # Establish player bonuses
        bonus_map = {'carlos alcaraz': 1.5, 'coco gauff': 1.5, 'novak djokovic': 1.25, 'naomi osaka': 1.25,
                     'frances tiafoe': 0.75, 'alexandra eala': 1, 'ben shelton': 1, 'jasmine paolini': 0.75,
                     'joao fonseca': 0.75, 'taylor fritz': 0.5, 'jessica pegula': 0.5, 'danielle collins': 0.5,
                     'madison keys': 0.5, 'taylor townsend': 0.5, 'learner tien': 0.5, 'karolina muchova': 0.25,
                     'elina svitolina': 0.25, 'victoria azarenka': -0.25, 'aryna sabalenka': -0.25, 'jannik sinner': -0.25,
                     'andrey rublev': -0.8}
        results['bonus_home'] = results['home_name_merge'].map(bonus_map)
        results['bonus_away'] = results['away_name_merge'].map(bonus_map)
        results['bonus_home'] = results['bonus_home'].fillna(0)
        results['bonus_away'] = results['bonus_away'].fillna(0)
        results['bonus'] = results['bonus_home'] + results['bonus_away']

        if run == 'Pre-Event':
            # Dynamic contributions to excitement rank - calculated pre-event
            results['per_diff_pre'] = abs(results['home_odds_pre'] - results['away_odds_pre'])
            results['Total'] = ((results['Mult'] * results['rank_contrib_total'] * results['rank_contrib_diff'] +
                                 results['bonus']) / 1.5 *
                           (1 - results['per_diff_pre']))

        if run == 'Live':
            # Calculate total game score component of excitement index
            results['score_mult'] = 0
            if 'away_odds_live' in results.columns:
                # Dynamic contributions to excitement rank - needed for live calculation
                results['per_diff_live'] = abs(results['home_odds_live'] - results['away_odds_live'])
                results.loc[results['home_odds_pre'] > 0.5, 'upset'] = results['away_odds_live']
                results.loc[results['home_odds_pre'] <= 0.5, 'upset'] = results['home_odds_live']
                results['Live'] = (results['Mult'] *
                              (results['rank_contrib_total'] * results['rank_contrib_diff'] +
                               results['game_per'] * (1 - results['rank_contrib_total'] * results['rank_contrib_diff']) +
                               results['bonus'] +
                               results['score_mult']
                               ) *
                              (1 - results['per_diff_live']) * (1 + (results['upset'] - 0.5)))
            else:
                results['Live'] = 0

        # Sort and simplify output for display
        results['Sport'] = '🎾 Tennis'
        results['League'] = results['league']
        results['Stage'] = results['tournament'] + ' : ' + results['round']
        if run == 'Pre-Event':
            # Output - for use in live data plotting
            # results.to_csv('tennis_pre.csv')
            show_cols = ['Sport', 'League', 'Stage', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Total']
        else:
            show_cols = ['Sport', 'League', 'Stage', 'Game', 'Broadcast', 'Score', 'Progress', 'Total', 'Live',
                         'Start Time (MT)']

        results = results[show_cols]

    else:
        results = pd.DataFrame()
        rem = np.nan
        use = np.nan

    return results, rem, use

#======================================================================================================================#
#  🏐 NCAA VOLLEYBALL DATA PARSING
#======================================================================================================================#
if 'filter_nonnational' not in st.session_state:
    st.session_state['filter_nonnational'] = False
if 'filter_unavailable' not in st.session_state:
    st.session_state['filter_unavailable'] = False

col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
with col1:
    mode = st.radio('Mode', ['Pre-Event', 'Live'])
with col2:
    filter_unavailable = st.checkbox('🚫 Show Only Accessible Games', value=st.session_state.get('filter_unavailable'))
    st.session_state['filter_unavailable'] = filter_unavailable

    filter_nonnational = st.checkbox('🎥 Show Only National Games', value=st.session_state.get('filter_nonnational'))
    st.session_state['filter_nonnational'] = filter_nonnational
with col3:
    if st.button('🔄 Refresh Game Data'):
        fetch_espn_events.clear()
        st.rerun()

# mode = 'Live'
# mode = 'Pre-Event'
if mode == 'Pre-Event':
    # Add a specific button to clear the daily cache if you NEED to update it
    force_refresh_pre = st.button("Force Refresh Pre-Event")

    # Pull and process today's events from ESPN API and Odds API
    all_df = pd.DataFrame()
    remaining = []
    used = []
    for i, sport in enumerate(sports):
        print(sport)
        cache_path = get_cache_path(lgs[i])
        baseline_path = f'{lgs[i]}_pre.csv'

        # Attempt safe load
        sp_df = None if force_refresh_pre else safe_load_cache(cache_path)

        if sp_df is not None:
            if not os.path.exists(baseline_path):
                sp_df.to_csv(baseline_path, index=False)
        else:
            # Only fetch if file is missing or user forced a refresh
            raw_df = fetch_espn_events(sport=sport, league=lgs[i], mode=mode)
            sp_df, rem_sp, used_sp = process_espn_events(raw_df, sport=sport, league=lgs[i], run=mode)
            remaining.append(rem_sp)
            used.append(used_sp)

            if not sp_df.empty:
                # Save to both the dated cache and the active baseline file
                sp_df.to_csv(cache_path, index=False)
                sp_df.to_csv(baseline_path, index=False)
            else:
                st.warning(f'No games found for {lgs[i]} today')

        all_df = pd.concat([all_df, sp_df])

    tennis_cache = get_cache_path('tennis')
    tennis_baseline = 'tennis_pre.csv'
    tennis_results = None if force_refresh_pre else safe_load_cache(tennis_cache)

    if tennis_results is None:
        tennis_df = fetch_tennis_matches()
        tennis_results, tennis_rem, tennis_use = process_tennis_matches(tennis_df, run=mode)
        remaining.append(tennis_rem)
        used.append(tennis_use)
        if not tennis_results.empty:
            # Save the daily baseline
            tennis_results.to_csv(tennis_cache, index=False)
            tennis_results.to_csv(tennis_baseline, index=False)

    all_df = pd.concat([all_df, tennis_results])

    # Sort by pre-event ranking
    all_df = all_df.sort_values('Total', ascending=False)

    # Only include today's games
    today = datetime.now(ZoneInfo('US/Mountain')).date()
    all_df = all_df.loc[all_df['Date'] == today]

    # Set colormap
    colors = ['dimgray', 'darkgreen']
    gra_gre = LinearSegmentedColormap.from_list("GrayToGreen", colors)

    st.set_page_config(page_title='Unified Sports Dashboard', layout='wide')
    st.title('Unified Sports — Pre-Event & Live Dashboard')

    if st.session_state['filter_unavailable']:
        all_df = all_df[(~all_df["Broadcast"].isin(non_access_networks)) &
                        (~all_df['Broadcast'].isna()) &
                        (all_df['Broadcast'] != '')]

    if st.session_state['filter_nonnational']:
        all_df = all_df[(~all_df["Broadcast"].isin(non_nat_networks)) &
                        (~all_df['Broadcast'].isna()) &
                        (all_df['Broadcast'] != '')]

    styled = all_df.reset_index(drop=True).style.background_gradient(subset=['Total'], cmap=gra_gre, vmin=0, vmax=10)
    st.dataframe(styled, width='stretch',
                 column_config={'Start Time (MT)': st.column_config.DatetimeColumn("Start Time (MT)",
                                                                                   format='h:mm a',
                                                                                   timezone='US/Mountain'),
                                'Total': st.column_config.NumberColumn('Total', format='%.2f')})

    # Check the usage quota
    remaining = [x for x in remaining if not np.isnan(x)]
    used = [x for x in used if not np.isnan(x)]
    if len(remaining) > 0:
        st.write('Remaining requests', str(min(remaining)))
    if len(used) > 0:
        st.write('Used requests', str(max(used)))

if mode == 'Live':
    # Pull and process pre-event data and update with updated event and odds data
    all_df = pd.DataFrame()
    remaining = []
    used = []
    live_sports = []
    live_lgs = []

    for i, sport in enumerate(sports):
        print(sport)
        baseline_path = lgs[i] + '_pre.csv'
        pre_df = safe_load_cache(baseline_path)

        if pre_df is not None:
            # Verify the file is actually from today
            file_time = datetime.fromtimestamp(os.path.getmtime(baseline_path)).date()
            today = datetime.now().date()

            if file_time == today:
                pre_df = pd.read_csv(baseline_path)
                if 'id_x' in pre_df.columns:
                    pre_df = pre_df.rename(columns={'id_x': 'id'})
                pre_df['id'] = pre_df['id'].astype(str)

                mountain = pytz.timezone('US/Mountain')
                pre_df['Date'] = pd.to_datetime(pre_df['startDate_UTC'], utc=True).dt.tz_convert(mountain).dt.date
                today_mountain = datetime.now(mountain).date()
                pre_df_date = pre_df.loc[pre_df['Date'] == today_mountain]

                if len(pre_df_date) > 0:
                    sp_df = fetch_espn_events(sport=sport, league=lgs[i], mode=mode)
                    # newly_final_espn = detect_new_final_games(sp_df, ESPN_SNAPSHOT_FILE, 'status_shortDetail')
                    # update_finalized_log(newly_final_espn, ESPN_FINALIZED_FILE)
                    # sp_df = merge_finalized_times(sp_df, ESPN_FINALIZED_FILE)

                    if 'status_shortDetail' in sp_df.columns:
                        sp_df_live = sp_df.loc[(~sp_df['status_description'].str.contains('final', case=False, na=False)) &
                                               (~sp_df['status_description'].str.contains('scheduled', case=False,
                                                                                          na=False)) &
                                               (~sp_df['status_description'].str.contains('EDT', case=False, na=False))]
                    else:
                        print(f'Missing status_shortDetail for {sport}, skipping filter')
                        sp_df_live = sp_df

                    # Determine if we should attempt to pull odds
                    # 1. Must have a live game today (len(sp_df_live) > 0)
                    # 2. Must not be Volleyball
                    should_run_odds = len(sp_df_live) > 0 and lgs[i] != 'womens-college-volleyball'

                    if should_run_odds:
                        live_sports.append(sport)
                        live_lgs.append(lgs[i])

                    # Setup base data for merge
                    if lgs[i] == 'womens-college-volleyball':
                        merge_cols = ['id', 'Total']
                    else:
                        merge_cols = ['id', 'home_odds_pre', 'away_odds_pre', 'Total']

                    live_df = pd.merge(sp_df, pre_df_date[merge_cols], on='id', suffixes=(None, '_pre'))

                    # Call processing function, setting run_odds based on whether the sport has live games
                    # Only call Odds API if 'should_run_odds' is True
                    live_sp_df, rem_sp, used_sp = process_espn_events(
                        live_df,
                        sport=sport,
                        league=lgs[i],
                        run=mode,
                        run_odds=should_run_odds  # <--- Crucial to limit API calls during auto-refresh
                    )

                    all_df = pd.concat([all_df, live_sp_df])

                    # Only record usage if odds were actually requested
                    if should_run_odds:
                        remaining.append(rem_sp)
                        used.append(used_sp)
                    else:
                        remaining.append(np.nan)
                        used.append(np.nan)

            else:
                st.warning(f'Baseline for {lgs[i]} is outdated. Run pre-event tab to update.')
        else:
            st.error(f'Missing baseline for {lgs[i]}. Run pre-event tab to create.')


    tennis_pre = 'tennis_pre.csv'
    if os.path.exists(tennis_pre) and os.path.getsize(tennis_pre) > 0:
        # Verify the file is actually from today
        file_time = datetime.fromtimestamp(os.path.getmtime(tennis_pre)).date()
        today = datetime.now().date()

        if file_time == today:
            pre_df = pd.read_csv(tennis_pre)
            if ('id' in tennis_pre.columns) & ('id_y' in tennis_pre.columns):
                tennis_pre = tennis_pre.drop('id', axis=1)
            if 'id_x' in tennis_pre.columns:
                tennis_pre = tennis_pre.rename(columns={'id_x': 'id'})
            tennis_pre['id'] = tennis_pre['id'].astype(str)

            mountain = pytz.timezone('US/Mountain')
            tennis_pre['Date'] = pd.to_datetime(tennis_pre['startTime_utc'], utc=True).dt.tz_convert(mountain).dt.date
            today_mountain = datetime.now(mountain).date()
            tpre_df_date = tennis_pre.loc[tennis_pre['Date'] == today_mountain]

            if len(tpre_df_date) > 0:
                tennis_df = fetch_tennis_matches()
                # newly_final_tennis = detect_new_final_games(tennis_df, TENNIS_SNAPSHOT_FILE, 'status')
                # update_finalized_log(newly_final_tennis, TENNIS_FINALIZED_FILE)
                # tennis_df = merge_finalized_times(tennis_df, TENNIS_FINALIZED_FILE)

                tennis_live = tennis_df[(tennis_df['status'] != 'Ended') & (tennis_df['status'] != 'Not started') &
                                        (tennis_df['status'] != 'Retired')]

                # Determine if we should attempt to pull odds
                # 1. Must have a live game today (len(sp_df_live) > 0)
                # 2. Must not be Volleyball
                merge_cols = ['id', 'home_odds_pre', 'away_odds_pre', 'Total']
                should_run_tennis_odds = len(tennis_live) > 0

                if should_run_tennis_odds:
                    live_sports.append(['🎾 Tennis', '🎾 Tennis'])
                    live_lgs.append(['atp', 'wta'])

                tennis_live = pd.merge(tennis_df, tpre_df_date[merge_cols], on='id', suffixes=(None, '_pre'))

                # Call processing function, setting run_odds based on whether the sport has live games
                # Only call Odds API if 'should_run_odds' is True
                live_tennis_df, rem_tennis, used_tennis = process_tennis_matches(
                    tennis_live,
                    run=mode,
                    run_odds=should_run_tennis_odds  # <--- Crucial to limit API calls during auto-refresh
                )

                all_df = pd.concat([all_df, live_tennis_df])

                # Only record usage if odds were actually requested
                if should_run_tennis_odds:
                    remaining.append(rem_tennis)
                    used.append(used_tennis)
                else:
                    remaining.append(np.nan)
                    used.append(np.nan)

        else:
            st.warning(f'Baseline for tennis is outdated. Run pre-event to update.')

    # ---------------------------
    # Refresh Live Odds Control
    # ---------------------------
    # Determine the set of sports that are live and use odds (i.e., not Volleyball)
    live_sports_odds = [s for s, lg in zip(sports, lgs) if (s != '🏐 Volleyball') and (lg in live_lgs)]


    with col3:
        # --- Logic to find accessible live leagues ---
        # 1. Start with the current live games DataFrame that has all necessary columns
        #    (all_df includes both live and recently finished games)
        # 2. Filter it down to only non-Volleyball and non-final games
        df_for_refresh_check = all_df.loc[
            (all_df['Sport'] != '🏐 Volleyball') &
            (~all_df['Progress'].str.contains('final', case=False, na=False))
            ].copy()

        # 3. Apply the accessibility filters *if they are active*
        if st.session_state['filter_unavailable']:
            df_for_refresh_check = df_for_refresh_check[
                (~df_for_refresh_check["Broadcast"].isin(non_access_networks)) &
                (~df_for_refresh_check['Broadcast'].isna()) &
                (df_for_refresh_check['Broadcast'] != '')
                ]

        if st.session_state['filter_nonnational']:
            df_for_refresh_check = df_for_refresh_check[
                (~df_for_refresh_check["Broadcast"].isin(non_nat_networks)) &
                (~df_for_refresh_check['Broadcast'].isna()) &
                (df_for_refresh_check['Broadcast'] != '')
                ]

        # 4. Identify the unique sports/leagues that remain (Live AND Accessible)
        accessible_live_sports_odds = df_for_refresh_check['Sport'].unique().tolist()
        # --------------------------------------------
        # Use a radio button to select the scope of the odds refresh
        refresh_scope = st.radio(
            "Odds Refresh Scope",
            ('Live & Accessible Sports', 'All Sports (Today)'),
            index=0,  # Default to the more efficient 'Live Sports'
            key='odds_refresh_scope'
        )

        if st.button('🔄 Refresh Odds'):
            if refresh_scope == 'Live & Accessible Sports':
                # Only clear and fetch odds for sports currently identified as having live events
                sports_to_refresh = accessible_live_sports_odds
            else:  # 'All Sports (Today)'
                # Clear and fetch odds for all defined sports (excluding Volleyball as it doesn't use the Odds API)
                sports_to_refresh = [s for s in sports if s != '🏐 Volleyball']

            # Use the original index (i) and league (lgs[i]) from the main list
            # to match the cached function signature fetch_odds_api(sport, league)
            if sports_to_refresh:
                for sport_to_refresh in sports_to_refresh:
                    i = sports.index(sport_to_refresh)
                    league_to_refresh = lgs[i]

                    print(f"Refreshing odds for: {sport_to_refresh} ({league_to_refresh})")

                    # 1. Clear the cache for the specific sport/league combination
                    fetch_odds_api.clear(sport_to_refresh, league_to_refresh)

                    # 2. Refetch the fresh data
                    _ = fetch_odds_api(sport_to_refresh, league_to_refresh)

                st.rerun()
            else:
                st.info("No games meet the 'Live & Accessible' criteria for an odds refresh.")

    available_leagues = sorted(all_df['League'].dropna().unique().tolist())

    with col4:
        selected_leagues = st.multiselect("Filter by League",
                                          options=available_leagues,
                                          default=available_leagues)

        excitement_cutoff = st.number_input("Minimum Excitement Index",
                                            min_value=0.0, max_value=20.0, value=0.0, step=0.5)

    # Filter live games and those that have finished
    all_df_live = all_df.loc[~((all_df['Progress'].str.contains('final', case=False, na=False)) |
                               (all_df['Progress'].str.contains('ended', case=False, na=False)) |
                               (all_df['Progress'].str.contains('retired', case=False, na=False)) |
                                (all_df['Progress'].str.contains('EST', case=False, na=False)) |
                                (all_df['Progress'].str.contains('EDT', case=False, na=False)) |
                                (all_df['Progress'].str.contains('Not started', case=False, na=False)))]
    all_df_live = all_df_live[all_df_live['League'].isin(selected_leagues)]
    all_df_live = all_df_live[(all_df_live['Live'] >= excitement_cutoff) | (all_df_live['Live'].isna())]
    all_df_final = all_df.loc[(all_df['Progress'].str.contains('final', case=False, na=False)) |
                              (all_df['Progress'].str.contains('ended', case=False, na=False)) |
                              (all_df['Progress'].str.contains('retired', case=False, na=False))]

    # Set colormap
    colors = ['dimgray', 'darkgreen']
    gra_gre = LinearSegmentedColormap.from_list("GrayToGreen", colors)

    st.set_page_config(page_title='Unified Sports Dashboard', layout='wide')
    st.title('Unified Sports — Pre-Event & Live Dashboard')

    if not all_df_live.empty:
        st.subheader('Live Games')

        if st.session_state['filter_unavailable']:
            all_df_live = all_df_live[(~all_df_live["Broadcast"].isin(non_access_networks)) &
                            (~all_df_live['Broadcast'].isna()) &
                            (all_df_live['Broadcast'] != '')]

        if st.session_state['filter_nonnational']:
            all_df_live = all_df_live[(~all_df_live["Broadcast"].isin(non_nat_networks)) &
                            (~all_df_live['Broadcast'].isna()) &
                            (all_df_live['Broadcast'] != '')]

        # Sort by live ranking
        all_df_live = all_df_live.sort_values('Live', ascending=False)
        # show_cols = all_df_live.columns.tolist()[:-2]
        # print(show_cols)
        # all_df_live = all_df_live[show_cols]

        styled = all_df_live.reset_index(drop=True).style.background_gradient(subset=['Live'], cmap=gra_gre)
        st.dataframe(styled, width='stretch',
                     column_config={'Start Time (MT)': st.column_config.DatetimeColumn("Start Time (MT)",
                                                                                       format='h:mm a',
                                                                                       timezone='US/Mountain'),
                                    'Total': st.column_config.NumberColumn('Total', format='%.2f'),
                                    'Live': st.column_config.NumberColumn('Live', format='%.2f')})
    else:
        st.write('No live games at this time')

    if not all_df_final.empty:
        st.subheader('Recently Finished Games')
        finished_leagues = (all_df_final['League'].dropna().unique().tolist())
        finished_leagues.sort()

        for lg in finished_leagues:
            lg_df = all_df_final[all_df_final['League'] == lg].copy()

            if lg_df.empty:
                continue

            st.markdown(f'### {lg}')

            lg_df = lg_df.sort_values('Start Time (MT)', ascending=False)
            if (lg == 'ATP') or (lg == 'WTA'):
                lg_df = lg_df[['Game', 'Stage', 'Score', 'Start Time (MT)']]
            else:
                lg_df = lg_df[['Game', 'Score', 'Start Time (MT)']]

            st.dataframe(lg_df, width='stretch',
                         column_config={'Start Time (MT)': st.column_config.DatetimeColumn("Start Time (MT)",
                                                                                           format='h:mm a',
                                                                                           timezone='US/Mountain')})
    else:
        st.write('No recently concluded games at this time')


    # Check the usage quota
    remaining = [x for x in remaining if not np.isnan(x)]
    used = [x for x in used if not np.isnan(x)]
    if len(remaining) > 0:
        st.write('Remaining requests', str(min(remaining)))
    if len(used) > 0:
        st.write('Used requests', str(max(used)))