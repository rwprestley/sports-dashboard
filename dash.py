import requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from matplotlib.colors import LinearSegmentedColormap
import pytz
import unicodedata
import gc
import os
from sofascore_wrapper.api import SofascoreAPI
from sofascore_wrapper.tennis import Tennis
import asyncio
import pprint
import json


# Limit OpenMP/BLAS threads to avoid C-level thread explosion
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from pandas import DataFrame

pd.set_option('future.no_silent_downcasting', True)

#======================================================================================================================#
#  USER VARIABLES - UPDATE AS NEEDED
#======================================================================================================================#
sports = ['🏐 Volleyball', '🏈 Football', '⚾ Baseball', '🏀 Basketball', '🏈 Football', '🏀 Basketball',
          '🏒 Hockey', '🏀 Basketball', '🏀 Basketball']
lgs = ['womens-college-volleyball', 'college-football', 'mlb', 'nba', 'nfl', 'wnba',
       'nhl', 'mens-college-basketball', 'womens-college-basketball']
non_nat_networks = ['ESPN+', 'SEC+', 'SECN+', 'Big 12 Now', 'ACC Network Extra', 'ACCNX', 'NBA League Pass',
                    'NFL+', 'BTN+', 'B1G+', 'Flosports', 'NHL Power Play on ESPN+', 'NEC Front Row',
                    'ESPN+/Hulu', 'ACC Extra', 'MW Network', 'Flo Hoops']
non_access_networks = ['Big 12 Now', 'NBA League Pass', 'BTN+', 'B1G+', 'Flosports', 'CBSSN', 'NEC Front Row',
                       'NHL Network', 'NHLN', 'NBA TV', 'MW Network', 'Flo Hoops']

API_KEY = st.secrets.get('odds_api', {}).get('api_key', None)
REGIONS = 'us'  # uk | us | eu | au. Multiple can be specified if comma delimited
MARKETS = 'h2h'  # h2h | spreads | totals. Multiple can be specified if comma-delimited
ODDS_FORMAT = 'american'  # decimal | american
DATE_FORMAT = 'iso'  # iso | unix

DATA_CACHE_TTL_SECONDS = 30 * 60 # 30 minutes cache for schedule/odds
LIVE_CACHE_TTL_SECONDS = 60 # 1 minute for live ESPN events
AUTO_REFRESH_MS_DEFAULT = 10 * 60 * 1000 # 10 minutes for optional auto-refresh in Live mode
#======================================================================================================================#

# Read in data
mults = pd.read_csv('mults.csv')
contrib = pd.read_csv('rank_contribution.csv') # Mapping ranks to contributions
vb_ranks = pd.read_csv('volleyball_rankings.csv') # NCAA VB rankings
mlb_rank = pd.read_csv('mlb_rank.csv') # MLB rankings
wnba_rank = pd.read_csv('wnba_rank.csv') # WNBa rankings
nfl_rank = pd.read_csv('nfl_rank.csv') # NFL rankings
nhl_rank = pd.read_csv('nhl_rank.csv')
nba_rank = pd.read_csv('nba_rank.csv')
tv_data = pd.read_csv('broadcast_data.csv') # TV broadcast data
ncaavb_winprob = pd.read_csv('ncaavb_winprob.csv')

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


# A flexible function that accepts the row object AND the names of the columns to sort
def sort_specific_teams(row, col1_name, col2_name):
    team_a = str(row[col1_name] if pd.notna(row[col1_name]) else "")
    team_b = str(row[col2_name] if pd.notna(row[col2_name]) else "")
    # Place both team names in a list and sort them
    sorted_teams_list = sorted([team_a, team_b])
    # Join the sorted names with a separator
    return f"{sorted_teams_list[0]}_{sorted_teams_list[1]}"


async def fetch_tennis_matches(date):   # date_str = "2025-02-20"
    api = SofascoreAPI()
    tennis = Tennis(api)
    matches = await tennis.matches_by_date('tennis', date)
    await api.close()
    return matches

def tennis_to_df(results):
    rows = []
    for m in results["events"]:
        rows.append({
            "tournament": m.get("tournament", {}).get("uniqueTournament", {}).get("name", ''),
            "league": m.get("tournament", {}).get("uniqueTournament", {}).get("category", {}).get("name", ''),
            "surface": m.get("tournament", {}).get("uniqueTournament", {}).get("groundType", ''),
            "points": m.get("tournament", {}).get("uniqueTournament", {}).get("tennisPoints", ''),
            "round": m.get("roundInfo", {}).get("name", ''),
            "status": m.get("status", {}).get("description", ''),
            "home_name":m.get("homeTeam", {}).get("name", ''),
            "away_name":m.get("awayTeam", {}).get("name", ''),
            "home_sets":m.get("homeScore", {}).get("current", ''),
            "away_sets":m.get("awayScore", {}).get("current", ''),
            "startTime":m.get("startTimestamp", '')
            # "league": m["tournament"]["name"],
            # "home": m["homeTeam"]["name"],
            # "away": m["awayTeam"]["name"],
            # "status": m["status"]["description"],
            # "startTime": m.get("startTimestamp"),
            # "home_sets": m["homeScore"].get("current"),
            # "away_sets": m["awayScore"].get("current"),
            # Add more fields as needed
        })

    return pd.DataFrame(rows)

results = asyncio.run(fetch_tennis_matches("2026-01-13"))
# for m in results["events"]:
#     print(m["tournament"]["uniqueTournament"]["tennisPoints"])
# end
# with open('test.json', 'w') as f:
#     json.dump(results, f, indent=4)
# end
results_df = tennis_to_df(results)
results_df['startTime_utc'] = pd.to_datetime(results_df['startTime'], unit='s', utc=True)
print(results_df)
results_df.to_csv('test2.csv')
end

# def get_tennis_by_date(date):
#     return asyncio.run(fetch_league_matches(date))

# async def fetch_live_tennis():
#     api = SofascoreAPI()
#     live = await api.events_live("tennis")
#     return live
#
# def get_live_tennis():
#     return asyncio.run(fetch_live_tennis())

def tennis_events_to_df(events):
    rows = []

    for e in events:
        try:
            home = e.home.name
            away = e.away.name

            tournament = e.tournament.name
            category = e.tournament.category.name if e.tournament.category else None
            round_name = e.round_info.name if e.round_info else None

            status = e.status.description

            # Set scores
            home_sets = e.home_score.current if e.home_score else None
            away_sets = e.away_score.current if e.away_score else None

            # Per-set scoring
            period_scores = e.home_score.periods if e.home_score else []
            set_dict = {}
            for i, s in enumerate(period_scores, start=1):
                set_dict[f"set{i}_home"] = s
            period_scores_away = e.away_score.periods if e.away_score else []
            for i, s in enumerate(period_scores_away, start=1):
                set_dict[f"set{i}_away"] = s

            # Current game score (points within current set)
            home_points = e.home_score.point if e.home_score else None
            away_points = e.away_score.point if e.away_score else None

            rows.append({
                "EventID": e.id,
                "Home": home,
                "Away": away,
                "Tournament": tournament,
                "Category": category,
                "Round": round_name,
                "Status": status,
                "HomeSets": home_sets,
                "AwaySets": away_sets,
                "HomePoints": home_points,
                "AwayPoints": away_points,
                **set_dict,
                "StartTime": e.start_timestamp,
            })

        except Exception as ex:
            print("Error parsing match:", ex)

    return pd.DataFrame(rows)


tennis_matches = fetch_league_matches('2026-01-13')
print(tennis_matches)
end
df_tennis = tennis_events_to_df(tennis_matches)
df_tennis.to_csv('test.csv')
end

@st.cache_data
def fetch_odds_api(sport: str, league: str) -> DataFrame | tuple[DataFrame, str, str]:
    if not API_KEY:
        st.warning('Odds API key not found in .streamlit/secrets.toml')
        return pd.DataFrame()
    if 'Football' in sport:
        sport_key = 'americanfootball'
    elif 'Hockey' in sport:
        sport_key = 'icehockey'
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
    key = sport_key + '_' + league_key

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
        seven_days = today + timedelta(days=7)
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
                    'displayClock': comp.get('status', {}).get('displayClock')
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
        df['Score'] = (df['away_team_abbrev'] + ' ' + df['Away Score'].astype('Int64').astype(str) + '-' +
                       df['Home Score'].astype('Int64').astype(str) + ' ' + df['home_team_abbrev'])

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
        else:
            df['game_per'] = df['period'].map({
                1: 0.25, 2: 0.5, 3: 0.75, 4: 1, 5: 1.25, 6: 1.5,
                7: 1.75, 8: 2, 9: 2, 10: 2, 11: 2.25, 12: 2.25, 13: 2.5, 14: 2.5})

        # Merge with multipliers data
        df['league_stage'] = df['league'] + '_' + df['stage']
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
                df['Total'] = (df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) * 0.6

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
                df['Total'] = ((df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) *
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
                    df['Live'] = (df['mult'] *
                                  (df['rank_contrib_total'] * df['rank_contrib_diff'] +
                                   df['game_per'] * (1 - df['rank_contrib_total'] * df['rank_contrib_diff']) +
                                   df['bonus'] +
                                   df['score_mult']
                                   ) *
                                  (1 - df['per_diff_live']) * (1 + (df['upset'] - 0.5)))
                else:
                    df['Live'] = 0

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

        # Sort and simplify output for display
        if run == 'Pre-Event':
            # Output - for use in live data plotting
            df.to_csv(league + '_pre.csv')
            show_cols = ['Sport', 'League', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Total']
        else:
            # --- Track new finals across refreshes ---
            if "prev_final_ids" not in st.session_state:
                st.session_state["prev_final_ids"] = set()

            if league == 'womens-college-volleyball':
                col = 'id'
            elif 'id_x' in df.columns:
                col = 'id_x'
            else:
                col = 'id'

            # Identify current finals
            current_final_ids = set(df.loc[df['status_description'] == 'Final', col])

            # Determine which games just went final
            newly_final_ids = current_final_ids - st.session_state['prev_final_ids']

            # Create dataframes for live and newly final games and concatenate
            df_live = df.loc[(df['status_description'] != 'Scheduled') & (df['status_description'] != 'Final')]
            df_final = df.loc[df[col].isin(newly_final_ids)]
            df = pd.concat([df_live, df_final])
            show_cols = ['Sport', 'League', 'Game', 'Broadcast', 'Score', 'Progress', 'Total', 'Live']

        df = df[show_cols]

    else:
        df = pd.DataFrame()
        rem = np.nan
        use = np.nan

    return df, rem, use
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
    # Pull and process today's events from ESPN API and Odds API
    all_df = pd.DataFrame()
    remaining = []
    used = []
    for i, sport in enumerate(sports):
        print(sport)
        sp_df = fetch_espn_events(sport=sport, league=lgs[i], mode=mode)
        sp_df, rem_sp, used_sp = process_espn_events(sp_df, sport=sport, league=lgs[i], run=mode)
        all_df = pd.concat([all_df, sp_df])
        remaining.append(rem_sp)
        used.append(used_sp)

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

    styled = all_df.reset_index(drop=True).style.background_gradient(subset=['Total'], cmap=gra_gre)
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
        if lgs[i] + '_pre.csv' in os.listdir():
            pre_df = pd.read_csv(lgs[i] + '_pre.csv')
            if 'id_x' in pre_df.columns:
                pre_df = pre_df.rename(columns={'id_x': 'id'})
            pre_df['id'] = pre_df['id'].astype(str)

            mountain = pytz.timezone('US/Mountain')
            pre_df['Date'] = pd.to_datetime(pre_df['startDate_UTC'], utc=True).dt.tz_convert(mountain).dt.date
            today_mountain = datetime.now(mountain).date()
            pre_df_date = pre_df.loc[pre_df['Date'] == today_mountain]

            if len(pre_df_date) > 0:
                sp_df = fetch_espn_events(sport=sport, league=lgs[i], mode=mode)

                if 'status_shortDetail' in sp_df.columns:
                    sp_df_live = sp_df.loc[(~sp_df['status_description'].str.contains('final', case=False, na=False)) &
                                           (~sp_df['status_description'].str.contains('scheduled', case=False,
                                                                                      na=False))]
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
    all_df_live = all_df.loc[~all_df['Progress'].str.contains('final', case=False, na=False)]
    all_df_live = all_df_live[all_df_live['League'].isin(selected_leagues)]
    all_df_live = all_df_live[all_df_live['Live'] >= excitement_cutoff]
    all_df_final = all_df.loc[all_df['Progress'].str.contains('final', case=False, na=False)]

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

            lg_df = lg_df.sort_values('Live', ascending=False)
            styled = lg_df.reset_index(drop=True).style.background_gradient(subset=['Live'], cmap=gra_gre)

            st.dataframe(styled, width='stretch',
                     column_config={'Start Time (MT)': st.column_config.DatetimeColumn("Start Time (MT)",
                                                                                       format='h:mm a',
                                                                                       timezone='US/Mountain'),
                                    'Total': st.column_config.NumberColumn('Total', format='%.2f'),
                                    'Live': st.column_config.NumberColumn('Live', format='%.2f')})
    else:
        st.write('No recently concluded games at this time')


    # Check the usage quota
    remaining = [x for x in remaining if not np.isnan(x)]
    used = [x for x in used if not np.isnan(x)]
    if len(remaining) > 0:
        st.write('Remaining requests', str(min(remaining)))
    if len(used) > 0:
        st.write('Used requests', str(max(used)))