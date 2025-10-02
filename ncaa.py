import requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime
from zoneinfo import ZoneInfo
from matplotlib.colors import LinearSegmentedColormap
import time

from pandas import DataFrame

pd.set_option('future.no_silent_downcasting', True)

#======================================================================================================================#
#  USER VARIABLES - UPDATE AS NEEDED
#======================================================================================================================#
sports = ['🏐 Volleyball', '🏈 Football', '🏈 Football', '⚾ Baseball', '🏀 Basketball']
lgs = ['womens-college-volleyball', 'nfl', 'college-football', 'mlb', 'wnba']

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
tv_data = pd.read_csv('broadcast_data.csv') # TV broadcast data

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

@st.cache_data
def fetch_odds_api(sport: str, league: str) -> DataFrame | tuple[DataFrame, str, str]:
    if not API_KEY:
        st.warning('Odds API key not found in .streamlit/secrets.toml')
        return pd.DataFrame()
    if 'Football' in sport:
        sport_key = 'americanfootball'
    else:
        sport_key = sport[2:].lower()
    if 'college' in league:
        league_key = 'ncaaf'
    else:
        league_key = league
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

    url = f'https://api.the-odds-api.com/v4/sports/{key}/odds'
    params = {
        'api_key': API_KEY,
        'regions': REGIONS,
        'markets': MARKETS,
        'oddsFormat': ODDS_FORMAT,
        'dateFormat': DATE_FORMAT,
    }
    r = requests.get(url, params=params, timeout=15)
    if r.status_code != 200:
        st.write(f'Odds API request failed: {r.status_code} {r.text}')
        return pd.DataFrame()
    odds_json = r.json()
    if not odds_json:
        return pd.DataFrame()

    df = flatten_odds(odds_json)
    away_prices = [col for col in df.columns if col[-10:] == 'away_price']
    if away_prices:
        for col in away_prices:
            df.loc[df[col] > 0, col + '_per'] = 100 / (df[col] + 100)
            df.loc[df[col] <= 0, col + '_per'] = (-df[col] / (-df[col] + 100))

        away_prices_per = [col + '_per' for col in away_prices]
        df['h2h_away_avg'] = df[away_prices_per].mean(axis=1)

    # Format start times and create index for merging
    df['commence_time_UTC'] = pd.to_datetime(df['commence_time'], errors='coerce', utc=True)
    df['commence_time_ET'] = df['commence_time_UTC'].dt.tz_convert('US/Eastern')
    df['index2'] = (df['away_team'] + df['home_team'] + df['commence_time_ET'].apply(
        lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
    df.to_csv('odds_api_output_' + key + '.csv')

    # Format headers to note rate limit progress
    r_remain = float(r.headers['x-requests-remaining'])
    r_used = float(r.headers['x-requests-used'])

    print(r_remain)

    return df, r_remain, r_used

@st.cache_data(ttl=LIVE_CACHE_TTL_SECONDS)
def fetch_espn_events(sport, league, day=None):
    day = day or datetime.now(ZoneInfo('US/Mountain')).strftime('%Y%m%d')
    sport_parse = sport[2:].lower()
    url = f'https://site.api.espn.com/apis/site/v2/sports/{sport_parse}/{league}/scoreboard?dates={day}'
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
                'status_shortDetail': comp.get('status', {}).get('type', {}).get('shortDetail'),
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
            #
            #
            #
            #
            # # extract teams - ESPN competitor ordering can vary; find by home/away
            # comps = comp.get('competitors', [])
            # home = None
            # away = None
            # for c in comps:
            #     if c.get('homeAway') == 'home':
            #         home = c
            #     elif c.get('homeAway') == 'away':
            #         away = c
            # def team_name(c):
            #     return c.get('team', {}).get('displayName') if c else None
            #
            # rows.append({
            #     'id': event.get('id'),
            #     'Sport': sport,
            #     'league': league1,
            #     'stage': comp.get('type', {}).get('abbreviation'),
            #     'startDate': comp.get('startDate'),
            #     'home_team_displayName': team_name(home),
            #     'away_team_displayName': team_name(away),
            #     'home_team_abbrev': home.get('team', {}).get('abbreviation'),
            #     'away_team_abbrev': away.get('team', {}).get('abbreviation'),
            #     'home_team_score': home.get('score') if home else None,
            #     'away_team_score': away.get('score') if away else None,
            #     'home_team_rank': home.get('curatedRank', {}).get('current'),
            #     'away_team_rank': away.get('curatedRank', {}).get('current'),
            #     'status_description': comp.get('status', {}).get('type', {}).get('description'),
            #     'status_shortDetail': comp.get('status', {}).get('type', {}).get('shortDetail'),
            #     'status_'
            #     'period': comp.get('status', {}).get('period'),
            #     'displayClock': comp.get('status', {}).get('displayClock')
            # })
        df = pd.DataFrame(rows)
        return df

    except Exception as e:
        st.write(f'Failed to fetch ESPN events: {e}')
        return pd.DataFrame()

def process_espn_events(df, sport, league, run):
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
        df['Score'] = (df['away_team_abbrev'] + ' ' + df['Away Score'].astype('Int64').astype(str) + '-' +
                       df['Home Score'].astype('Int64').astype(str) + ' ' + df['home_team_abbrev'])

        # df.loc[df['Away Score'] > df['Home Score'], 'Score'] = (
        #         df['Away Score'].astype('Int64').astype(str) + '-' +
        #         df['Home Score'].astype('Int64').astype(str) + ' ' + df['away_team_abbrev'])
        # df.loc[df['Away Score'] < df['Home Score'], 'Score'] = (
        #         df['Home Score'].astype('Int64').astype(str) + '-' +
        #         df['Away Score'].astype('Int64').astype(str) + ' ' + df['home_team_abbrev'])
        # df.loc[df['Away Score'] == df['Home Score'], 'Score'] = (
        #         df['Away Score'].astype('Int64').astype(str) + '-' + df['Home Score'].astype('Int64').astype(str))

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
        else:
            df['game_per'] = df['period'].map({
                1: 0.25, 2: 0.5, 3: 0.75, 4: 1, 5: 1.25, 6: 1.5,
                7: 1.75, 8: 2, 9: 2, 10: 2, 11: 2.25, 12: 2.25, 13: 2.5, 14: 2.5})

        # Merge with multipliers data
        df['league_stage'] = df['league'] + '_' + df['stage']
        df = pd.merge(df, mults[['league_stage', 'mult']], how='left', on='league_stage')

        # Create index to merge broadcast and odds data
        if league == 'mlb':
            df['index'] = (df['Team2_away'] + df['Team2_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            df['index2'] = (df['Team_away'] + df['Team_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
        elif 'college' in league:
            df['index'] = (df['Team (Full)_away'] + df['Team (Full)_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))
            df['index2'] = (df['Team (Odds API)_away'] + df['Team (Odds API)_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')))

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

            # Include set scores in score output
            if 'period5_home_score' in df.columns:
                df.loc[df['period'] == 5, 'Score2'] = (df['Score'] + ' (' +
                                                       df['period1_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period1_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period2_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period2_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period3_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period3_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period4_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period4_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period5_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period5_home_score'].astype('Int64').astype(str) + ')')
            elif 'period4_home_score' in df.columns:
                df.loc[df['period'] == 4, 'Score2'] = (df['Score'] + ' (' +
                                                       df['period1_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period1_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period2_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period2_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period3_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period3_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period4_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period4_home_score'].astype('Int64').astype(str) + ')')
            elif 'period3_home_score' in df.columns:
                df.loc[df['period'] == 3, 'Score2'] = (df['Score'] + ' (' +
                                                       df['period1_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period1_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period2_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period2_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period3_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period3_home_score'].astype('Int64').astype(str) + ')')
            elif 'period2_home_score' in df.columns:
                df.loc[df['period'] == 2, 'Score2'] = (df['Score'] + ' (' +
                                                       df['period1_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period1_home_score'].astype('Int64').astype(str) + ' ' +
                                                       df['period2_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period2_home_score'].astype('Int64').astype(str) + ')')
            elif 'period1_home_score' in df.columns:
                df.loc[df['period'] == 1, 'Score2'] = (df['Score'] + ' (' +
                                                       df['period1_away_score'].astype('Int64').astype(str) + '-' +
                                                       df['period1_home_score'].astype('Int64').astype(str) + ')')
            else:
                df.loc[df['period'] == 0, 'Score2'] = df['Score']
            df['Score'] = df['Score2']

            # Calculate excitement ranking
            df['Contribution_home3'] = df['Contribution_home3'] / 100.0
            df['Contribution_away3'] = df['Contribution_away3'] / 100.0
            df['rank_contrib_total'] = df['Contribution_home3'] + df['Contribution_away3']
            df['rank_contrib_diff'] = 1 - abs(df['Contribution_home3'] - df['Contribution_away3'])
            df['bonus'] = df['like_dislike_vb_home'] + df['like_dislike_vb_away']

            if run == 'Pre-Event':
                df['Total'] = (df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) * 0.6

            # Filter - only include matchups involving at least one Top 25 team
            df = df.loc[(df['home_team_rank'] <= 25) | (df['away_team_rank'] <= 25)]

            rem = np.nan
            use = np.nan

            if run == 'Live':
                df.loc[(df['Rank_away2'] < df['Rank_home2']) & (df['away_team_score'] == '0') & (
                        df['home_team_score'] == '0'), 'upset'] = 0.2
                df.loc[(df['Rank_away2'] < df['Rank_home2']) & (df['away_team_score'] == '1') & (
                        df['home_team_score'] == '0'), 'upset'] = 0.15
                df.loc[(df['Rank_away2'] < df['Rank_home2']) & (df['away_team_score'] == '0') & (
                        df['home_team_score'] == '1'), 'upset'] = 0.33
                df.loc[(df['Rank_away2'] < df['Rank_home2']) & (df['away_team_score'] == '2') & (
                        df['home_team_score'] == '0'), 'upset'] = 0.05
                df.loc[(df['Rank_away2'] < df['Rank_home2']) & (df['away_team_score'] == '1') & (
                        df['home_team_score'] == '1'), 'upset'] = 0.25
                df.loc[(df['Rank_away2'] < df['Rank_home2']) & (df['away_team_score'] == '0') & (
                        df['home_team_score'] == '2'), 'upset'] = 0.75
                df.loc[(df['Rank_away2'] < df['Rank_home2']) & (df['away_team_score'] == '2') & (
                        df['home_team_score'] == '1'), 'upset'] = 0.1
                df.loc[(df['Rank_away2'] < df['Rank_home2']) & (df['away_team_score'] == '1') & (
                        df['home_team_score'] == '2'), 'upset'] = 0.67
                df.loc[(df['Rank_away2'] < df['Rank_home2']) & (df['away_team_score'] == '2') & (
                        df['home_team_score'] == '2'), 'upset'] = 0.45

                df.loc[(df['Rank_away2'] > df['Rank_home2']) & (df['away_team_score'] == '0') & (
                        df['home_team_score'] == '0'), 'upset'] = 0.2
                df.loc[(df['Rank_away2'] > df['Rank_home2']) & (df['away_team_score'] == '1') & (
                        df['home_team_score'] == '0'), 'upset'] = 0.33
                df.loc[(df['Rank_away2'] > df['Rank_home2']) & (df['away_team_score'] == '0') & (
                        df['home_team_score'] == '1'), 'upset'] = 0.15
                df.loc[(df['Rank_away2'] > df['Rank_home2']) & (df['away_team_score'] == '2') & (
                        df['home_team_score'] == '0'), 'upset'] = 0.75
                df.loc[(df['Rank_away2'] > df['Rank_home2']) & (df['away_team_score'] == '1') & (
                        df['home_team_score'] == '1'), 'upset'] = 0.25
                df.loc[(df['Rank_away2'] > df['Rank_home2']) & (df['away_team_score'] == '0') & (
                        df['home_team_score'] == '2'), 'upset'] = 0.33
                df.loc[(df['Rank_away2'] > df['Rank_home2']) & (df['away_team_score'] == '2') & (
                        df['home_team_score'] == '1'), 'upset'] = 0.67
                df.loc[(df['Rank_away2'] > df['Rank_home2']) & (df['away_team_score'] == '1') & (
                        df['home_team_score'] == '2'), 'upset'] = 0.1
                df.loc[(df['Rank_away2'] > df['Rank_home2']) & (df['away_team_score'] == '2') & (
                        df['home_team_score'] == '2'), 'upset'] = 0.45

                df['Live'] = (df['mult'] * (df['rank_contrib_total'] * df['rank_contrib_diff'] + df['game_per'] *
                                  (1 - df['rank_contrib_total'] * df['rank_contrib_diff']) + df['bonus']) * 0.6 *
                              (1 + (df['upset'] - 0.5)))

        else:
            # Merge with rank contributions data
            df = pd.merge(df, contrib, how='left', left_on='Rank_away', right_on='Rank')
            df = pd.merge(df, contrib, how='left', left_on='Rank_home', right_on='Rank',
                             suffixes=('_away2', '_home2'))

            # Pull odds data (from Odds API) and merge
            odds, rem, use = fetch_odds_api(sport=sport, league=lgs[i])
            df = pd.merge(df, odds, how='left', on='index2')
            df['time_diff'] = (df['commence_time_ET'] - df['startDate_ET']).abs()
            df = df.sort_values('time_diff').groupby('index2').first().reset_index()

            # if 'college' in league:
            #     df = pd.merge(df, odds, how='left', left_on='Team (Odds API)_away', right_on='away_team')
            # else:
            #     df = pd.merge(df, odds, how='left', left_on='Team_away', right_on='away_team')
            if run == 'Pre-Event':
                df = df.rename(columns={'h2h_away_avg': 'away_odds_pre'})
                df['home_odds_pre'] = 1 - df['away_odds_pre']
            else: # Live
                df = df.rename(columns={'h2h_away_avg': 'away_odds_live'})
                df['home_odds_live'] = 1 - df['away_odds_live']

            # Static contributions to rank - calculate pre-event
            df['Contribution_home2'] = df['Contribution_home2'] / 100.0
            df['Contribution_away2'] = df['Contribution_away2'] / 100.0
            df['rank_contrib_total'] = df['Contribution_home2'] + df['Contribution_away2']
            df['rank_contrib_diff'] = 1 - abs(df['Contribution_home2'] - df['Contribution_away2'])

            if league == 'college-football':
                df['bonus'] = df['like_dislike_fb_home'] + df['like_dislike_fb_away']
            else:
                df['bonus'] = df['Bonus_home'] + df['Bonus_away']


            if run == 'Pre-Event':
                # Dynamic contributions to excitement rank - calculated pre-event
                df['per_diff_pre'] = abs(df['home_odds_pre'] - df['away_odds_pre'])
                df['Total'] = ((df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) *
                               (1 - df['per_diff_pre']))

            if run == 'Live':
                # Dynamic contributions to excitement rank - needed for live calculation
                df['per_diff_live'] = abs(df['home_odds_live'] - df['away_odds_live'])
                df.loc[df['home_odds_pre'] > 0.5, 'upset'] = df['away_odds_live']
                df.loc[df['home_odds_pre'] <= 0.5, 'upset'] = df['home_odds_live']
                df['Live'] = (df['mult'] * (df['rank_contrib_total'] * df['rank_contrib_diff'] + df['game_per'] *
                                  (1 - df['rank_contrib_total'] * df['rank_contrib_diff']) + df['bonus']) *
                                 (1 - df['per_diff_live']) * (1 + (df['upset'] - 0.5)))

        if league == 'womens-college-volleyball':
            tv_league = 'CVB'
        elif league == 'college-football':
            tv_league = 'CFB'
        else:
            tv_league = df['league'][0]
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

        # Sort and simplify output for display
        if run == 'Pre-Event':
            # Output - for use in live data plotting
            df.to_csv(league + '_pre.csv')
            show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Total']
        else:
            # Filter - only in-progress games
            df = df.loc[(df['status_description'] != 'Scheduled') & (df['status_description'] != 'Final')]
            show_cols = ['Sport', 'Game', 'Broadcast', 'Score', 'Progress', 'Total', 'Live']

        df = df[show_cols]

    else:
        df = pd.DataFrame()
        rem = np.nan
        use = np.nan

    return df, rem, use
#======================================================================================================================#
#  🏐 NCAA VOLLEYBALL DATA PARSING
#======================================================================================================================#
col1, col2, col3 = st.columns([1, 2, 1])
with col1:
    mode = st.radio('Mode', ['Pre-Event', 'Live'])
with col2:
    enable_autorefresh = st.checkbox('Enable auto-refresh (Live mode only)', value=False)
with col3:
    if st.button('🔄 Refresh Game Data'):
        fetch_espn_events.clear()
        st.rerun()

    if st.button('🔄 Refresh Odds Data'):
        fetch_odds_api.clear()

if enable_autorefresh and mode == 'Live':
    # Simple auto-reload by setting a query param with timestamp
    st.experimental_set_query_params(_autorefresh=int(time.time()))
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
        sp_df = fetch_espn_events(sport=sport, league=lgs[i])
        sp_df, rem_sp, used_sp = process_espn_events(sp_df, sport=sport, league=lgs[i], run=mode)
        all_df = pd.concat([all_df, sp_df])
        remaining.append(rem_sp)
        used.append(used_sp)

    # Sort by pre-event ranking
    all_df = all_df.sort_values('Total', ascending=False)

    # Set colormap
    colors = ['dimgray', 'darkgreen']
    gra_gre = LinearSegmentedColormap.from_list("GrayToGreen", colors)

    st.set_page_config(page_title='Unified Sports Dashboard', layout='wide')
    st.title('Unified Sports — Pre-Event & Live Dashboard')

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
    for i, sport in enumerate(sports):
        print(sport)
        pre_df = pd.read_csv(lgs[i] + '_pre.csv')
        pre_df = pre_df.rename(columns={'id_x': 'id'})
        pre_df['id'] = pre_df['id'].astype(str)
        sp_df = fetch_espn_events(sport=sport, league=lgs[i])
        if len(sp_df) > 0:
            if lgs[i] == 'womens-college-volleyball':
                live_df = pd.merge(sp_df, pre_df[['id', 'Total']], on='id', suffixes=(None, '_pre'))
                live_sp_df, rem_sp, used_sp = process_espn_events(live_df, sport=sport, league=lgs[i], run=mode)
            else:
                live_df = pd.merge(sp_df, pre_df[['id', 'home_odds_pre', 'away_odds_pre', 'Total']], on='id',
                                   suffixes=(None, '_pre'))
                live_sp_df, rem_sp, used_sp = process_espn_events(live_df, sport=sport, league=lgs[i], run=mode)
            all_df = pd.concat([all_df, live_sp_df])
            remaining.append(rem_sp)
            used.append(used_sp)

    if len(all_df) == 0:
        st.write('No live games at this time')
    else:
        # Sort by pre-event ranking
        all_df = all_df.sort_values('Live', ascending=False)

        # Set colormap
        colors = ['dimgray', 'darkgreen']
        gra_gre = LinearSegmentedColormap.from_list("GrayToGreen", colors)

        st.set_page_config(page_title='Unified Sports Dashboard', layout='wide')
        st.title('Unified Sports — Pre-Event & Live Dashboard')

        styled = all_df.reset_index(drop=True).style.background_gradient(subset=['Live'], cmap=gra_gre)
        st.dataframe(styled, width='stretch',
                     column_config={'Start Time (MT)': st.column_config.DatetimeColumn("Start Time (MT)",
                                                                                       format='h:mm a',
                                                                                       timezone='US/Mountain'),
                                    'Total': st.column_config.NumberColumn('Total', format='%.2f'),
                                    'Live': st.column_config.NumberColumn('Live', format='%.2f')})

        # Check the usage quota
        remaining = [x for x in remaining if not np.isnan(x)]
        used = [x for x in used if not np.isnan(x)]
        if len(remaining) > 0:
            st.write('Remaining requests', str(min(remaining)))
        if len(used) > 0:
            st.write('Used requests', str(max(used)))