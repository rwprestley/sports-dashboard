import requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, date
from zoneinfo import ZoneInfo
from matplotlib.colors import LinearSegmentedColormap
import json
import time

pd.set_option('future.no_silent_downcasting', True)

DATA_CACHE_TTL_SECONDS = 30 * 60 # 30 minutes cache for schedule/odds
LIVE_CACHE_TTL_SECONDS = 60 # 1 minute for live ESPN events
AUTO_REFRESH_MS_DEFAULT = 10 * 60 * 1000 # 10 minutes for optional auto-refresh in Live mode

# Read in data
mults = pd.read_csv('mults.csv')
contrib = pd.read_csv('rank_contribution.csv') # Mapping ranks to contributions
vb_ranks = pd.read_csv('volleyball_rankings.csv') # NCAA VB rankings
mlb_rank = pd.read_csv('mlb_rank.csv') # MLB rankings
wnba_rank = pd.read_csv('wnba_rank.csv') # WNBa rankings
nfl_rank = pd.read_csv('nfl_rank.csv') # NFL rankings
tv_data = pd.read_csv('broadcast_data.csv') # TV broadcast data
#======================================================================================================================#
#  USER VARIABLES - UPDATE AS NEEDED
#======================================================================================================================#
week = '05' # for NCAAF url
week_dates = pd.date_range(datetime.today().date(),
                           date(2025, 9, 28), freq='d') # for NCAA VB urls
run = 'pre' # whether calculating pre-event or live updates to scoreboard
vb_level = 'Regular Season'
fb_level = 'Regular Season'
mlb_level = 'Regular Season'
wnba_level = 'Semifinals'
vb_mult = 4
fb_mult = 6.5
mlb_mult = 4
wnba_mult = 7
league = 'NCAA'
league_mlb = 'MLB'
league_wnba = 'WNBA'
#======================================================================================================================#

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


API_KEY = st.secrets.get('odds_api', {}).get('api_key', None)
REGIONS = 'us'  # uk | us | eu | au. Multiple can be specified if comma delimited
MARKETS = 'h2h'  # h2h | spreads | totals. Multiple can be specified if comma delimited
ODDS_FORMAT = 'american'  # decimal | american
DATE_FORMAT = 'iso'  # iso | unix

@st.cache_data(ttl=15*60)
def fetch_odds_api(sport: str, league: str) -> pd.DataFrame:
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

    def flatten_odds(api_data: list) -> pd.DataFrame:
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
    # Check the usage quota
    print('Remaining requests', r.headers['x-requests-remaining'])
    print('Used requests', r.headers['x-requests-used'])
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
        lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) +
                   df['commence_time_ET'].apply(lambda x: str(int(pd.to_datetime(x).strftime('%I:%M %p')[:2]))))
    df.to_csv('odds_api_output_' + key + '.csv')
    return df

@st.cache_data(ttl=LIVE_CACHE_TTL_SECONDS)
def fetch_espn_events(sport, league, day=None):
    day = day or datetime.today().strftime('%Y%m%d')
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
            # extract teams - ESPN competitor ordering can vary; find by home/away
            comps = comp.get('competitors', [])
            home = None
            away = None
            for c in comps:
                if c.get('homeAway') == 'home':
                    home = c
                elif c.get('homeAway') == 'away':
                    away = c
            def team_name(c):
                return c.get('team', {}).get('displayName') if c else None
            rows.append({
                'id': event.get('id'),
                'Sport': sport,
                'league': league1,
                'stage': comp.get('type', {}).get('abbreviation'),
                'startDate': comp.get('startDate'),
                'home_team_displayName': team_name(home),
                'away_team_displayName': team_name(away),
                'home_team_abbrev': home.get('team', {}).get('abbreviation'),
                'away_team_abbrev': away.get('team', {}).get('abbreviation'),
                'home_team_score': home.get('score') if home else None,
                'away_team_score': away.get('score') if away else None,
                'home_team_rank': home.get('curatedRank', {}).get('current'),
                'away_team_rank': away.get('curatedRank', {}).get('current'),
                'status_description': comp.get('status', {}).get('type', {}).get('description'),
                'status_shortDetail': comp.get('status', {}).get('type', {}).get('shortDetail'),
                'period': comp.get('status', {}).get('period'),
                'displayClock': comp.get('status', {}).get('displayClock')
            })
        df = pd.DataFrame(rows)
        return(df)

    except Exception as e:
        st.write(f'Failed to fetch ESPN events: {e}')
        return pd.DataFrame()

def process_espn_events(df, sport, league):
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

        # Merge with multipliers data
        df['league_stage'] = df['league'] + '_' + df['stage']
        df = pd.merge(df, mults[['league_stage', 'mult']], how='left', on='league_stage')

        # Create index to merge broadcast data
        if league == 'mlb':
            df['index'] = (df['Team2_away'] + df['Team2_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) +
                           df['startDate_ET'].apply(
                               lambda x: str(int(x.strftime('%I:%M %p')[:2])) if pd.notna(x) else '0'))
            df['index2'] = (df['Team_away'] + df['Team_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) +
                           df['startDate_ET'].apply(
                               lambda x: str(int(x.strftime('%I:%M %p')[:2])) if pd.notna(x) else '0'))
        elif 'college' in league:
            df['index'] = (df['Team (Full)_away'] + df['Team (Full)_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) +
                           df['startDate_ET'].apply(
                                  lambda x: str(int(x.strftime('%I:%M %p')[:2])) if pd.notna(x) else '0'))
            df['index2'] = (df['Team (Odds API)_away'] + df['Team (Odds API)_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) +
                           df['startDate_ET'].apply(
                               lambda x: str(int(x.strftime('%I:%M %p')[:2])) if pd.notna(x) else '0'))

        else:
            df['index'] = (df['Team_away'] + df['Team_home'] +
                           df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) + df['startDate_ET'].apply(
                                    lambda x: str(int(pd.to_datetime(x).strftime('%I:%M %p')[:2])) if pd.notna(x) else '0'))
            df['index2'] = df['index']

        if league == 'womens-college-volleyball':
            # Merge with Massey VB ranking data
            df = pd.merge(df, vb_ranks, how='left', left_on='Team (Massey VB)_away', right_on='Team')
            df = pd.merge(df, vb_ranks, how='left', left_on='Team (Massey VB)_home', right_on='Team',
                          suffixes=('_away2', '_home2'))

            # Merge with rank contribution data
            df = pd.merge(df, contrib, how='left', left_on='Rank_away2', right_on='Rank')
            df = pd.merge(df, contrib, how='left', left_on='Rank_home2', right_on='Rank', suffixes=('_away3', '_home3'))

            # Calculate excitement ranking
            df['Contribution_home3'] = df['Contribution_home3'] / 100.0
            df['Contribution_away3'] = df['Contribution_away3'] / 100.0
            df['rank_contrib_total'] = df['Contribution_home3'] + df['Contribution_away3']
            df['rank_contrib_diff'] = 1 - abs(df['Contribution_home3'] - df['Contribution_away3'])
            df['bonus'] = df['like_dislike_vb_home'] + df['like_dislike_vb_away']
            df['Total'] = (df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) * 0.6

            # Filter - only include matchups involving at least one Top 25 team
            df = df.loc[(df['home_team_rank'] <= 25) | (df['away_team_rank'] <= 25)]

        else:
            # Merge with rank contributions data
            df = pd.merge(df, contrib, how='left', left_on='Rank_away', right_on='Rank')
            df = pd.merge(df, contrib, how='left', left_on='Rank_home', right_on='Rank',
                             suffixes=('_away2', '_home2'))

            # Pull odds data (from Odds API) and merge
            odds = fetch_odds_api(sport=sport, league=lgs[i])
            df = pd.merge(df, odds, how='left', on='index2')
            # if 'college' in league:
            #     df = pd.merge(df, odds, how='left', left_on='Team (Odds API)_away', right_on='away_team')
            # else:
            #     df = pd.merge(df, odds, how='left', left_on='Team_away', right_on='away_team')
            df = df.rename(columns={'h2h_away_avg': 'away_odds_pre'})
            df['home_odds_pre'] = 1 - df['away_odds_pre']

            # Static contributions to rank - calculate pre-event
            df['Contribution_home2'] = df['Contribution_home2'] / 100.0
            df['Contribution_away2'] = df['Contribution_away2'] / 100.0
            df['rank_contrib_total'] = df['Contribution_home2'] + df['Contribution_away2']
            df['rank_contrib_diff'] = 1 - abs(df['Contribution_home2'] - df['Contribution_away2'])

            if league == 'college-football':
                df['bonus'] = df['like_dislike_fb_home'] + df['like_dislike_fb_away']
            else:
                df['bonus'] = df['Bonus_home'] + df['Bonus_away']

            # Dynamic contributions to excitement rank - needed for pre-event calculation
            df['per_diff_pre'] = abs(df['home_odds_pre'] - df['away_odds_pre'])
            df['Total'] = ((df['mult'] * df['rank_contrib_total'] * df['rank_contrib_diff'] + df['bonus']) *
                           (1 - df['per_diff_pre']))

        if league == 'womens-college-volleyball':
            tv_league = 'CVB'
        elif league == 'college-football':
            tv_league = 'CFB'
        else:
            tv_league = df['league'][0]
        # Merge with TV data to pull in broadcast data
        tv_data_sport = tv_data.loc[tv_data['league'] == tv_league]
        bcols = [col for col in tv_data_sport if col.startswith('broadcaster')]
        if len(tv_data_sport) > 0:
            df = pd.merge(df, tv_data_sport[bcols + ['index']], how='left', on='index')
            df['Broadcast'] = df['broadcaster_1']

        # Output - for use in live data plotting
        df.to_csv(league + '_pre.csv')

        # Sort and simplify output for display
        df = df.sort_values('Total', ascending=False)
        show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Total']
        df = df[show_cols]

    else:
        df = pd.DataFrame()

    return df
#======================================================================================================================#
#  🏐 NCAA VOLLEYBALL DATA PARSING
#======================================================================================================================#
if run == 'pre':
    # Pull and process today's events from ESPN API and Odds API
    sports = ['🏐 Volleyball', '🏈 Football', '🏈 Football', '⚾ Baseball', '🏀 Basketball']
    lgs = ['womens-college-volleyball', 'nfl', 'college-football', 'mlb', 'wnba']
    all_df = pd.DataFrame()
    for i, sport in enumerate(sports):
        print(sport)
        sp_df = fetch_espn_events(sport=sport, league=lgs[i])
        sp_df = process_espn_events(sp_df, sport=sport, league=lgs[i])
        all_df = pd.concat([all_df, sp_df])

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
                                                                                   timezone='US/Mountain')})
# end

if run == 'live':
    vb_df = pd.read_csv('womens-college-volleyball-pre.csv')
    vb_df['Date1'] = vb_df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y'))
    vb_df['Time_ET'] = vb_df['Start Time (ET)'].apply(lambda x: pd.to_datetime(x).strftime('%I:%M %p') if pd.notna(x) else '0')
    vb_df['index'] = (vb_df['Team_away'] + vb_df['Team_home'] +
                          vb_df['Date1'] +
                          vb_df['Time_ET'].apply(lambda x: str(int(x[:2])) if pd.notna(x) else '0'))
    vb_df['Live'] = vb_df['Total']

    # Read in live event data from ESPN and merge
    vb_events = fetch_espn_events(sport='volleyball', league='womens-college-volleyball')
    vb_events['Start Time (ET)'] = vb_events['startDate'].apply(lambda x: pd.to_datetime(x, utc=True).astimezone(ZoneInfo('US/Eastern')))
    vb_events['Date'] = vb_events['Start Time (ET)'].apply(lambda x: x.strftime('%m/%d/%Y'))
    vb_events['Time_ET'] = vb_events['Start Time (ET)'].apply(lambda x: x.strftime('%I:%M %p'))
    vb_events['index'] = (vb_events['away_team_abbrev'] + vb_events['home_team_abbrev'] +
                           vb_events['Date'] +
                           vb_events['Time_ET'].apply(lambda x: str(int(x[:2])) if pd.notna(x) else '0'))

    vb_df = pd.merge(vb_df, vb_events, how='left', on='index', suffixes=('_1', '_2'))

    # Format score and game clock
    vb_df['Away Score'] = vb_df['away_team_score'].replace({'': np.nan})
    vb_df['Home Score'] = vb_df['home_team_score'].replace({'': np.nan})
    vb_df.loc[vb_df['Away Score'] > vb_df['Home Score'], 'Score'] = (
            vb_df['Away Score'].astype('Int64').astype(str) + '-' +
            vb_df['Home Score'].astype('Int64').astype(str) + ' ' + vb_df['away_team_abbrev'])
    vb_df.loc[vb_df['Away Score'] < vb_df['Home Score'], 'Score'] = (
            vb_df['Home Score'].astype('Int64').astype(str) + '-' +
            vb_df['Away Score'].astype('Int64').astype(str) + ' ' + vb_df['home_team_abbrev'])
    vb_df.loc[vb_df['Away Score'] == vb_df['Home Score'], 'Score'] = (
            vb_df['Away Score'].astype('Int64').astype(str) + '-' + vb_df['Home Score'].astype('Int64').astype(str))
    vb_df['Progress'] = vb_df['status_shortDetail']
    vb_df['Date'] = vb_df['Date_1']

    # Filter - only in-progress games
    vb_df = vb_df.loc[vb_df['status_description'] == 'In Progress']

    # Simplify for dashboard display
    vb_df = vb_df.sort_values('Live', ascending=False)
    show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Score', 'Progress', 'Total', 'Live']
    vb_df = vb_df[show_cols]

#======================================================================================================================#
#  NCAA FOOTBALL DATA PARSING
#======================================================================================================================#

# Pre-event rankings
if run == 'pre':
    variable = ''


elif run == 'live':
    # Read in data - from pre-event cleaned dataset - and merge with updated odds data
    startData = pd.read_csv('college-football_pre.csv')
    fb_df = pd.merge(startData, odds_data, how='left', left_on='Team (Odds API)_away', right_on='away_team')
    fb_df = fb_df.rename(columns={'h2h_home_avg': 'home_odds'})

    # Convert American odds to fractional percentages
    # fb_df.loc[fb_df['h2h_home_avg'] > 0, 'away_odds'] = 100 / (fb_df['h2h_home_avg'] + 100)
    # fb_df.loc[fb_df['h2h_avg'] <= 0, 'away_odds'] = (-fb_df['h2h_avg'] / (-fb_df['h2h_avg'] + 100))
    fb_df['away_odds'] = 1 - fb_df['home_odds']

    # Format score and game clock
    fb_df['Away Score'] = fb_df['Away Score'].replace({'': np.nan})
    fb_df['Home Score'] = fb_df['Home Score'].replace({'': np.nan})
    fb_df['Score'] = fb_df['Away Score'].astype('Int64').astype(str) + '-' + fb_df['Home Score'].astype(
        'Int64').astype(str)
    fb_df.loc[fb_df['Progress'].isnull(), 'Clock'] = ''
    # fb_df['Clock'] = fb_df['Progress'] + ' ' + fb_df['Clock'].astype(str)

    # Dynamic contributions to excitement rank - needed for live calculation
    fb_df['per_diff'] = abs(fb_df['home_odds'] - fb_df['away_odds'])
    fb_df.loc[fb_df['home_odds_pre'] > 0.5, 'upset'] = fb_df['away_odds']
    fb_df.loc[fb_df['home_odds_pre'] <= 0.5, 'upset'] = fb_df['home_odds']
    fb_df['game_per'] = fb_df['Progress'].map({'FINAL': 0, '1ST': 0.25, '2ND': 0.5, 'HALF': 0.5, '3RD': 0.75,
                                                     '4TH': 1, 'OT': 1.25})
    fb_df['Live'] = (fb_df['League Level Mult'] *
                        (fb_df['rank_contrib_total'] * fb_df['rank_contrib_diff'] + fb_df['game_per'] *
                         (1-fb_df['rank_contrib_total'] * fb_df['rank_contrib_diff']) + fb_df['bonus']) *
                        (1 - fb_df['per_diff']) * (1 + (fb_df['upset'] - 0.5)))

    # Simplify for dashboard display
    fb_df = fb_df.sort_values('Live', ascending=False)
    show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Score', 'Progress', 'Total', 'Live']
    fb_df = fb_df[show_cols]

#======================================================================================================================#
#  MLB DATA PARSING
#======================================================================================================================#
if run == 'pre':
    variable = ''

if run == 'live':
    # Read in data - from pre-event cleaned dataset
    mlb_df = pd.read_csv('mlb_pre.csv')

    # Pull MLB data from Odds API
    odds_data_mlb = fetch_odds_api('baseball_mlb')

    # Merge pre-event data with updated odds
    mlb_df = pd.merge(mlb_df, odds_data_mlb[['id', 'h2h_away_avg']], how='left', on='id', suffixes = (None, '_live'))
    mlb_df = mlb_df.rename(columns={'h2h_away_avg_live': 'away_odds'})
    mlb_df['home_odds'] = 1 - mlb_df['away_odds']

    # Read in live event data from ESPN and merge
    mlb_events = fetch_espn_events(sport='baseball', league='mlb')
    mlb_events['Start Time (ET)'] = mlb_events['startDate'].apply(lambda x: pd.to_datetime(x, utc=True).astimezone(ZoneInfo('US/Eastern')))
    mlb_events['Date'] = mlb_events['Start Time (ET)'].apply(lambda x: x.strftime('%m/%d/%Y'))
    mlb_events['Time_ET'] = mlb_events['Start Time (ET)'].apply(lambda x: x.strftime('%I:%M %p'))
    mlb_events['index'] = (mlb_events['away_team_displayName'] + mlb_events['home_team_displayName'] +
                           mlb_events['Date'] +
                           mlb_events['Time_ET'].apply(lambda x: str(int(x[:2])) if pd.notna(x) else '0'))

    mlb_df = pd.merge(mlb_df, mlb_events, how='left', on='index', suffixes=('_1', '_2'))

    # Filter - only in-progress games
    mlb_df = mlb_df.loc[mlb_df['status_description'] == 'In Progress']

    # Format score and game clock
    mlb_df['Away Score'] = mlb_df['away_team_score'].replace({'': np.nan})
    mlb_df['Home Score'] = mlb_df['home_team_score'].replace({'': np.nan})
    mlb_df.loc[mlb_df['Away Score'] > mlb_df['Home Score'], 'Score'] = (
            mlb_df['Away Score'].astype('Int64').astype(str) + '-' +
            mlb_df['Home Score'].astype('Int64').astype(str) + ' ' + mlb_df['away_team_abbrev'])
    mlb_df.loc[mlb_df['Away Score'] < mlb_df['Home Score'], 'Score'] = (
            mlb_df['Home Score'].astype('Int64').astype(str) + '-' +
            mlb_df['Away Score'].astype('Int64').astype(str) + ' ' + mlb_df['home_team_abbrev'])
    mlb_df.loc[mlb_df['Away Score'] == mlb_df['Home Score'], 'Score'] = (
            mlb_df['Away Score'].astype('Int64').astype(str) + '-' + mlb_df['Home Score'].astype('Int64').astype(str))
    mlb_df['Progress'] = mlb_df['status_shortDetail']

    # Dynamic contributions to excitement rank - needed for live calculation
    mlb_df['per_diff'] = abs(mlb_df['home_odds'] - mlb_df['away_odds'])
    mlb_df.loc[mlb_df['h2h_home_avg'] > 0.5, 'upset'] = mlb_df['away_odds']
    mlb_df.loc[mlb_df['h2h_home_avg'] <= 0.5, 'upset'] = mlb_df['home_odds']
    mlb_df['game_per'] = mlb_df['period'].map({1.0: 0.33, 2.0: 0.33, 3.0: 0.33, 4.0: 0.67, 5.0: 0.67, 6.0: 0.67, 7.0: 1,
                                               8.0: 1, 9.0: 1, 10.0: 1.33, 11.0: 1.33, 12.0: 1.33, 13.0: 1.5,
                                               14.0: 1.5, 15.0: 1.5, 16.0: 1.67, 17.0: 1.67, 18.0: 1.67, 19.0: 1.8,
                                               20.0: 1.8, 21.0: 1.8, 22.0: 1.9, 23.0: 1.9, 24.0: 1.9, 25.0: 2,
                                               26.0: 2, 27.0: 2})
    mlb_df['Live'] = (mlb_df['League Level Mult'] *
                     (mlb_df['rank_contrib_total'] * mlb_df['rank_contrib_diff'] + mlb_df['game_per'] *
                      (1 - mlb_df['rank_contrib_total'] * mlb_df['rank_contrib_diff']) + mlb_df['bonus']) *
                     (1 - mlb_df['per_diff']) * (1 + (mlb_df['upset'] - 0.5)))

    mlb_df = mlb_df.rename(columns=({'Date_2': 'Date'}))

    # Simplify for dashboard display
    mlb_df = mlb_df.sort_values('Live', ascending=False)
    show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Score', 'Progress', 'Total', 'Live']
    mlb_df = mlb_df[show_cols]

#======================================================================================================================#
#  WNBA DATA PARSING
#======================================================================================================================#
if run == 'pre':
    variable = ''

#======================================================================================================================#
#  MERGING SPORT DATA AND DASHBOARD DISPLAY
#======================================================================================================================#


# Filter out non-nationally televised games
# wnba_df = wnba_df.loc[~wnba_df['Broadcast'].isnull()]

# Filter out non-nationally televised games (except for Brewers games) for display
# odds_data_mlb = odds_data_mlb.loc[(odds_data_mlb['Game'].str.contains('Brewers')) |
#                                   (~odds_data_mlb['Broadcast'].isnull()) & (odds_data_mlb['Broadcast'] != 'MLB.tv')]

col1, col2, col3 = st.columns([1, 2, 1])
with col1:
    mode = st.radio('Mode', ['Pre-Event', 'Live'])
with col2:
    enable_autorefresh = st.checkbox('Enable auto-refresh (Live mode only)', value=False)
with col3:
    if st.button('🔄 Refresh Data Now'):
        fetch_odds_api.clear()
        fetch_espn_events.clear()
        # fetch_ncaa_for_dates.clear()
        # fetch_ncaa_football.clear()
        # fetch_smwatch_broadcasts.clear()
        st.rerun()

if enable_autorefresh and mode == 'Live':
    # Simple auto-reload by setting a query param with timestamp
    st.experimental_set_query_params(_autorefresh=int(time.time()))
    st.rerun()


# Concatenate volleyball and football games data and sort
if run == 'pre':
    variable = ''
    #     games_df = pd.concat([fb_df, vb_week_df, odds_data_mlb, wnba_df])
    #     print(games_df[['Game', 'Start Time (MT)']])
    #     games_df = games_df.sort_values('Total', ascending=False)
    #
    #     # Create ability to show matches by day
    #     games_df['Date'] = pd.to_datetime(games_df['Date'], format='mixed').dt.date
    #     available_dates = sorted([d for d in games_df["Date"].dropna().unique()])
    #     default_date = date.today()
    #     if not available_dates:
    #         st.warning("No dates found in the data.")
    #     else:
    #         default_date = min(max(datetime.now().date(), available_dates[0]), available_dates[-1])
    #         selected_date = st.date_input(
    #             "Select a date:",
    #             value=default_date,
    #             min_value=min(available_dates),
    #             max_value=max(available_dates)
    #         )
    #
    #         filtered_df = games_df[games_df["Date"] == selected_date]
    #
    #         if filtered_df.empty:
    #             st.info(f"No matches scheduled for {selected_date}.")
    #         else:

if run == 'live':
    games_df = pd.concat([vb_df, fb_df, mlb_df])
    games_df['Date'] = pd.to_datetime(games_df['Date'], format='mixed').dt.date
    games_df = games_df.loc[games_df['Date'] == datetime.today().date()]
    games_df = games_df.sort_values('Live', ascending=False)

    styled = games_df.reset_index(drop=True).style.background_gradient(subset=['Live'], cmap=gra_gre)
    st.dataframe(styled, width='stretch',
                 column_config={'Start Time (MT)': st.column_config.DatetimeColumn("Start Time (MT)",
                                                                                   format='h:mm a',
                                                                                   timezone='US/Mountain')})
