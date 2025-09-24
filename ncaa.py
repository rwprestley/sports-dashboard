import requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, date
from zoneinfo import ZoneInfo
from matplotlib.colors import LinearSegmentedColormap

pd.set_option('future.no_silent_downcasting', True)

# Read in data
ncaa = pd.read_csv('ncaa_map.csv')
contrib = pd.read_csv('rank_contribution.csv')
vb_ranks = pd.read_csv('volleyball_rankings.csv')
mlb_rank = pd.read_csv('mlb_rank.csv')
wnba_rank = pd.read_csv('wnba_rank.csv')
odds_data = pd.read_csv('odds_api_output_clean.csv')
odds_data_mlb = pd.read_csv('odds_api_output_baseball_mlb_clean.csv')
wnba_df = pd.read_csv('odds_api_output_basketball_wnba_clean.csv')
tv_data = pd.read_csv('broadcast_data.csv')
tv_data['index'] = (tv_data['team1_name'] + tv_data['team2_name'] + tv_data['Date1'] +
                    tv_data['time'].apply(lambda x: str(int(pd.to_datetime(x).strftime('%I:%M %p')[:2]))))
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

# --- Helper function to parse times ---
def parse_et_time_safe(time_str):
    """
    Parse times like '2:30 PM ET' or '2:30PM ET' into a timezone-aware datetime.
    Returns pd.NaT for NA/TBA or bad formats.
    """
    if pd.isna(time_str):
        return pd.NaT

    s = str(time_str).strip().upper()
    if s in {"TBA", "NA", ""}:
        return pd.NaT

    # Remove trailing 'ET'
    if s.endswith(" ET"):
        s = s[:-3].strip()

    # Try multiple formats
    for fmt in ("%I:%M %p", "%I:%M%p"):
        try:
            naive = datetime.strptime(s, fmt)
            today = pd.Timestamp.today().date()
            dt = datetime.combine(today, naive.time())
            return dt.replace(tzinfo=ZoneInfo("US/Eastern"))
        except ValueError:
            continue

    # If none of the formats matched
    return pd.NaT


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


# --- Core code for parsing NCAA API data ---
def ncaa_parse(api_data, league, level, mult, sport):
    """Core code for parsing data from Henry GD NCAA scoreboard API."""
    # Extract game data from NCAA API output and normalize
    df = api_data.get("games", [])
    df = pd.json_normalize(df, sep='_', record_prefix='game_')
    away_conf_df = df['game_away_conferences'].apply(flatten)
    home_conf_df = df['game_home_conferences'].apply(flatten)
    away_conf_df = pd.DataFrame(away_conf_df.tolist())
    home_conf_df = pd.DataFrame(home_conf_df.tolist())
    away_conf_df = away_conf_df.add_suffix('_away')
    home_conf_df = home_conf_df.add_suffix('_home')
    df = pd.concat([df.drop(columns=['game_away_conferences', 'game_home_conferences']),
                    away_conf_df, home_conf_df], axis=1)

    # Clean data
    df['game_home_rank'] = df['game_home_rank'].replace('', np.nan).astype(float)
    df['game_away_rank'] = df['game_away_rank'].replace('', np.nan).astype(float)
    df = df.rename(columns={'game_startTime': 'Start Time', 'game_finalMessage': 'Progress',
                            'game_home_score': 'Home Score', 'game_away_score': 'Away Score',
                            'game_startDate': 'Date', 'game_contestClock': 'Clock'})

    # Merge with NCAA mapping to have consistent team names
    df = pd.merge(df, ncaa, how='left', left_on='game_away_names_seo', right_on='Team (NCAA)')
    df = pd.merge(df, ncaa, how='left', left_on='game_home_names_seo', right_on='Team (NCAA)',
                  suffixes=('_away', '_home'))

    # Clean up team and game names - add rankings in brackets
    df['Away'] = df['game_away_names_short']
    df.loc[df['game_away_rank'].notnull(), 'Away'] = \
        (df['game_away_names_short'].astype(str) + ' [' + df['game_away_rank'].astype('Int64').astype(str) + ']')
    df['Home'] = df['game_home_names_short']
    df.loc[df['game_home_rank'].notnull(), 'Home'] = \
        (df['game_home_names_short'].astype(str) + ' [' + df['game_home_rank'].astype('Int64').astype(str) + ']')
    df['Game'] = df['Away'] + ' @ ' + df['Home']

    # Format start times
    df['Start Time (ET)'] = df['Start Time'].apply(parse_et_time_safe)
    df['Start Time (MT)'] = df['Start Time (ET)'].apply(
        lambda x: x.astimezone(ZoneInfo('US/Mountain')) if pd.notna(x) else pd.NaT)
    # df['Start Time (MT)'] = df['Start Time (MT)'].apply(
    #     lambda x: x.strftime('%I:%M %p') if pd.notna(x) else 'TBA')

    # Set default variables
    df['Level'] = level
    df['League'] = league
    df['League Level Mult'] = mult
    df['Sport'] = sport
    df['Broadcast'] = ''

    return df


#======================================================================================================================#
#  NCAA VOLLEYBALL DATA PARSING
#======================================================================================================================#
if run == 'pre':
    # Cycle through each day in the week and pull data from NCAA scoreboard API
    vb_week_df = pd.DataFrame()
    for date in week_dates:
        year = date.strftime('%Y')
        month = date.strftime('%m')
        day = date.strftime('%d')
        vb_url = ('https://ncaa-api.henrygd.me/scoreboard/volleyball-women/d1/' +
                  year + '/' + month + '/' + day + '/all-conf')
        response = requests.get(vb_url)

        if response.status_code == 200:
            data = response.json()
        else:
            print(f"Error: {response.status_code}")

        # Parse and clean NCAA games data
        vb_df = ncaa_parse(data, league=league, level=vb_level, mult=vb_mult, sport='🏐 Volleyball')

        # Filter - only include matchups involving at least one Top 25 team
        vb_df = vb_df.loc[(vb_df['game_home_rank'] <= 25) | (vb_df['game_away_rank'] <= 25)]

        # Merge with Massey VB ranking data
        vb_df = pd.merge(vb_df, vb_ranks, how='left', left_on='Team (Massey VB)_away', right_on='Team')
        vb_df = pd.merge(vb_df, vb_ranks, how='left', left_on='Team (Massey VB)_home', right_on='Team',
                         suffixes=('_away2', '_home2'))

        # Merge with rank contribution data
        vb_df = pd.merge(vb_df, contrib, how='left', left_on='Rank_away2', right_on='Rank')
        vb_df = pd.merge(vb_df, contrib, how='left', left_on='Rank_home2', right_on='Rank', suffixes=('_away3', '_home3'))

        # Merge with TV data to pull in broadcast data
        tv_data_vb = tv_data.loc[tv_data['league'] == 'CVB']
        if len(tv_data_vb) > 0:
            vb_df['index'] = (vb_df['Team (Full)_away'] + vb_df['Team (Full)_home'] +
                              vb_df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) +
                              vb_df['Start Time (ET)'].apply(
                                  lambda x: str(int(pd.to_datetime(x).strftime('%I:%M %p')[:2])) if pd.notna(x) else '0'))
            vb_df = pd.merge(vb_df, tv_data_vb, how='left', on='index')
            vb_df['Broadcast'] = vb_df['broadcaster_1']

        # Calculate excitement ranking
        vb_df['Contribution_home3'] = vb_df['Contribution_home3'] / 100.0
        vb_df['Contribution_away3'] = vb_df['Contribution_away3'] / 100.0
        vb_df['rank_contrib_total'] = vb_df['Contribution_home3'] + vb_df['Contribution_away3']
        vb_df['rank_contrib_diff'] = 1 - abs(vb_df['Contribution_home3'] - vb_df['Contribution_away3'])
        vb_df['bonus'] = vb_df['like_dislike_vb_home'] + vb_df['like_dislike_vb_away']
        vb_df['Total'] = (vb_df['League Level Mult'] * vb_df['rank_contrib_total'] *
                             vb_df['rank_contrib_diff'] + vb_df['bonus']) * 0.6

        # Add daily scores to weekly score database
        vb_week_df = pd.concat([vb_week_df, vb_df])

    # Output (to add broadcast data)
    vb_week_df.to_csv('vb_df_week' + week + '.csv')

    # Sort and simplify output for display
    vb_week_df = vb_week_df.sort_values('Total', ascending=False)
    show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Total']
    vb_week_df = vb_week_df[show_cols]

#======================================================================================================================#
#  NCAA FOOTBALL DATA PARSING
#======================================================================================================================#

# Pre-event rankings
if run == 'pre':
    # Read in data from API
    url = 'https://ncaa-api.henrygd.me/scoreboard/football/fbs/2025/' + week + '/all-conf'
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
    else:
        print(f"Error: {response.status_code}")

    # Parse and clean NCAA games data
    fb_df = ncaa_parse(data, league=league, level=fb_level, mult=fb_mult, sport='🏈 Football')

    # Merge with rank contributions data
    fb_df = pd.merge(fb_df, contrib, how='left', left_on='Rank_away', right_on='Rank')
    fb_df = pd.merge(fb_df, contrib, how='left', left_on='Rank_home', right_on='Rank',
                        suffixes=('_away2', '_home2'))

    # Merge with odds data (from Odds API)
    fb_df = pd.merge(fb_df, odds_data, how='left', left_on='Team (Odds API)_away', right_on='away_team')
    fb_df = fb_df.rename(columns={'h2h_home_avg': 'home_odds_pre'})

    # # Convert American odds to fractional percentages
    # fb_df.loc[fb_df['h2h_home_avg'] > 0, 'home_odds_pre'] =  100 / (fb_df['h2h_home_avg'] + 100)
    # fb_df.loc[fb_df['h2h_home_avg'] <= 0, 'home_odds_pre'] = (-fb_df['h2h_home_avg'] / (-fb_df['h2h_home_avg'] + 100))
    fb_df['away_odds_pre'] = 1 - fb_df['home_odds_pre']

    # Merge with TV data to pull in broadcast data
    tv_data_fb = tv_data.loc[tv_data['league'] == 'CFB']
    if len(tv_data_fb) > 0:
        fb_df['index'] = (fb_df['Team (Full)_away'] + fb_df['Team (Full)_home'] +
                          fb_df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) +
                          fb_df['Start Time (ET)'].apply(
                              lambda x: str(int(pd.to_datetime(x).strftime('%I:%M %p')[:2])) if pd.notna(x) else '0'))
        fb_df = pd.merge(fb_df, tv_data_fb, how='left', on='index')
        fb_df['Broadcast'] = fb_df['broadcaster_1']

    # Static contributions to rank - calculate pre-event
    fb_df['Contribution_home2'] = fb_df['Contribution_home2'] / 100.0
    fb_df['Contribution_away2'] = fb_df['Contribution_away2'] / 100.0
    fb_df['rank_contrib_total'] = fb_df['Contribution_home2'] + fb_df['Contribution_away2']
    fb_df['rank_contrib_diff'] = 1 - abs(fb_df['Contribution_home2'] - fb_df['Contribution_away2'])
    fb_df['bonus'] = fb_df['like_dislike_fb_home'] + fb_df['like_dislike_fb_away']

    # Dynamic contributions to excitement rank - needed for pre-event calculation
    fb_df['per_diff_pre'] = abs(fb_df['home_odds_pre'] - fb_df['away_odds_pre'])
    fb_df['Total'] = (fb_df['League Level Mult'] * fb_df['rank_contrib_total'] *
                         fb_df['rank_contrib_diff'] + fb_df['bonus']) * (1 - fb_df['per_diff_pre'])

   # Save output (to add broadcast data and for use in live calculations later)
    fb_df.to_csv('ncaaf_pre.csv')

    # Simplify data for dashboard display
    fb_df = fb_df.sort_values('Total', ascending=False)
    show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Total']
    fb_df = fb_df[show_cols]

elif run == 'live':
    # Read in data - from pre-event cleaned dataset - and merge with updated odds data
    startData = pd.read_csv('ncaaf_pre.csv')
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
    # Set default variables
    odds_data_mlb['Level'] = mlb_level
    odds_data_mlb['League'] = league_mlb
    odds_data_mlb['League Level Mult'] = mlb_mult
    odds_data_mlb['Sport'] = '⚾ Baseball'
    odds_data_mlb['Broadcast'] = ''

    # Clean data
    odds_data_mlb['Game'] = odds_data_mlb['away_team'] + ' @ ' + odds_data_mlb['home_team']
    odds_data_mlb['h2h_away_avg'] = 1 - odds_data_mlb['h2h_home_avg']

    # Convert timestamp to date and time
    odds_data_mlb['commence_time'] = pd.to_datetime(odds_data_mlb['commence_time'], utc=True)
    odds_data_mlb['commence_time_ET'] = odds_data_mlb['commence_time'].dt.tz_convert('US/Eastern')
    odds_data_mlb['commence_time'] = odds_data_mlb['commence_time'].dt.tz_convert('US/Mountain')
    odds_data_mlb['Date'] = odds_data_mlb['commence_time'].dt.date
    odds_data_mlb['Start Time (MT)'] = odds_data_mlb['commence_time']

    # Merge with MLB mapping to get ranks
    odds_data_mlb = pd.merge(odds_data_mlb, mlb_rank, how='left', left_on='home_team', right_on='Team')
    odds_data_mlb = pd.merge(odds_data_mlb, mlb_rank, how='left', left_on='away_team', right_on='Team',
                  suffixes=('_away', '_home'))

    # Merge with TV data to pull in broadcast data
    tv_data_mlb = tv_data.loc[tv_data['league'] == 'MLB']
    if len(tv_data_mlb) > 0:
        odds_data_mlb['index'] = (odds_data_mlb['Team2_home'] + odds_data_mlb['Team2_away'] +
                          odds_data_mlb['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) +
                          odds_data_mlb['commence_time_ET'].apply(
                              lambda x: str(int(pd.to_datetime(x).strftime('%I:%M %p')[:2])) if pd.notna(x) else '0'))
        odds_data_mlb = pd.merge(odds_data_mlb, tv_data_mlb, how='left', on='index')
        odds_data_mlb['Broadcast'] = odds_data_mlb['broadcaster_1']

    # Merge with rank contributions data
    odds_data_mlb = pd.merge(odds_data_mlb, contrib, how='left', left_on='Rank_away', right_on='Rank')
    odds_data_mlb = pd.merge(odds_data_mlb, contrib, how='left', left_on='Rank_home', right_on='Rank',
                     suffixes=('_away2', '_home2'))

    # Static contributions to rank - calculate pre-event
    odds_data_mlb['Contribution_home2'] = odds_data_mlb['Contribution_home2'] / 100.0
    odds_data_mlb['Contribution_away2'] = odds_data_mlb['Contribution_away2'] / 100.0
    odds_data_mlb['rank_contrib_total'] = odds_data_mlb['Contribution_home2'] + odds_data_mlb['Contribution_away2']
    odds_data_mlb['rank_contrib_diff'] = 1 - abs(odds_data_mlb['Contribution_home2'] - odds_data_mlb['Contribution_away2'])
    odds_data_mlb['bonus'] = odds_data_mlb['Bonus_home'] + odds_data_mlb['Bonus_away']

    # Dynamic contributions to excitement rank - needed for pre-event calculation
    odds_data_mlb['per_diff_pre'] = abs(odds_data_mlb['h2h_home_avg'] - odds_data_mlb['h2h_away_avg'])
    odds_data_mlb['Total'] = (odds_data_mlb['League Level Mult'] * odds_data_mlb['rank_contrib_total'] *
                         odds_data_mlb['rank_contrib_diff'] + odds_data_mlb['bonus']) * (1 - odds_data_mlb['per_diff_pre'])

    # Save output (to add broadcast data and for use in live calculations later)
    odds_data_mlb.to_csv('mlb_pre.csv')

    # Filter out non-nationally televised games (except for Brewers games) for display
    # odds_data_mlb = odds_data_mlb.loc[(odds_data_mlb['Game'].str.contains('Brewers')) |
    #                                   (~odds_data_mlb['Broadcast'].isnull()) & (odds_data_mlb['Broadcast'] != 'MLB.tv')]

    # Simplify data for dashboard display
    odds_data_mlb = odds_data_mlb.sort_values('Total', ascending=False)
    show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Total']
    odds_data_mlb = odds_data_mlb[show_cols]

if run == 'live':
    # Read in data - from pre-event cleaned dataset - and merge with live odds data
    mlb_df = pd.read_csv('mlb_pre.csv')
    mlb_df = pd.merge(mlb_df, odds_data_mlb[['id', 'h2h_home_avg']], how='left', on='id', suffixes = (None, '_live'))
    mlb_df = mlb_df.rename(columns={'h2h_home_avg_live': 'home_odds'})
    mlb_df['away_odds'] = 1 - mlb_df['home_odds']

    # Read in live event data and merge
    mlb_events = pd.read_csv('baseball_mlb_events.csv')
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
    # Set default variables
    wnba_df['Level'] = wnba_level
    wnba_df['League'] = league_wnba
    wnba_df['League Level Mult'] = wnba_mult
    wnba_df['Sport'] = '🏀 Basketball'
    wnba_df['Broadcast'] = ''

    # Clean data
    wnba_df['Game'] = wnba_df['away_team'] + ' @ ' + wnba_df['home_team']
    wnba_df['h2h_away_avg'] = 1 - wnba_df['h2h_home_avg']

    # Convert timestamp to date and time
    wnba_df['commence_time'] = pd.to_datetime(wnba_df['commence_time'], utc=True)
    wnba_df['commence_time_ET'] = wnba_df['commence_time'].dt.tz_convert('US/Eastern')
    wnba_df['commence_time'] = wnba_df['commence_time'].dt.tz_convert('US/Mountain')
    wnba_df['Date'] = wnba_df['commence_time'].dt.date
    wnba_df['Start Time (MT)'] = wnba_df['commence_time']

    # Merge with MLB mapping to get ranks
    wnba_df = pd.merge(wnba_df, wnba_rank, how='left', left_on='home_team', right_on='Team')
    wnba_df = pd.merge(wnba_df, wnba_rank, how='left', left_on='away_team', right_on='Team',
                  suffixes=('_away', '_home'))

    # Merge with TV data to pull in broadcast data
    tv_data_wnba = tv_data.loc[tv_data['league'] == 'WNBA']
    print()
    if len(tv_data_wnba) > 0:
        wnba_df['index'] = (wnba_df['Team_home'] + wnba_df['Team_away'] +
                          wnba_df['Date'].apply(lambda x: pd.to_datetime(x).strftime('%m/%d/%Y')) +
                          wnba_df['commence_time_ET'].apply(
                              lambda x: str(int(pd.to_datetime(x).strftime('%I:%M %p')[:2])) if pd.notna(x) else '0'))
        wnba_df = pd.merge(wnba_df, tv_data_wnba, how='left', on='index')
        wnba_df['Broadcast'] = wnba_df['broadcaster_1']

    # Filter out non-nationally televised games
    wnba_df = wnba_df.loc[~wnba_df['Broadcast'].isnull()]

    # Merge with rank contributions data
    wnba_df = pd.merge(wnba_df, contrib, how='left', left_on='Rank_away', right_on='Rank')
    wnba_df = pd.merge(wnba_df, contrib, how='left', left_on='Rank_home', right_on='Rank',
                     suffixes=('_away2', '_home2'))

    # Static contributions to rank - calculate pre-event
    wnba_df['Contribution_home2'] = wnba_df['Contribution_home2'] / 100.0
    wnba_df['Contribution_away2'] = wnba_df['Contribution_away2'] / 100.0
    wnba_df['rank_contrib_total'] = wnba_df['Contribution_home2'] + wnba_df['Contribution_away2']
    wnba_df['rank_contrib_diff'] = 1 - abs(wnba_df['Contribution_home2'] - wnba_df['Contribution_away2'])
    wnba_df['bonus'] = wnba_df['Bonus_home'] + wnba_df['Bonus_away']

    # Dynamic contributions to excitement rank - needed for pre-event calculation
    wnba_df['per_diff_pre'] = abs(wnba_df['h2h_home_avg'] - wnba_df['h2h_away_avg'])
    wnba_df['Total'] = (wnba_df['League Level Mult'] * wnba_df['rank_contrib_total'] *
                         wnba_df['rank_contrib_diff'] + wnba_df['bonus']) * (1 - wnba_df['per_diff_pre'])

    # Save output (to add broadcast data and for use in live calculations later)
    wnba_df.to_csv('wnba_pre.csv')

    # Simplify data for dashboard display
    wnba_df = wnba_df.sort_values('Total', ascending=False)
    show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Total']
    wnba_df = wnba_df[show_cols]

#======================================================================================================================#
#  MERGING SPORT DATA AND DASHBOARD DISPLAY
#======================================================================================================================#

# Set colormap
colors =['dimgray', 'darkgreen']
gra_gre = LinearSegmentedColormap.from_list("GrayToGreen", colors)

# Create Streamlit dashboard
st.set_page_config(page_title='NCAA Scoreboard - Week ' + week, layout='wide')
st.title("NCAA – Scoreboard")

# Concatenate volleyball and football games data and sort
if run == 'pre':
    games_df = pd.concat([fb_df, vb_week_df, odds_data_mlb, wnba_df])
    print(games_df[['Game', 'Start Time (MT)']])
    games_df = games_df.sort_values('Total', ascending=False)

    # Create ability to show matches by day
    games_df['Date'] = pd.to_datetime(games_df['Date'], format='mixed').dt.date
    available_dates = sorted([d for d in games_df["Date"].dropna().unique()])
    default_date = date.today()
    if not available_dates:
        st.warning("No dates found in the data.")
    else:
        default_date = min(max(datetime.now().date(), available_dates[0]), available_dates[-1])
        selected_date = st.date_input(
            "Select a date:",
            value=default_date,
            min_value=min(available_dates),
            max_value=max(available_dates)
        )

        filtered_df = games_df[games_df["Date"] == selected_date]

        if filtered_df.empty:
            st.info(f"No matches scheduled for {selected_date}.")
        else:
            styled = filtered_df.reset_index(drop=True).style.background_gradient(subset=['Total'], cmap=gra_gre)
            st.dataframe(styled, width='stretch',
                         column_config={'Start Time (MT)': st.column_config.DatetimeColumn("Start Time (MT)",
                                                                                           format='h:mm a',
                                                                                           timezone='US/Mountain')})

if run == 'live':
    games_df = pd.concat([fb_df, mlb_df])
    games_df = games_df.sort_values('Live', ascending=False)

    styled = games_df.reset_index(drop=True).style.background_gradient(subset=['Live'], cmap=gra_gre)
    st.dataframe(styled, width='stretch')
