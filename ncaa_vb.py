import requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo

ncaa = pd.read_csv('ncaa_map.csv')
contrib = pd.read_csv('rank_contribution.csv')
vb_ranks = pd.read_csv('volleyball_rankings.csv')

from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd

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

    # Remove trailing ' ET'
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

week = '05'
week_dates = pd.date_range(date(2025, 9, 22), date(2025, 9, 28), freq='d')
vb_week_df = pd.DataFrame()
for date in week_dates:
    year = date.strftime('%Y')
    month = date.strftime('%m')
    day = date.strftime('%d')
    vb_url = 'https://ncaa-api.henrygd.me/scoreboard/volleyball-women/d1/' + year + '/' + month + '/' + day + '/all-conf'
    response = requests.get(vb_url)

    if response.status_code == 200:
        data = response.json()
    else:
        print(f"Error: {response.status_code}")

    vb = data.get("games", [])
    vb_df = pd.json_normalize(vb, sep='_', record_prefix='game_')
    away_conf_df = vb_df['game_away_conferences'].apply(flatten)
    home_conf_df = vb_df['game_home_conferences'].apply(flatten)
    away_conf_df = pd.DataFrame(away_conf_df.tolist())
    home_conf_df = pd.DataFrame(home_conf_df.tolist())
    away_conf_df = away_conf_df.add_suffix('_away')
    home_conf_df = home_conf_df.add_suffix('_home')
    vb_df = pd.concat([vb_df.drop(columns=['game_away_conferences', 'game_home_conferences']), away_conf_df, home_conf_df], axis=1)

    vb_df = pd.merge(vb_df, ncaa, how='left', left_on='game_away_names_seo', right_on='Team (NCAA)')
    vb_df = pd.merge(vb_df, ncaa, how='left', left_on='game_home_names_seo', right_on='Team (NCAA)', suffixes=('_away', '_home'))
    vb_df = pd.merge(vb_df, vb_ranks, how='left', left_on='Team (Massey VB)_away', right_on='Team')
    vb_df = pd.merge(vb_df, vb_ranks, how='left', left_on='Team (Massey VB)_home', right_on='Team', suffixes=('_away2', '_home2'))

    vb_df['Level'] = 'Regular Season'
    vb_df['League Level Mult'] = 4
    vb_df['game_home_rank'] = vb_df['game_home_rank'].replace('', np.nan).astype(float)
    vb_df['game_away_rank'] = vb_df['game_away_rank'].replace('', np.nan).astype(float)

    # power_confs = ['Big Ten', 'Big 12', 'SEC', 'ACC']
    # mid_confs = ['American', 'Big East']
    # vb_df.loc[(vb_df['game_home_rank'].isnull()) & (vb_df['0_conferenceName_home'].isin(power_confs)), 'game_home_rank'] = 50
    # vb_df.loc[(vb_df['game_home_rank'].isnull()) & (~vb_df['0_conferenceName_home'].isin(power_confs)), 'game_home_rank'] = 100
    # vb_df.loc[(vb_df['game_away_rank'].isnull()) & (vb_df['0_conferenceName_away'].isin(power_confs)), 'game_away_rank'] = 50
    # vb_df.loc[(vb_df['game_away_rank'].isnull()) & (~vb_df['0_conferenceName_away'].isin(power_confs)), 'game_away_rank'] = 100

    vb_df = pd.merge(vb_df, contrib, how='left', left_on='Rank_away2', right_on='Rank')
    vb_df = pd.merge(vb_df, contrib, how='left', left_on='Rank_home2', right_on='Rank', suffixes=('_away3', '_home3'))

    vb_df = vb_df.loc[(vb_df['game_home_rank'] <= 25) | (vb_df['game_away_rank'] <= 25)]
    # vb_df.loc[vb_df['game_home_rank'] > 25, 'game_home_rank'] = np.nan
    # vb_df.loc[vb_df['game_away_rank'] > 25, 'game_away_rank'] = np.nan

    vb_df['Away'] = vb_df['game_away_names_short']
    vb_df.loc[vb_df['game_away_rank'].notnull(), 'Away'] = (vb_df['game_away_names_short'].astype(str) + ' [' + vb_df['game_away_rank'].astype('Int64').astype(str) + ']')
    vb_df['Home'] = vb_df['game_home_names_short']
    vb_df.loc[vb_df['game_home_rank'].notnull(), 'Home'] = vb_df['game_home_names_short'].astype(str) + ' [' + vb_df['game_home_rank'].astype('Int64').astype(str) + ']'
    vb_df = vb_df.rename(columns={'game_away_description': 'Away Record', 'game_home_description': 'Home Record',
                                            'game_startTime': 'Start Time', 'game_finalMessage': 'Progress',
                                            'game_home_score': 'Home Score', 'game_away_score': 'Away Score',
                                            'game_startDate': 'Date', 'game_contestClock': 'Clock'})
    vb_df['Away Record'] = vb_df['Away Record'].str[1:-1]
    vb_df['Home Record'] = vb_df['Home Record'].str[1:-1]


    vb_df['Start Time (ET)'] = vb_df['Start Time'].apply(parse_et_time_safe)
    vb_df['Start Time (MT)'] = vb_df['Start Time (ET)'].apply(
        lambda x: x.astimezone(ZoneInfo('US/Mountain')) if pd.notna(x) else pd.NaT)
    vb_df['Start Time (MT)'] = vb_df['Start Time (MT)'].apply(
        lambda x: x.strftime('%I:%M %p') if pd.notna(x) else 'TBA')

    vb_df['Game'] = vb_df['Away'] + ' @ ' + vb_df['Home']
    vb_df['Away Score'] = vb_df['Away Score'].replace({'': np.nan})
    vb_df['Home Score'] = vb_df['Home Score'].replace({'': np.nan})
    vb_df['Score'] = vb_df['Away Score'].astype('Int64').astype(str) + '-' + vb_df['Home Score'].astype(
        'Int64').astype(str)

    # Static contributions to rank - calculate pre-event
    vb_df['Contribution_home3'] = vb_df['Contribution_home3'] / 100.0
    vb_df['Contribution_away3'] = vb_df['Contribution_away3'] / 100.0
    vb_df['rank_contrib_total'] = vb_df['Contribution_home3'] + vb_df['Contribution_away3']
    vb_df['rank_contrib_diff'] = 1 - abs(vb_df['Contribution_home3'] - vb_df['Contribution_away3'])
    vb_df['bonus'] = vb_df['like_dislike_vb_home'] + vb_df['like_dislike_vb_away']

    # Dynamic contributions to rank - needed for pre-event calculation
    # vb_df['per_diff_pre'] = abs(vb_df['home_odds_pre'] - vb_df['away_odds_pre'])
    vb_df['Total'] = (vb_df['League Level Mult'] * vb_df['rank_contrib_total'] *
                         vb_df['rank_contrib_diff'] + vb_df['bonus']) * 0.6

    vb_week_df = pd.concat([vb_week_df, vb_df])

vb_week_df['Broadcast'] = ''
vb_week_df.to_csv('vb_df_week' + week + '.csv')
vb_week_df = vb_week_df.sort_values('Total', ascending=False)
vb_week_df['Sport'] = '🏐 Volleyball'
show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Total']
vb_week_df = vb_week_df[show_cols]
# print(vb_week_df)
#
# st.set_page_config(page_title='NCAA Volleyball Scores (Top 25) -  Week ' + week, layout='wide')
# st.title("🏐 NCAA Volleyball – Top 25 Scoreboard")
# st.dataframe(vb_week_df.reset_index(drop=True), use_container_width=True)
#
# end

run = 'pre' # 'live'
odds_data = pd.read_csv('odds_api_output_clean.csv')

if run == 'pre':
    url = 'https://ncaa-api.henrygd.me/scoreboard/football/fbs/2025/' + week + '/all-conf'
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
    else:
        print(f"Error: {response.status_code}")

    # df = pd.DataFrame(data)
    # df.to_csv('test1.csv')
    # end
    games = data.get("games", [])
    games_df = pd.json_normalize(games, sep='_', record_prefix='game_')
    games_df['Level'] = 'Regular Season'
    games_df['League Level Mult'] = 6.5
    games_df = pd.merge(games_df, ncaa, how='left', left_on='game_away_names_seo', right_on='Team (NCAA)')
    games_df = pd.merge(games_df, ncaa, how='left', left_on='game_home_names_seo', right_on='Team (NCAA)', suffixes=('_away', '_home'))
    games_df = pd.merge(games_df, contrib, how='left', left_on='Rank_away', right_on='Rank')
    games_df = pd.merge(games_df, contrib, how='left', left_on='Rank_home', right_on='Rank', suffixes=('_away2', '_home2'))
    games_df = pd.merge(games_df, odds_data, how='left', left_on='Team (Odds API)_away', right_on='away_team')
    games_df['game_home_rank'] = games_df['game_home_rank'].replace('', np.nan).astype(float)
    games_df['game_away_rank'] = games_df['game_away_rank'].replace('', np.nan).astype(float)
    # games_rank = games_df.loc[(games_df['game_home_rank'] <= 25) | (games_df['game_away_rank'] <= 25)]

    games_df['Away'] = games_df['game_away_names_short']
    games_df.loc[games_df['game_away_rank'].notnull(), 'Away'] = (games_df['game_away_names_short'].astype(str) + ' [' + games_df['game_away_rank'].astype('Int64').astype(str) + ']')
    games_df['Home'] = games_df['game_home_names_short']
    games_df.loc[games_df['game_home_rank'].notnull(), 'Home'] = games_df['game_home_names_short'].astype(str) + ' [' + games_df['game_home_rank'].astype('Int64').astype(str) + ']'
    games_df = games_df.rename(columns={'game_away_description': 'Away Record', 'game_home_description': 'Home Record',
                                        'game_startTime': 'Start Time', 'game_finalMessage': 'Progress',
                                        'game_home_score': 'Home Score', 'game_away_score': 'Away Score',
                                        'game_startDate': 'Date', 'game_contestClock': 'Clock'})
    games_df['Away Record'] = games_df['Away Record'].str[1:-1]
    games_df['Home Record'] = games_df['Home Record'].str[1:-1]
    # games_df.loc[games_df['Progress'].isnull(), 'Clock'] = ''

    # Update time to MT, in nice format for printing
    def parse_et_time_safe(time_str):
        """Parse 'HH:MM AM/PM ET' into datetime, handle NA or TBA."""
        # Handle missing or placeholder values
        if pd.isna(time_str) or str(time_str).strip().upper() in {"TBA", "NA", ""}:
            return pd.NaT  # Pandas-friendly missing datetime
        try:
            clean = str(time_str).replace(" ET", "")
            naive = datetime.strptime(clean, "%I:%M %p")
            today = pd.Timestamp.today().date()
            dt = datetime.combine(today, naive.time())
            return dt.replace(tzinfo=ZoneInfo("US/Eastern"))
        except ValueError:
            # Catch any unexpected formats
            return pd.NaT

    games_df['Start Time (ET)'] = games_df['Start Time'].apply(parse_et_time_safe)
    games_df['Start Time (MT)'] = games_df['Start Time (ET)'].apply(lambda x: x.astimezone(ZoneInfo('US/Mountain')) if pd.notna(x) else pd.NaT)
    games_df['Start Time (MT)'] = games_df['Start Time (MT)'].apply(lambda x: x.strftime('%I:%M %p') if pd.notna(x) else 'TBA')

    games_df['Game'] = games_df['Away'] + ' @ ' + games_df['Home']
    games_df['Away Score'] = games_df['Away Score'].replace({'': np.nan})
    games_df['Home Score'] = games_df['Home Score'].replace({'': np.nan})
    games_df['Score'] = games_df['Away Score'].astype('Int64').astype(str) + '-' + games_df['Home Score'].astype(
        'Int64').astype(str)
    games_df['Clock'] = games_df['Progress'] + ' ' + games_df['Clock'].astype(str)

    # Convert American odds to fractional percentages
    games_df.loc[games_df['h2h_avg'] > 0, 'away_odds_pre'] =  100 / (games_df['h2h_avg'] + 100)
    games_df.loc[games_df['h2h_avg'] <= 0, 'away_odds_pre'] = (-games_df['h2h_avg'] / (-games_df['h2h_avg'] + 100))
    games_df['home_odds_pre'] = 1 - games_df['away_odds_pre']

    # Static contributions to rank - calculate pre-event
    games_df['Contribution_home2'] = games_df['Contribution_home2'] / 100.0
    games_df['Contribution_away2'] = games_df['Contribution_away2'] / 100.0
    games_df['rank_contrib_total'] = games_df['Contribution_home2'] + games_df['Contribution_away2']
    games_df['rank_contrib_diff'] = 1 - abs(games_df['Contribution_home2'] - games_df['Contribution_away2'])
    games_df['bonus'] = games_df['like_dislike_fb_home'] + games_df['like_dislike_fb_away']

    # Dynamic contributions to rank - needed for pre-event calculation
    games_df['per_diff_pre'] = abs(games_df['home_odds_pre'] - games_df['away_odds_pre'])
    print(games_df[['Game', 'home_odds_pre', 'away_odds_pre', 'per_diff_pre', 'Contribution_home2', 'Contribution_away2', 'rank_contrib_diff']])
    games_df['Total'] = (games_df['League Level Mult'] * games_df['rank_contrib_total'] *
                         games_df['rank_contrib_diff'] + games_df['bonus']) * (1 - games_df['per_diff_pre'])
    games_df['Broadcast'] = ''
    games_df.to_csv('ncaaf_pre.csv')
    games_df = games_df.sort_values('Total', ascending=False)
    games_df['Sport'] = '🏈 Football'
    show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Total']
    games_df = games_df[show_cols]

elif run == 'live':
    # Read in data - from pre-event cleaned dataset
    startData = pd.read_csv('ncaaf_pre.csv')
    games_df = pd.merge(startData, odds_data, how='left', left_on='Team (Odds API)_away', right_on='away_team')

    # Convert American odds to fractional percentages
    games_df.loc[games_df['h2h_avg'] > 0, 'away_odds'] = 100 / (games_df['h2h_avg'] + 100)
    games_df.loc[games_df['h2h_avg'] <= 0, 'away_odds'] = (-games_df['h2h_avg'] / (-games_df['h2h_avg'] + 100))
    games_df['home_odds'] = 1 - games_df['away_odds']

    # Dynamic contributions to rank - needed for live calculation
    games_df['per_diff'] = abs(games_df['home_odds'] - games_df['away_odds'])
    games_df.loc[games_df['home_odds_pre'] > 0.5, 'upset'] = games_df['away_odds']
    games_df.loc[games_df['home_odds_pre'] <= 0.5, 'upset'] = games_df['home_odds']
    games_df['game_per'] = games_df['Progress'].map({'FINAL': 0, '1ST': 0.25, '2ND': 0.5, 'HALF': 0.5, '3RD': 0.75,
                                                     '4TH': 1, 'OT': 1.25})
    games_df['Live'] = (games_df['League Level Mult'] *
                        (games_df['rank_contrib_total'] * games_df['rank_contrib_diff'] + games_df['game_per'] *
                         (1-games_df['rank_contrib_total'] * games_df['rank_contrib_diff']) + games_df['bonus']) *
                        (1 - games_df['per_diff']) * (1 + (games_df['upset'] - 0.5)))
    # games_df.to_csv('games_df_test.csv')
    games_df = games_df.sort_values('Live', ascending=False)
    games_df['Sport'] = '🏈 Football'
    show_cols = ['Sport', 'Game', 'Date', 'Start Time (MT)', 'Broadcast', 'Clock', 'Game', 'Score', 'Total', 'Live']
    games_df = games_df[show_cols]


games_df = pd.concat([games_df, vb_week_df])
games_df = games_df.sort_values('Total', ascending=False)
st.set_page_config(page_title='NCAA Scoreboard - Week ' + week, layout='wide')
st.title("NCAA – Scoreboard")
styled = games_df.reset_index(drop=True).style.background_gradient(subset=['Total'], cmap='Greens')
st.dataframe(styled, use_container_width=True)

# col_keep = ['Date', 'Start Time (MT)', 'Away', 'Away Score', 'Home', 'Home Score', 'Progress', 'Clock',
#             'League Level Mult', 'Rank_away', 'Rank_home', 'like_dislike_home', 'like_dislike_away',
#             'Contribution_home2', 'Contribution_away2', 'game_gameState']
# games_rank = games_df[col_keep]

# games_rank = pd.merge(games_rank, startData[['Away', 'Broadcast', 'away_odds_am_start', 'away_odds_start_per',
#                                              'away_odds_start', 'home_odds_start', 'away_odds_am_live']], how='left', on='Away')
# games_rank.to_csv('test.csv')
end




# def flatten_json(nested_json, parent_key="", sep="_"):
#     """
#     Flatten nested JSON into a flat dict.
#     - Dicts: expanded into keys.
#     - Lists: indexed with numbers.
#     - Other values: stored directly.
#     """
#     items = []
#
#     if isinstance(nested_json, dict):
#         for k, v in nested_json.items():
#             new_key = f"{parent_key}{sep}{k}" if parent_key else k
#             if isinstance(v, (dict, list)):
#                 items.extend(flatten_json(v, new_key, sep=sep).items())
#             else:
#                 items.append((new_key, v))
#
#     elif isinstance(nested_json, list):
#         for i, v in enumerate(nested_json):
#             new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
#             if isinstance(v, (dict, list)):
#                 items.extend(flatten_json(v, new_key, sep=sep).items())
#             else:
#                 items.append((new_key, v))
#
#     else:  # base case (string, int, float, bool, None)
#         items.append((parent_key, nested_json))
#
#     return dict(items)
#
#
# def json_to_dataframe(data):
#     """Convert list of JSON objects into Pandas DataFrame"""
#     flat_data = [flatten_json(d) for d in data]
#     return pd.DataFrame(flat_data)
#
# df = json_to_dataframe(data)
# print(df)
