import requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime
from zoneinfo import ZoneInfo

games_df = pd.read_csv('test2.csv')
# games_df['home_odds_start'] = games_df['home_odds_start'].str.rstrip('%').astype('float') / 100.0
# games_df['away_odds_start'] = games_df['away_odds_start'].str.rstrip('%').astype('float') / 100.0
games_df['Contribution_home2'] = games_df['Contribution_home2'] / 100.0
games_df['Contribution_away2'] = games_df['Contribution_away2'] / 100.0
games_df['rank_contrib_total'] = games_df['Contribution_home2'] + games_df['Contribution_away2']
games_df['rank_contrib_diff'] = 1 - abs(games_df['Contribution_home2'] - games_df['Contribution_away2'])
games_df['per_diff'] = abs(games_df['home_odds_start'] - games_df['away_odds_start'])
games_df['bonus'] = games_df['like_dislike_home'] + games_df['like_dislike_away']
games_df['Total'] = (games_df['League Level Mult'] * games_df['rank_contrib_total'] *
                     games_df['rank_contrib_diff'] + games_df['bonus']) * (1 - games_df['per_diff'])

games_df.loc[games_df['away_odds_am_live'] > 0, 'away_odds_live'] =  100 / games_df['away_odds_am_live']
games_df.loc[games_df['away_odds_am_live'] <= 0, 'away_odds_live'] = (-games_df['away_odds_am_live'] /
                                                                     (-games_df['away_odds_am_live'] + 100))
games_df['home_odds_live'] = 1 - games_df['away_odds_live']
games_df['per_diff_live'] = abs(games_df['home_odds_live'] - games_df['away_odds_live'])
games_df.loc[games_df['home_odds_start'] > 0.5, 'upset'] = games_df['away_odds_live']
games_df.loc[games_df['home_odds_start'] <= 0.5, 'upset'] = games_df['home_odds_live']
games_df['game_per'] = games_df['Progress'].map({'FINAL': 0, '1ST': 0.25, '2ND': 0.5, 'HALF': 0.5, '3RD': 0.75,
                                                 '4TH': 1, 'OT': 1.25})
games_df['Live'] = (games_df['League Level Mult'] *
                    (games_df['rank_contrib_total'] * games_df['rank_contrib_diff'] + games_df['game_per'] *
                     (1-games_df['rank_contrib_total'] * games_df['rank_contrib_diff']) + games_df['bonus']) *
                    (1 - games_df['per_diff_live']) * (1 + (games_df['upset'] - 0.5)))
games_df.to_csv('games_df_test.csv')
games_df = games_df.sort_values('Live', ascending=False)

games_df['Game'] = games_df['Away'] + ' @ ' + games_df['Home']
games_df['Score'] = games_df['Away Score'].astype('Int64').astype(str) + '-' + games_df['Home Score'].astype('Int64').astype(str)
games_df['Clock'] = games_df['Progress'] + ' ' + games_df['Clock'].astype(str)

show_cols = ['Date', 'Start Time (MT)', 'Broadcast', 'Clock', 'Game', 'Score', 'Total', 'Live']
games_df = games_df[show_cols]

st.set_page_config(page_title='NCAA Football (FBS)', layout='wide')
st.title("🏈 NCAA Football (FBS) – Scoreboard")
st.dataframe(games_df.reset_index(drop=True), use_container_width=True)
