from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
import re
from datetime import datetime

import time, os, glob, pandas as pd, numpy as np

def _remove_trailing_parenthetical_after_vs(s: str) -> str:
    """
    If the string contains 'vs'/'vs.' remove the trailing parenthetical group
    that starts after the 'vs' token and that is balanced to the end (handles nested parens).
    If no such parenthetical group is found, return the original string.
    """
    vs_match = re.search(r'\bvs\.?\b', s, flags=re.I)
    if not vs_match:
        return s

    vs_pos = vs_match.start()

    # find '(' positions that occur after the 'vs' token
    open_positions = [i for i, ch in enumerate(s) if ch == '(' and i > vs_pos]

    for pos in open_positions:
        cnt = 0
        for ch in s[pos:]:
            if ch == '(':
                cnt += 1
            elif ch == ')':
                cnt -= 1
        # if the substring from pos to end is balanced (cnt == 0), it's the parenthetical group we want to remove
        if cnt == 0:
            return s[:pos].strip()

    return s

driver = webdriver.Chrome()
url = "https://www.sportsmediawatch.com/sports-on-tv-today-games-time-channel/"
driver.get(url)

try:
    WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, 'SHCtableleft')))
except:
    print('Element not found or timed out.')

page_source = driver.page_source
driver.quit()

soup = BeautifulSoup(page_source, 'html.parser')
games = soup.find_all('p', class_='game-entry')

all_games = []
for game in games:
    text = ' '.join(game.stripped_strings)

    # --- League ---
    league = game.get('data-league')

    # --- Time ---
    m = re.search(r'(\d{1,2}:\d{2}\s*(?:am|pm)?)', game.text, re.I)
    time_text = m.group(1) if m else None

    # --- Broadcasts ---
    network_span = game.find('span', class_='networkfcolor')
    broadcasts = []
    if network_span:
        # Join all child strings into one before splitting
        full_text = ' '.join(network_span.stripped_strings)
        # Collapse multiple spaces
        full_text = re.sub(r'\s+', ' ', full_text)
        # Split only on commas (not spaces or tags)
        raw_broadcasts = [x.strip() for x in full_text.split(',') if x.strip()]
        # Remove anything after a dash
        broadcasts.extend(re.sub(r'\s*-\s.*', '', b).strip() for b in raw_broadcasts)

    # Capture text outside networkfcolor (e.g., after a Canadian flag or separator)
    tail_text = ' '.join(game.stripped_strings)
    # Find anything after pipes | or flags that looks like a network name (letters only)
    extras = re.findall(r'\|\s*([A-Za-z0-9+& ]{2,})', tail_text)
    for e in extras:
        cleaned = re.sub(r'\s*-\s.*', '', e).strip()
        if cleaned and cleaned not in broadcasts:
            broadcasts.append(cleaned)

    # Handle TSN or other known standalone networks outside parentheses
    for keyword in ['TSN']:
        if keyword in game.text and keyword not in broadcasts:
            broadcasts.append(keyword)

    if "vs." in text:
        # --- Team Names ---
        # Clone the tag to avoid modifying the original
        g_copy = BeautifulSoup(str(game), 'html.parser')
        for badge in g_copy.find_all('span', class_='smw-rank-badge'):
            badge.decompose()  # remove rank badges completely
        text_no_ranks = g_copy.get_text()

        # Remove (Game #)
        text_cleaned = re.sub(r'\(Game\s*\d+\)', '', text_no_ranks)
        text_cleaned = _remove_trailing_parenthetical_after_vs(text_cleaned)
        # # Remove trailing parentheses groups (broadcasters) at the very end
        # text_cleaned = re.sub(r'\([^)]*\)\s*$', '', text_cleaned).strip()
        # # Remove only game number parentheses, not team name ones
        # text_cleaned = re.sub(r'\(Game\s*\d+\)', '', text_cleaned)
        # # Remove only trailing parenthetical groups at the end of the string
        # text_no_broadcasts = re.sub(r'\([^)]*\)\s*$', '', text_cleaned)

        parts = text_cleaned.split('vs.')
        if len(parts) == 2:
            team1_name = parts[0].split('-')[-1].split(':')[-1].strip()
            team2_name = parts[1].strip()
        else:
            team1_name, team2_name = None, None

        # --- Stage ---
        stage_span = game.find('span', class_='bold')
        stage = stage_span.text.strip() if stage_span else None

        # --- Seeds ---
        seeds = [s.text.strip() for s in game.find_all('span', class_='smw-rank-badge')]
        team1_seed = int(seeds[0]) if len(seeds) > 0 and seeds[0].isdigit() else None
        team2_seed = int(seeds[1]) if len(seeds) > 1 and seeds[1].isdigit() else None

        # --- Game number ---
        game_num_match = re.search(r'\(Game (\d+)\)', game.text)
        game_num = int(game_num_match.group(1)) if game_num_match else None

        all_games.append({
            'time': time_text,
            'league': league,  # pulled directly from data-league
            'tournament': None,
            'stage': stage,
            'game_number': game_num,
            'team1_seed': team1_seed,
            'team1_name': team1_name,
            'team2_seed': team2_seed,
            'team2_name': team2_name,
            'broadcasts': broadcasts
        })

    else:
        tournament_league_matches = re.findall(r'([A-Za-z\s]+?)\s*\((ATP|WTA)\)', text)
        stage_matches = re.findall(r'\((?:ATP|WTA)\)\s*([A-Za-z0-9\s]+?)(?:\(|$)', text)

        for i, (tournament, league) in enumerate(tournament_league_matches):
            # Stage extraction with fallback
            if i < len(stage_matches) and stage_matches[i].strip():
                stage = stage_matches[i].strip()
            else:
                stage_search = re.search(r'\(' + league + r'\)\s*([A-Za-z0-9\s]+?)(?:\(|$)', text)
                stage = stage_search.group(1).strip() if stage_search else None

            # Remove "Singles" or "Doubles" prefix
            if stage:
                stage = re.sub(r'^(Singles|Doubles)\s+', '', stage, flags=re.IGNORECASE)

            all_games.append({
                'time': time_text,
                'league': league,
                'stage': stage,
                'team1_name': None,
                'team2_name': None,
                'team1_seed': None,
                'team2_seed': None,
                'game_number': None,
                'tournament': tournament.strip(),
                'broadcasts': broadcasts
            })

df = pd.DataFrame(all_games)
df = df.join(df.pop('broadcasts').apply(pd.Series).rename(
    columns=lambda x: f"broadcaster_{x+1}"
))
df['Date1'] = datetime.today().strftime('%m/%d/%Y')
df['index'] = (df['team1_name'] + df['team2_name'] + df['Date1'] +
                    df['time'].apply(lambda x: str(int(pd.to_datetime(x).strftime('%I:%M %p')[:2]))))
print(df)
df.to_csv('broadcast_data.csv')
