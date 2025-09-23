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
        broadcasts.extend([x.strip() for x in full_text.split(',') if x.strip()])
    # Capture text outside networkfcolor (e.g., after a Canadian flag or separator)
    tail_text = ' '.join(game.stripped_strings)
    # Find anything after pipes | or flags that looks like a network name (letters only)
    extras = re.findall(r'\|\s*([A-Za-z0-9+& ]{2,})', tail_text)
    for e in extras:
        if e.strip() not in broadcasts:
            broadcasts.append(e.strip())
    # Handle TSN or other standalone networks outside parentheses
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
        # Remove only game number parentheses, not team name ones
        text_no_games = re.sub(r'\(Game\s*\d+\)', '', text_no_ranks)
        # Remove only trailing parenthetical groups at the end of the string
        text_no_broadcasts = re.sub(r'\([^)]*\)\s*$', '', text_no_games)

        print(text_no_ranks, text_no_games, text_no_broadcasts)

        parts = text_no_broadcasts.split('vs.')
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
print(df)
df.to_csv('broadcast_data.csv')
end

soup = BeautifulSoup(page_source, 'html.parser')
games = soup.select("p.game-entry")
for game in games:
    text = game.get_text()
    print(text)
    print('\n')
end
rows = soup.select("div.gamestodaylist")

for row in rows:
    print(row.get_text())


# print(rows)
end

teams = []
ranks = []

for row in rows:
    # Find team: first <a> inside the fteam cell
    team_cell = row.select_one("td.fteam a")
    team = team_cell.get_text(strip=True) if team_cell else None

    # Rank: prefer the direct text node (exclude child <div.detail>)
    rank = None
    rank_cell = row.select_one("td.frank.sorted")
    if rank_cell:
        # get direct text node only (recursive=False)
        direct_text = rank_cell.find(text=True, recursive=False)
        if direct_text:
            rank = direct_text.strip()
        else:
            # fallback: put a separator between pieces then take first token
            rank = rank_cell.get_text(" ", strip=True).split()[0]

    # normalize to leading digits (in case of weird characters)
    if rank:
        m = re.search(r'\d+', rank)
        rank = m.group(0) if m else rank

    if team and rank:
        teams.append(team)
        ranks.append(rank)

df = pd.DataFrame({"Team": teams, "Rank": ranks})
df.to_csv("volleyball_rankings.csv", index=False)
# df.to_json("volleyball_rankings.json", orient="records", indent=2)

print(df.head())