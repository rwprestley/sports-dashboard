import requests
import pandas as pd
from pathlib import Path
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
import io
import re

BASE = Path(__file__).parent


def fetch_espn_standings(sport, league):
    url = f"https://site.api.espn.com/apis/v2/sports/{sport}/{league}/standings"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if "children" in data:
        stats = {}
        for child in data["children"]:
            entry = child["standings"]["entries"]
            for row in entry:
                team_name = row["team"]["displayName"]
                stats[team_name] = {s["name"]: s.get("value") for s in row["stats"]}
                wins = stats[team_name].get("wins") or 0
                losses = stats[team_name].get("losses") or 0
                ties = stats[team_name].get("ties") or 0
                otLosses = stats[team_name].get("otLosses") or 0
                stats[team_name]["games"] = wins + losses + ties + otLosses

        stats_df = pd.DataFrame(stats).T.reset_index()
        cols_to_keep = {'index': 'Team', 'pointsFor': 'PF', 'pointsAgainst': 'PA', 'games': 'GP'}
        stats_df = stats_df[list(cols_to_keep.keys())].rename(columns=cols_to_keep)
        if (stats_df['GP'] == 0).any():
            raise ValueError("At least one team has 0 games played.")

        stats_df['diff_pg'] = (stats_df['PF'] - stats_df['PA']) / stats_df['GP']
        stats_df['Rank'] = stats_df['diff_pg'].rank(ascending=False, method='min').astype(int)
        stats_df.sort_values('Rank', ascending=True, inplace=True)

    else:
        raise ValueError("Data is missing or empty or no 'children' detected.")

    return stats_df

def fetch_tennis_ranking(tour):
    url = f"https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/rankings"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    if "rankings" in data:
        rows = []
        for ranking in data["rankings"]:
            for row in ranking['ranks']:
                rows.append({'Player': row['athlete']['displayName'],
                             'Rank': row['current']})

        stats_df = pd.DataFrame(rows)

        if len(stats_df) < 100:
            raise ValueError("Less than 100 ranking rows detected - check output.")
    else:
        raise ValueError("Data is missing or empty or no 'ranking' data detected.")

    return stats_df

def fetch_warren_nolan(gender, metric='net'):
    url = f"https://www.warrennolan.com/{gender}/2027/{metric}"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, 'html.parser')

    # # Find the table that contains ranking rows
    ranking_table = soup.select_one('table.stats-table')
    if ranking_table is None:
        raise ValueError("Data is missing or empty. ")
    df = pd.read_html(io.StringIO(str(ranking_table)))[0]
    df = df.rename(columns={'NET Rank': 'Rank'})

    if len(df) < 350:
        raise ValueError("Data appears truncated.")

    return df[['Team', 'Rank']]

def fetch_massey(url):
    driver = webdriver.Chrome()

    try:
        driver.get(url)
        WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, 'SHCtableleft')))
        page_source = driver.page_source
    finally:
        driver.quit()

    soup = BeautifulSoup(page_source, 'html.parser')
    rows = soup.select("tr.bodyrow")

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
            direct_text = rank_cell.find(string=True, recursive=False)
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
    df['Rank'] = df['Rank'].astype(int)

    if len(df) < 200:
        raise ValueError("Less than 200 rows - check output.")

    return df

def update_rank_file(path, new_df, key='Team', rank_col='Rank', allow_missing=False):
    path_df = pd.read_csv(path)
    col_order = path_df.columns.tolist()
    path_df = path_df.drop(columns=[rank_col])

    new_df = new_df.rename(columns={'Team': key, 'Rank': rank_col})
    df = path_df.merge(new_df[[key, rank_col]], on=key, how='left')
    df = df[col_order]
    df[rank_col] = df[rank_col].astype('Int64')
    df = df.sort_values(rank_col, ascending=True)

    if len(path_df) != len(df):
        raise ValueError("Input and output datasets are not the same length. Check merge.")

    if allow_missing:
        unmatched = set(new_df[key]) - set(path_df[key])
        if unmatched:
            raise ValueError(f"No match in {path.name} for: {sorted(unmatched)}")
    else:
        if df[rank_col].isna().any():
            raise ValueError("Rank data is missing for at least one team. Check name mapping.")

    return df


LEAGUES = [
    {'sport': 'baseball',
     'league': 'mlb',
     'fetch': lambda: fetch_espn_standings('baseball', 'mlb'),
     'path': BASE / 'mlb_rank.csv',
     'active': False
     },
    {'sport': 'basketball',
     'league': 'nba',
     'fetch': lambda: fetch_espn_standings('basketball', 'nba'),
     'path': BASE / 'nba_rank.csv',
     'active': True
     },
    {'sport': 'basketball',
     'league': 'ncaam',
     'fetch': lambda: fetch_warren_nolan('basketball', 'net'),
     'path': BASE / 'ncaa_map.csv',
     'allow_missing': True,
     'key': 'bb_rank_key',
     'rank_col': 'mbb_rank',
     'active': True
     },
    {'sport': 'basketball',
     'league': 'ncaaw',
     'fetch': lambda: fetch_warren_nolan('basketballw', 'net'),
     'path': BASE / 'ncaa_map.csv',
     'allow_missing': True,
     'key': 'bb_rank_key',
     'rank_col': 'wbb_rank',
     'active': True
     },
    {'sport': 'basketball',
     'league': 'wnba',
     'fetch': lambda: fetch_espn_standings('basketball', 'wnba'),
     'path': BASE / 'wnba_rank.csv',
     'active': False
     },
    {'sport': 'football',
     'league': 'ncaaf',
     'fetch': lambda: fetch_massey("https://masseyratings.com/cf2026/ncaa-d1/ratings"),
     'path': BASE / 'ncaa_map.csv',
     'key': 'Team (Massey FB)',
     'rank_col': 'Rank',
     'allow_missing': True,
     'active': False
     },
    {'sport': 'football',
     'league': 'nfl',
     'fetch': lambda: fetch_espn_standings('football', 'nfl'),
     'path': BASE / 'nfl_rank.csv',
     'active': True
     },
    {'sport': 'hockey',
     'league': 'nhl',
     'fetch': lambda: fetch_espn_standings('hockey', 'nhl'),
     'path': BASE / 'nhl_rank.csv',
     'active': True
     },
    {'sport': 'tennis',
     'league': 'atp',
     'fetch': lambda: fetch_tennis_ranking('atp'),
     'path': BASE / 'atp_rankings.csv',
     'key': 'Player',
     'mode': 'replace',
     'active': True,
    },
    {'sport': 'tennis',
     'league': 'wta',
     'fetch': lambda: fetch_tennis_ranking('wta'),
     'path': BASE / 'wta_rankings.csv',
     'key': 'Player',
     'mode': 'replace',
     'active': True,
     },
    {'sport': 'volleyball',
     'league': 'ncaawvb',
     'fetch': lambda: fetch_massey("https://masseyratings.com/cvol/ncaa-d1/ratings"),
     'path': BASE / 'volleyball_rankings.csv',
     'mode': 'replace',
     'active': False,
     }
]

if __name__ == "__main__":
    summary = []
    for lg in LEAGUES:
        if lg['active']:
            try:
                standings = lg['fetch']()
                key_col = lg.get('key', 'Team')
                rank_col = lg.get('rank_col', 'Rank')
                allow_missing = lg.get('allow_missing', False)

                if lg.get('mode') == 'replace':
                    ranks = standings
                else:
                    ranks = update_rank_file(lg['path'], standings,
                                             key=key_col, rank_col=rank_col, allow_missing=allow_missing)
                print(ranks[[key_col, rank_col]].head())
                ranks.to_csv(lg['path'], index=False)
                status = "OK"
            except Exception as e:
                print(f"An error occurred: {e}")
                status = f"Failed: {e}"
        else:
            status = "Skipped"
        summary.append({'league': lg['league'], 'status': status})

    print(pd.DataFrame(summary).to_string(index=False))
