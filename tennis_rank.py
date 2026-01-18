from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
import re
import unicodedata
import time, os, glob, pandas as pd, numpy as np


def remove_diacritics(text):
    nfkd_form = unicodedata.normalize('NFKD', text)
    return "".join([c for c in nfkd_form if not unicodedata.category(c) == 'Mn'])


def scrape_tennis_rank(url):
    driver = webdriver.Chrome()
    driver.get(url)

    try:
        WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, 'u868')))
    except:
        print('Element not found or timed out.')

    page_source = driver.page_source
    driver.quit()

    soup = BeautifulSoup(page_source, 'html.parser')

    # Find the table that contains ranking rows
    ranking_table = soup.select_one('table[id^="u"]')
    tbody = ranking_table.find("tbody")
    rows = tbody.find_all("tr")

    data = []
    for row in rows:
        cells = row.find_all("td")

        if len(cells) < 6:
            continue

        # Cells by meaning (verified from your HTML snippet)
        rank = cells[0].get_text(strip=True)
        player = cells[2].get_text(strip=True)
        age = cells[3].get_text(strip=True)
        country = cells[4].get_text(strip=True)
        points = cells[5].get_text(strip=True)
        move = cells[6].get_text(strip=True) if len(cells) > 6 else ""

        data.append({
            "Rank": rank,
            "Player": player,
            "Age": age,
            "Country": country,
            "Points": points,
            "Move": move,
        })


    data_df = pd.DataFrame(data)
    data_df['Player'] = data_df['Player'].apply(remove_diacritics)

    return data_df


# atp_rank = scrape_tennis_rank("https://live-tennis.eu/en/official-atp-ranking")
# atp_rank.to_csv('atp_rankings.csv')
# print(atp_rank)
# end
wta_rank = scrape_tennis_rank("https://live-tennis.eu/en/official-wta-ranking")
wta_rank.to_csv('wta_rankings.csv')
print(wta_rank)
end
    # # Find team: first <a> inside the fteam cell
    # team_cell = row.select_one("td.fteam a")
    # team = team_cell.get_text(strip=True) if team_cell else None
    #
    # # Rank: prefer the direct text node (exclude child <div.detail>)
    # rank = None
    # rank_cell = row.select_one("td.frank.sorted")
    # if rank_cell:
    #     # get direct text node only (recursive=False)
    #     direct_text = rank_cell.find(text=True, recursive=False)
    #     if direct_text:
    #         rank = direct_text.strip()
    #     else:
    #         # fallback: put a separator between pieces then take first token
    #         rank = rank_cell.get_text(" ", strip=True).split()[0]
    #
    # # normalize to leading digits (in case of weird characters)
    # if rank:
    #     m = re.search(r'\d+', rank)
    #     rank = m.group(0) if m else rank
    #
    # if team and rank:
    #     teams.append(team)
    #     ranks.append(rank)

df = pd.DataFrame({"Team": teams, "Rank": ranks})
df.to_csv("volleyball_rankings.csv", index=False)
# df.to_json("volleyball_rankings.json", orient="records", indent=2)

print(df.head())