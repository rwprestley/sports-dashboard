# download_massey_csv_and_extract.py
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
import re

import time, os, glob, pandas as pd, numpy as np

driver = webdriver.Chrome()
url = "https://masseyratings.com/cvol/ncaa-d1/ratings"
driver.get(url)

try:
    WebDriverWait(driver, 10).until(EC.presence_of_element_located((By.ID, 'SHCtableleft')))
except:
    print('Element not found or timed out.')

page_source = driver.page_source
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

# table = soup.find("table", {"id": "SHCtable"})  # Adjust if needed
#
# # Extract only rank and team name
# ranks = []
# teams = []
# for row in table.find_all("tr")[2:]:  # Skip header and footer rows
#     print(row)
#     cells = row.find_all("td")
#     for j in np.arange(0, len(cells)):
#         print(cells[j].get_text(strip=True))
#     end
#     if len(cells) >= 2:
#         rank = cells[0].get_text(strip=True)   # First column = Rank
#         team = cells[1].get_text(strip=True)   # Second column = Team Name
#         ranks.append(rank)
#         teams.append(team)
#
# # Create DataFrame
# df = pd.DataFrame({"Rank": ranks, "Team": teams})
# print(df)
