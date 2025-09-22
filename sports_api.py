import requests
import pandas as pd
from requests.exceptions import HTTPError


next_cursor = None
event_data = []

headers = {
    'x-api-key': 'fb2640adfc124bf00e4ca1461fba3b49'
}
url = 'https://api.sportsgameodds.com/v2/events'

response = requests.get('https://api.sportsgameodds.com/v2/account/usage', headers=headers)
print(response.json())
end

while True:
    try:
        response = requests.get(url, headers=headers, params={
            'leagueID': 'NCAAF',
            'live': 'true',
            # 'startsAfter': '2025-09-17T06:00:00.000Z',
            # 'startsBefore': '2025-09-22T06:00:00.000Z',
            'limit': 50,
            'cursor': next_cursor
        })

        # response.raise_for_status()
        # print(response.status_code)
        # # if response.status_code != 204:
        # #     print(response.json())

        data = response.json()
        event_data.extend(data['events'])

        next_cursor = data.get('nextCursor')
        if not next_cursor:
            break

    except Exception as error:
        print(f'Error fetching events: {error}')
        break

data_df = pd.DataFrame(data)
event_df = pd.DataFrame()
for event in data_df['data']:
    print(event)
    event = pd.json_normalize(event)
    event_df = pd.concat([event_df, event])
event_df = event_df.set_index('eventID')
event_df.to_csv('event_df.csv')
end

# data_df.to_csv('test.csv')
# print(data_df)
# end
keep_cols = ['eventID', 'sportID', 'leagueID', 'type', 'info.seasonWeek',
             'teams.away.statEntityID', 'teams.away.names.short', 'teams.away.names.medium', 'teams.away.names.long',
             'teams.away.teamID', 'teams.away.colors.primaryContrast', 'teams.away.colors.primary',
             'teams.home.statEntityID', 'teams.home.names.short', 'teams.home.names.medium', 'teams.home.names.long',
             'teams.home.teamID', 'teams.home.colors.primaryContrast', 'teams.home.colors.primary',
             'status.hardStart', 'status.started', 'status.delayed', 'status.completed', 'status.finalized',
             'status.displayLong', 'status.ended', 'status.cancelled', 'status.startsAt', 'status.live',
             'status.oddsPresent', 'status.oddsAvailable', 'odds.fairOdds', 'odds.BookOdds']
for event in event_data:
    odds = event['odds']
    for odd_id, odd_object in odds.items():
        print(f'Odd ID: {odd_id}')
        print(f'Odd Value: {odd_object['closeOdds']}')
end
event_df.to_csv('test.csv')
end
for event in data:
    t
    event = pd.json_normalize(event)
    # event.to_csv('test.csv')
    end
    event_df = pd.concat([event_df, event])
event_df = event_df.set_index('eventID')
event_df.to_csv('event_df.csv')
print(event_df)
    # print(f'{teams['away']['names']['long']} @ {teams['home']['names']['long']}: {status['startsAt']}')
    # print(teams['away']['teamID'])
    # print(status['startsAt'])
    # print(status['live'])
    # for team_id, team_object in teams.items():
    #     print(f'Team ID: {team_id}')
    #     print(f'Home Team: {team_object["home"]}')