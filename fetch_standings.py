"""Save the current official standings table (Kaggle Overview > Standings) to standings/<test day>.md.
The page only shows the latest test day, so run this daily after the rotation."""
import json, re, http.cookiejar, urllib.request

jar = http.cookiejar.CookieJar()
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
op.open('https://www.kaggle.com/').read()
xsrf = next(c.value for c in jar if c.name == 'XSRF-TOKEN')
req = urllib.request.Request('https://www.kaggle.com/api/i/competitions.PageService/ListPages', data=b'{"competitionId":164112}',
                             headers={'content-type': 'application/json', 'x-xsrf-token': xsrf})
pages = {p['name']: p['content'] for p in json.load(op.open(req))['pages']}
s = pages['standings']
day = re.search(r'\*\*Test day:\*\*\s*`([\d-]+)`', s).group(1)
open(f'standings/{day}.md', 'w').write(s)
row = [l for l in s.splitlines() if 'dataarthur' in l]
print(f'saved standings/{day}.md |', row[0] if row else 'dataarthur not in table')
