import requests
from bs4 import BeautifulSoup

url = "https://www.juet.ac.in/"

response = requests.get(
    url,
    headers={"User-Agent": "Mozilla/5.0"},
    timeout=20
)

response.raise_for_status()

soup = BeautifulSoup(response.text, "lxml")

title = soup.title.get_text(strip=True) if soup.title else ""

text = soup.get_text(separator="\n", strip=True)

links = []

for a in soup.find_all("a", href=True):
    links.append({
        "text": a.get_text(" ", strip=True),
        "url": a["href"]
    })

print("TITLE:", title)
print("PAGE CONTENT:")
print(text[:5000])

print("\nLINKS:")
for link in links[:30]:
    print(link)