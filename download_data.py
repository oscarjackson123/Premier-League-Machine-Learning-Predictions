import os
import sys
import requests

# Laster ned Premier League-data fra football-data.co.uk.
# Filene lagres som data/2004.csv, data/2005.csv, ... der tallet er året sesongen
# slutter (2004.csv = sesongen 2003/04).
#
# Terminlista (2027.csv) ligger allerede i repoet, den kan ikke lastes ned herfra.
#
# Bruk:  python download_data.py            -> laster ned til data/
#        python download_data.py annen_mappe -> laster ned til en annen mappe
#
# Bruker requests i stedet for urllib fordi Python fra python.org på Mac
# ikke finner systemets SSL-sertifikater. requests har med sine egne.

FORSTE_SESONG = 2004
SISTE_SESONG = 2026

mappe = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "data")
os.makedirs(mappe, exist_ok=True)

for slutt_aar in range(FORSTE_SESONG, SISTE_SESONG + 1):
    # football-data bruker "0304" for 2003/04, "2526" for 2025/26
    kode = f"{(slutt_aar - 1) % 100:02d}{slutt_aar % 100:02d}"
    url = f"https://www.football-data.co.uk/mmz4281/{kode}/E0.csv"
    sti = os.path.join(mappe, f"{slutt_aar}.csv")

    if os.path.exists(sti):
        print(f"{slutt_aar}.csv finnes fra før, hopper over")
        continue

    print(f"Laster ned {url} -> {sti}")
    svar = requests.get(url, timeout=30)
    svar.raise_for_status()   # stopper med feilmelding hvis serveren svarer 404 e.l.
    with open(sti, "wb") as f:
        f.write(svar.content)

# Sesongen som spilles nå. Lastes alltid ned på nytt, siden den får nye kamper.
# Heter ikke 2027.csv, for det er terminlista.
sti = os.path.join(mappe, "2027_resultater.csv")
print(f"Laster ned resultatene så langt i 2026/27 -> {sti}")
svar = requests.get("https://www.football-data.co.uk/mmz4281/2627/E0.csv", timeout=30)
svar.raise_for_status()
with open(sti, "wb") as f:
    f.write(svar.content)

print("Ferdig.")
