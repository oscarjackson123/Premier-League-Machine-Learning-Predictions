import os
import requests

# Laster ned Premier League-data fra football-data.co.uk til data/.
# Tallet i filnavnet er året sesongen slutter (2004.csv = sesongen 2003/04).
# Terminlista (2027.csv) ligger allerede i repoet, den kan ikke lastes ned herfra.

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def last_ned(slutt_aar, filnavn):
    # football-data bruker "0304" for 2003/04 og "2526" for 2025/26
    kode = f"{(slutt_aar - 1) % 100:02d}{slutt_aar % 100:02d}"
    svar = requests.get(f"https://www.football-data.co.uk/mmz4281/{kode}/E0.csv", timeout=30)
    svar.raise_for_status()  # stopper med feilmelding hvis fila ikke finnes
    with open(os.path.join(DATA_DIR, filnavn), "wb") as f:
        f.write(svar.content)
    print("Lastet ned", filnavn)


# Ferdige sesonger endrer seg ikke, så de lastes bare ned én gang
for aar in range(2004, 2027):
    if not os.path.exists(os.path.join(DATA_DIR, f"{aar}.csv")):
        last_ned(aar, f"{aar}.csv")

# Sesongen som spilles nå får nye kamper, så den lastes alltid ned på nytt
last_ned(2027, "2027_resultater.csv")
