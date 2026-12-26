import os
import glob
import pandas as pd

# Stier relativt til prosjektmappa, så koden virker uansett hvor repoet er klonet
PROSJEKT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROSJEKT, "data")

# football-data.co.uk bruker andre lagnavn enn terminlista for 2026/27
LAGNAVN = {"Man United": "Man Utd", "Tottenham": "Spurs"}


def les_sesong(sti):
    # Noen gamle filer har rader med flere felt enn headeren.
    # Kutter dem til riktig lengde i stedet for å miste kampene.
    with open(sti, encoding="latin-1") as f:
        antall_kolonner = len(f.readline().rstrip("\n").split(","))

    df = pd.read_csv(sti, encoding="latin-1", engine="python",
                     on_bad_lines=lambda rad: rad[:antall_kolonner])
    df = df[df["FTR"].notna()].copy()  # tom rad nederst i 2015.csv

    # 2004.csv er sesongen 2003/04
    df["Sesong"] = int(os.path.basename(sti)[:4])
    return df


def rydd(df):
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    # Stabil sortering gir samme rekkefølge på kamper samme dag hver gang
    df = df.sort_values("Date", kind="stable").reset_index(drop=True).copy()

    df["HomeTeam"] = df["HomeTeam"].replace(LAGNAVN)
    df["AwayTeam"] = df["AwayTeam"].replace(LAGNAVN)
    df["HomePoints"] = df["FTR"].map({"H": 3, "D": 1, "A": 0})
    df["AwayPoints"] = df["FTR"].map({"H": 0, "D": 1, "A": 3})
    return df


def last_denne_sesongen():
    # Kampene som er spilt i 2026/27, og kampene som gjenstår
    spilt = rydd(les_sesong(os.path.join(DATA_DIR, "2027_resultater.csv")))

    terminliste = pd.read_csv(os.path.join(DATA_DIR, "2027.csv"))
    terminliste = terminliste.rename(columns={"Home Team": "HomeTeam", "Away Team": "AwayTeam"})
    terminliste["Date"] = pd.to_datetime(terminliste["Date"], dayfirst=True)
    ferdige = set(zip(spilt["HomeTeam"], spilt["AwayTeam"]))
    igjen = [kamp not in ferdige for kamp in zip(terminliste["HomeTeam"], terminliste["AwayTeam"])]
    gjenstaar = terminliste[igjen].sort_values("Date", kind="stable").reset_index(drop=True)

    assert len(spilt) + len(gjenstaar) == 380, "Lagnavn eller kamper stemmer ikke med terminlista"
    return spilt, gjenstaar


def last_alt():
    filer = sorted(glob.glob(os.path.join(DATA_DIR, "20??.csv")))
    filer = [f for f in filer if not f.endswith("2027.csv")]  # terminlista
    if not filer:
        raise FileNotFoundError("Fant ingen sesongfiler, kjør python download_data.py først")

    df = pd.concat([les_sesong(f) for f in filer], ignore_index=True)
    df = rydd(df)

    # Stopper med en gang hvis dataene er feil
    assert df["FTR"].isin(["H", "D", "A"]).all(), "Ugyldig resultat i FTR"
    assert (df.groupby("Sesong").size() == 380).all(), "En sesong har ikke 380 kamper"
    return df
