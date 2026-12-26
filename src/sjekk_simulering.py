import numpy as np
import pandas as pd

from src.data import last_alt
from src.simuler import simuler

# Later som det er jul i ti gamle sesonger, og sjekker hvor godt vi hadde truffet i mai

ANTALL_SPILT = 160  # like mange kamper som er spilt i 2026/27 nå


def main():
    df = last_alt()
    alle = []
    for sesong in range(2017, 2027):
        denne = df[df["Sesong"] == sesong].reset_index(drop=True)
        t = simuler(df[df["Sesong"] < sesong], denne.head(ANTALL_SPILT), denne.iloc[ANTALL_SPILT:])
        fasit = denne.groupby("HomeTeam")["HomePoints"].sum() + denne.groupby("AwayTeam")["AwayPoints"].sum()
        spilt = denne.head(ANTALL_SPILT)
        antall = spilt["HomeTeam"].value_counts().add(spilt["AwayTeam"].value_counts(), fill_value=0)
        t["Fasit"] = t["Lag"].map(fasit)
        # Enkel sammenligning: alle fortsetter med samme poengsnitt som før jul
        t["Samme snitt"] = t["Poeng nå"] / t["Lag"].map(antall) * 38
        t["Sesong"] = sesong
        alle.append(t)
        print(sesong, "bom modell:", round((t["Snitt poeng"] - t["Fasit"]).abs().mean(), 1),
              " bom samme snitt:", round((t["Samme snitt"] - t["Fasit"]).abs().mean(), 1))

    a = pd.concat(alle)
    innenfor = a["Fasit"].between(a["Lav (10%)"], a["Høy (90%)"])
    print(f"\nSnittbom modell:      {(a['Snitt poeng'] - a['Fasit']).abs().mean():.2f} poeng")
    print(f"Snittbom samme snitt: {(a['Samme snitt'] - a['Fasit']).abs().mean():.2f} poeng")
    print(f"Fasit innenfor 80 %-intervallet: {innenfor.mean():.1%} av {len(a)} lag")


if __name__ == "__main__":
    main()
