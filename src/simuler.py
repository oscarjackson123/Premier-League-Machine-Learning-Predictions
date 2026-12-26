import os
import numpy as np
import pandas as pd

from src.data import DATA_DIR, last_alt, last_denne_sesongen
from src.features import legg_til_elo, legg_til_form
from src.maalmodell import Maalmodell

ANTALL = 10000  # antall ganger vi spiller resten av sesongen


def plassering(poeng, maalforskjell, maal):
    # Poeng teller mest, så målforskjell, så antall mål
    rekkefolge = np.argsort(-(poeng * 1e6 + maalforskjell * 1e3 + maal), axis=1)
    return np.argsort(rekkefolge, axis=1) + 1


def simuler(historie, spilt, gjenstaar, k=10, hjemmefordel=60, seed=1):
    # historie = tidligere sesonger, spilt = kampene så langt denne sesongen
    trening, _ = legg_til_elo(historie)
    trening, _ = legg_til_form(trening)
    modell = Maalmodell().tren(trening)

    # Styrken til hvert lag akkurat nå
    alle_kamper = pd.concat([historie, spilt], ignore_index=True)
    _, elo_naa = legg_til_elo(alle_kamper)
    _, skudd = legg_til_form(alle_kamper)

    lag = sorted(set(spilt["HomeTeam"]) | set(spilt["AwayTeam"]))
    nr = {t: i for i, t in enumerate(lag)}

    # Starter med dagens tabell. Hver rad er én simulert sesong, hver kolonne et lag.
    poeng = np.zeros((ANTALL, 20))
    maalforskjell = np.zeros((ANTALL, 20))
    maal = np.zeros((ANTALL, 20))
    for kamp in spilt.itertuples():
        h, b = nr[kamp.HomeTeam], nr[kamp.AwayTeam]
        poeng[:, h] += kamp.HomePoints
        poeng[:, b] += kamp.AwayPoints
        maalforskjell[:, h] += kamp.FTHG - kamp.FTAG
        maalforskjell[:, b] += kamp.FTAG - kamp.FTHG
        maal[:, h] += kamp.FTHG
        maal[:, b] += kamp.FTAG
    poeng_naa = poeng[0].astype(int)
    plass_naa = plassering(poeng, maalforskjell, maal)[0]

    elo = np.tile([elo_naa[t] for t in lag], (ANTALL, 1))
    rng = np.random.default_rng(seed)

    for kamp in gjenstaar.itertuples():
        h, b = nr[kamp.HomeTeam], nr[kamp.AwayTeam]
        elo_diff = elo[:, h] - elo[:, b]
        skudd_diff = np.full(ANTALL, skudd[kamp.HomeTeam] - skudd[kamp.AwayTeam])
        fh, fb = modell.forventede_maal(elo_diff, skudd_diff)
        mh, mb = rng.poisson(fh), rng.poisson(fb)

        poeng[:, h] += np.where(mh > mb, 3, np.where(mh == mb, 1, 0))
        poeng[:, b] += np.where(mb > mh, 3, np.where(mh == mb, 1, 0))
        maalforskjell[:, h] += mh - mb
        maalforskjell[:, b] += mb - mh
        maal[:, h] += mh
        maal[:, b] += mb

        # ELO oppdateres underveis, så et lag kan få en god eller dårlig periode
        forventet = 1 / (1 + 10 ** ((-elo_diff - hjemmefordel) / 400))
        resultat = np.where(mh > mb, 1, np.where(mh == mb, 0.5, 0))
        elo[:, h] += k * (resultat - forventet)
        elo[:, b] -= k * (resultat - forventet)

    plass = plassering(poeng, maalforskjell, maal)

    tabell = pd.DataFrame({
        "Lag": lag,
        "Plass nå": plass_naa,
        "Poeng nå": poeng_naa,
        "Snitt poeng": poeng.mean(axis=0),
        "Lav (10%)": np.percentile(poeng, 10, axis=0),
        "Høy (90%)": np.percentile(poeng, 90, axis=0),
        "Gull %": (plass == 1).mean(axis=0) * 100,
        "Topp 4 %": (plass <= 4).mean(axis=0) * 100,
        "Nedrykk %": (plass >= 18).mean(axis=0) * 100,
    })
    return tabell.sort_values("Snitt poeng", ascending=False).reset_index(drop=True)


def main():
    spilt, gjenstaar = last_denne_sesongen()
    tabell = simuler(last_alt(), spilt, gjenstaar).round(1)
    tabell.index += 1
    dato = spilt["Date"].max().date()
    print(f"Etter {len(spilt)} kamper ({dato}), {len(gjenstaar)} gjenstår")
    print(tabell.to_string())
    tabell.to_csv(os.path.join(DATA_DIR, f"prediksjon_{dato}.csv"), index_label="Plass")


if __name__ == "__main__":
    main()
