import numpy as np
import pandas as pd

# Kolonnerekkefølgen i alle sannsynlighetsmatriser: P(H), P(D), P(A)
KLASSER = ["H", "D", "A"]


def metrikker(y, P):
    y = np.array(y)
    tips = np.array(KLASSER)[P.argmax(axis=1)]

    # Sannsynligheten modellen ga til det som faktisk skjedde
    kolonne = [KLASSER.index(utfall) for utfall in y]
    p_riktig = P[np.arange(len(y)), kolonne]

    return {
        "acc": np.mean(tips == y),
        # Klipper så vi ikke får log(0)
        "logloss": -np.mean(np.log(np.clip(p_riktig, 1e-9, 1))),
    }


def kalibrering(y, P, klasse, bins=(0, .2, .3, .4, .5, .6, .7, .8, 1.01)):
    p = P[:, KLASSER.index(klasse)]
    skjedde = np.array(y) == klasse

    rader = []
    for lav, hoy in zip(bins[:-1], bins[1:]):
        i_bin = (p >= lav) & (p < hoy)
        if i_bin.sum() == 0:
            continue
        rader.append({
            "bin": f"{lav:.1f}-{min(hoy, 1):.1f}",
            "n": i_bin.sum(),
            "pred": p[i_bin].mean(),
            "faktisk": skjedde[i_bin].mean(),
        })
    return pd.DataFrame(rader, columns=["bin", "n", "pred", "faktisk"])


def baseline_klassefrekvens(train, test):
    # Andelene hentes fra train, ellers lekker testresultatene inn
    andeler = train["FTR"].value_counts(normalize=True).reindex(KLASSER, fill_value=0)
    return np.tile(andeler.values, (len(test), 1))


def baseline_bookmaker(train, test):
    # Oddsen er allerede satt av Bet365, så train brukes ikke
    P = 1 / test[["B365H", "B365D", "B365A"]].values
    # Summen er litt over 1 på grunn av bookmakerens margin
    return P / P.sum(axis=1, keepdims=True)


def walk_forward(df, modeller, test_sesonger=range(2017, 2027)):
    # Tester på én sesong om gangen og trener bare på sesongene før
    y = []
    P = {navn: [] for navn in modeller}
    for sesong in test_sesonger:
        train = df[df["Sesong"] < sesong]
        test = df[df["Sesong"] == sesong]
        y.extend(test["FTR"])
        for navn, modell in modeller.items():
            P[navn].extend(modell(train, test))

    P = {navn: np.array(p) for navn, p in P.items()}
    tabell = pd.DataFrame({navn: metrikker(y, p) for navn, p in P.items()}).T
    return tabell, y, P
