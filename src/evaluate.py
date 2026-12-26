import numpy as np
import pandas as pd

from src.data import last_alt

# Kolonnerekkefølgen i alle sannsynlighetsmatriser: P(H), P(D), P(A)
KLASSER = ["H", "D", "A"]


def metrikker(y, P):
    y = np.array(y)
    fasit = np.array([[utfall == k for k in KLASSER] for utfall in y], dtype=float)
    tips = np.array(KLASSER)[P.argmax(axis=1)]

    # Sannsynligheten modellen ga til det som faktisk skjedde
    p_riktig = (P * fasit).sum(axis=1)

    # RPS bruker kumulative sannsynligheter fordi utfallene har en rekkefølge (H, D, A)
    kum_diff = P.cumsum(axis=1) - fasit.cumsum(axis=1)

    return {
        "acc": np.mean(tips == y),
        # Klipper så vi ikke får log(0)
        "logloss": -np.mean(np.log(np.clip(p_riktig, 1e-9, 1))),
        "brier": np.mean(((P - fasit) ** 2).sum(axis=1)),
        "rps": np.mean((kum_diff ** 2).sum(axis=1) / 2),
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


def baseline_bookmaker(test, prefiks="B365"):
    odds = test[[prefiks + k for k in KLASSER]].values.astype(float)
    P = 1 / odds
    # Summen er litt over 1 på grunn av bookmakerens margin
    return P / P.sum(axis=1, keepdims=True)


def walk_forward(df, modeller, test_sesonger=range(2017, 2027)):
    # Tester på én sesong om gangen og trener bare på sesongene før
    y_alle = []
    P_alle = {navn: [] for navn in modeller}
    per_sesong = []

    for sesong in test_sesonger:
        train = df[df["Sesong"] < sesong]
        test = df[df["Sesong"] == sesong]
        y_alle.append(test["FTR"].values)

        rad = {"Sesong": sesong}
        for navn, modell in modeller.items():
            P = modell(train, test)
            P_alle[navn].append(P)
            rad[navn] = metrikker(test["FTR"], P)["logloss"]
        per_sesong.append(rad)

    y = np.concatenate(y_alle)
    P_samlet = {navn: np.vstack(P) for navn, P in P_alle.items()}
    tabell = pd.DataFrame({navn: metrikker(y, P) for navn, P in P_samlet.items()}).T
    return tabell, pd.DataFrame(per_sesong).set_index("Sesong"), y, P_samlet


def main():
    df = last_alt()
    modeller = {
        "Klassefrekvens": baseline_klassefrekvens,
        "Bookmaker B365": lambda train, test: baseline_bookmaker(test, "B365"),
    }
    tabell, per_sesong, y, P = walk_forward(df, modeller)

    print(f"Walk-forward, {len(y)} kamper")
    print(tabell.round(3).to_string())
    print("\nLog loss per sesong")
    print(per_sesong.round(3).to_string())
    print("\nKalibrering av P(H), Bookmaker B365")
    print(kalibrering(y, P["Bookmaker B365"], "H").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
