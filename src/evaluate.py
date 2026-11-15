import numpy as np
import pandas as pd

from src.data import last_alt

# Rekkefølgen på kolonnene i alle sannsynlighetsmatriser i prosjektet.
# Alle funksjoner som returnerer P antar P[:, 0] = P(H), P[:, 1] = P(D), P[:, 2] = P(A).
KLASSER = ["H", "D", "A"]


def metrikker(y, P):
    # TODO (Oscar): y er en array med "H"/"D"/"A", P er (n, 3) i rekkefølgen KLASSER.
    # Returner en dict med:
    #   "acc"     - andel der argmax(P) == y
    #   "logloss" - gjennomsnitt av -log(P[riktig klasse])
    #   "brier"   - gjennomsnitt av sum((P - onehot(y))^2) per kamp
    #   "rps"     - ranked probability score, se forklaringen i chatten
    #
    # Tips: klipp P til [1e-9, 1] før log, ellers får du -log(0) = inf.
    # Tips: ikke bruk sklearn.metrics.log_loss. Den sorterer klassene alfabetisk
    # (A, D, H) og tolker kolonnene dine feil.
    raise NotImplementedError


def kalibrering(y, P, klasse, bins=(0, .2, .3, .4, .5, .6, .7, .8, 1.01)):
    # TODO (Oscar): reliability-tabell for én klasse.
    # For hver bin: antall kamper, gjennomsnittlig predikert P(klasse), faktisk andel.
    # Returner en DataFrame med kolonnene bin, n, pred, faktisk.
    raise NotImplementedError


def baseline_klassefrekvens(train, test):
    # TODO (Oscar): samme sannsynlighet for alle kamper i test,
    # lik andelen H/D/A i TRAIN (ikke test, det er lekkasje).
    # Returner (n_test, 3)-array.
    raise NotImplementedError


def baseline_bookmaker(test, prefiks="B365"):
    # TODO (Oscar): implisitte sannsynligheter fra odds.
    # 1/odds for H, D, A summerer til mer enn 1 (bookmakerens margin, "overround").
    # Del på summen så radene summerer til 1. Returner (n_test, 3)-array.
    raise NotImplementedError


def walk_forward(df, modeller, test_sesonger=range(2017, 2027)):
    # TODO (Oscar): for hver testsesong s: train = df[Sesong < s], test = df[Sesong == s].
    # modeller er en dict {navn: funksjon(train, test) -> P}.
    # Samle y og P for alle sesonger per modell, og returner en DataFrame
    # med én rad per modell og kolonnene fra metrikker().
    # Bonus: også en tabell med log loss per sesong, så vi ser om noe er
    # drevet av én rar sesong.
    raise NotImplementedError


def main():
    df = last_alt()
    modeller = {
        "Klassefrekvens": baseline_klassefrekvens,
        "Bookmaker B365": lambda train, test: baseline_bookmaker(test, "B365"),
    }
    print(walk_forward(df, modeller).round(3).to_string())


if __name__ == "__main__":
    main()
