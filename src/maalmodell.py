import numpy as np
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

from src.data import last_alt
from src.evaluate import baseline_bookmaker, baseline_klassefrekvens, kalibrering, walk_forward
from src.features import legg_til_elo, legg_til_skudd
from src.ideer import logreg


class Maalmodell:
    # To små modeller: én for hjemmemål og én for bortemål.
    # Begge bruker bare forskjellen i ELO og i skudd på mål.
    def tren(self, kamper):
        X = self.lag_X(kamper["EloDiff"], kamper["Skudd20"])
        self.hjemme = PoissonRegressor(alpha=0).fit(X, kamper["FTHG"])
        self.borte = PoissonRegressor(alpha=0).fit(X, kamper["FTAG"])
        return self

    def lag_X(self, elo_diff, skudd_diff):
        # Deler ELO på 100 så tallene er i omtrent samme størrelse
        return np.column_stack([elo_diff / 100, skudd_diff])

    def forventede_maal(self, elo_diff, skudd_diff):
        X = self.lag_X(elo_diff, skudd_diff)
        return self.hjemme.predict(X), self.borte.predict(X)

    def sannsynligheter(self, kamper):
        antall_maal = np.arange(13)  # 0 til 12 mål
        P = []
        for h, b in zip(*self.forventede_maal(kamper["EloDiff"], kamper["Skudd20"])):
            # Tabell med sjansen for hvert resultat. Rad = hjemmemål, kolonne = bortemål
            tabell = np.outer(poisson.pmf(antall_maal, h), poisson.pmf(antall_maal, b))
            hjemmeseier = np.tril(tabell, -1).sum()  # under diagonalen: flest hjemmemål
            uavgjort = np.trace(tabell)              # diagonalen: like mange mål
            borteseier = np.triu(tabell, 1).sum()    # over diagonalen: flest bortemål
            P.append([hjemmeseier, uavgjort, borteseier])
        return np.array(P)


def maalmodell(train, test):
    return Maalmodell().tren(train).sannsynligheter(test)


def main():
    df, _ = legg_til_elo(last_alt())
    df, _ = legg_til_skudd(df)
    modeller = {
        "Klassefrekvens": baseline_klassefrekvens,
        "Bare ELO": logreg(["EloDiff"]),
        "Målmodell": maalmodell,
        "Bookmaker B365": baseline_bookmaker,
    }
    tabell, y, P = walk_forward(df, modeller)
    print(f"{len(y)} kamper, sesongene 2016/17 til 2025/26")
    print(tabell.round(4).to_string())
    print("\nKalibrering av P(H), målmodell")
    print(kalibrering(y, P["Målmodell"], "H").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
