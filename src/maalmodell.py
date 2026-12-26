import numpy as np
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

from src.data import last_alt
from src.evaluate import baseline_bookmaker, baseline_klassefrekvens, kalibrering, walk_forward
from src.features import legg_til_elo, legg_til_form
from src.ideer import logreg

KOLONNER = ["EloDiff", "Skudd20"]


class Maalmodell:
    # To små modeller: én for hjemmemål og én for bortemål.
    # Begge bruker bare forskjellen i ELO og i skudd på mål.
    def tren(self, train):
        X = self.lag_X(train["EloDiff"].values, train["Skudd20"].values)
        self.hjemme = PoissonRegressor(alpha=0).fit(X, train["FTHG"])
        self.borte = PoissonRegressor(alpha=0).fit(X, train["FTAG"])
        return self

    @staticmethod
    def lag_X(elo_diff, skudd_diff):
        # Deler ELO på 100 så tallene er i omtrent samme størrelse
        return np.column_stack([elo_diff / 100, skudd_diff])

    def forventede_maal(self, elo_diff, skudd_diff):
        X = self.lag_X(elo_diff, skudd_diff)
        return self.hjemme.predict(X), self.borte.predict(X)

    def sannsynligheter(self, kamper, maks=12):
        fh, fb = self.forventede_maal(kamper["EloDiff"].values, kamper["Skudd20"].values)
        maal = np.arange(maks + 1)
        P = []
        for h, b in zip(fh, fb):
            # Tabell med sjansen for hvert resultat. Rad = hjemmemål, kolonne = bortemål
            tabell = np.outer(poisson.pmf(maal, h), poisson.pmf(maal, b))
            P.append([np.tril(tabell, -1).sum(), np.trace(tabell), np.triu(tabell, 1).sum()])
        P = np.array(P)
        return P / P.sum(axis=1, keepdims=True)


def maalmodell(train, test):
    return Maalmodell().tren(train).sannsynligheter(test)


def main():
    df, _ = legg_til_elo(last_alt())
    df, _ = legg_til_form(df)
    modeller = {
        "Klassefrekvens": baseline_klassefrekvens,
        "Logistisk regresjon": logreg(KOLONNER),
        "Målmodell": maalmodell,
        "Bookmaker B365": lambda train, test: baseline_bookmaker(test),
    }
    tabell, _, y, P = walk_forward(df, modeller)
    print(tabell.round(4).to_string())
    for klasse in ["H", "D"]:
        print(f"\nKalibrering av P({klasse}), målmodell")
        print(kalibrering(y, P["Målmodell"], klasse).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
