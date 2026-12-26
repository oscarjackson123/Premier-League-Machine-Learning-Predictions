import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import last_alt
from src.evaluate import metrikker, walk_forward
from src.features import legg_til_elo, legg_til_form

# Tester fotballideer én om gangen: blir modellen bedre når den får vite dette?
# Innstillinger velges på VALG. TEST brukes bare til å se om det holder på nye sesonger.
VALG = range(2009, 2017)
TEST = range(2017, 2027)


def logreg(kolonner):
    def modell(train, test):
        m = make_pipeline(StandardScaler(), LogisticRegression())
        m.fit(train[kolonner], train["FTR"].map({"H": 0, "D": 1, "A": 2}))
        return m.predict_proba(test[kolonner])
    return modell


def velg_elo(df):
    beste = None
    for k in [10, 15, 20, 30, 40]:
        for behold in [0.5, 0.65, 0.8, 0.9, 1.0]:
            d, _ = legg_til_elo(df, k, behold)
            tabell = walk_forward(d, {"elo": logreg(["EloDiff"])}, VALG)[0]
            tap = tabell.loc["elo", "logloss"]
            print(f"k={k:<3} behold={behold:<5} log loss {tap:.4f}")
            if beste is None or tap < beste[0]:
                beste = (tap, k, behold)
    return beste[1], beste[2]


def main():
    df = last_alt()
    k, behold = velg_elo(df)
    print(f"\nValgt ELO: k={k}, behold={behold}")
    df, _ = legg_til_elo(df, k, behold)
    df, _ = legg_til_form(df)

    ideer = {
        "Bare ELO": [],
        "Form siste 5": ["Maal5"],
        "Form siste 10": ["Maal10"],
        "Form siste 20": ["Maal20"],
        "Form hele sesongen": ["MaalSesong"],
        "Skudd på mål, sesongen": ["SkuddSesong"],
        "Skudd på mål, siste 20": ["Skudd20"],
        "Sterk hjemmebane": ["Hjemmebane"],
        "Innbyrdes oppgjør": ["Innbyrdes"],
        "Hviledager": ["Hvile"],
    }
    modeller = {navn: logreg(["EloDiff"] + kol) for navn, kol in ideer.items()}
    for tittel, sesonger in [("VALG 2008/09-2015/16", VALG), ("TEST 2016/17-2025/26", TEST)]:
        tabell, _, y, P = walk_forward(df, modeller, sesonger)
        fasit = np.array([["H", "D", "A"].index(u) for u in y])
        tap = {n: -np.log(p[np.arange(len(y)), fasit]) for n, p in P.items()}
        # Forskjell fra bare ELO, per kamp. Negativ = bedre.
        diff = {n: t - tap["Bare ELO"] for n, t in tap.items()}
        tabell["endring"] = [diff[n].mean() for n in tabell.index]
        tabell["usikkerhet"] = [1.96 * diff[n].std() / np.sqrt(len(y)) for n in tabell.index]
        print(f"\n{tittel}, {len(y)} kamper")
        print(tabell.round(4).to_string())


if __name__ == "__main__":
    main()
