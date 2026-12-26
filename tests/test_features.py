import numpy as np
import pandas as pd

from src.data import last_alt
from src.features import forventet_hjemme, legg_til_elo, legg_til_ideer, legg_til_skudd


def alle_features(df):
    df, _ = legg_til_elo(df)
    df, _ = legg_til_skudd(df)
    return legg_til_ideer(df)


def test_features_ser_ikke_fremtiden():
    # Bytter ut alle resultater etter kamp nr. 1000 med tull.
    # Featurene til og med kamp 1000 skal være helt like.
    df = last_alt().head(2280)
    tull = df.copy()
    etter = tull.index >= 1000
    tull.loc[etter, ["FTHG", "FTAG", "HST", "AST"]] = [9, 0, 30, 0]
    tull.loc[etter, "FTR"] = "H"

    ekte = alle_features(df)
    falsk = alle_features(tull)
    nye = [k for k in ekte.columns if k not in df.columns]
    pd.testing.assert_frame_equal(ekte.loc[:1000, nye], falsk.loc[:1000, nye])
    # Sjekker at testen faktisk kan feile: kampene etterpå skal bli påvirket
    assert not np.allclose(ekte.loc[1100:, "EloDiff"], falsk.loc[1100:, "EloDiff"])


def test_nyopprykket_lag_starter_som_nedrykkede():
    # C rykker ned og D rykker opp. D skal starte på ratingen C sluttet med.
    df = pd.DataFrame({
        "Sesong": [1, 1, 2, 2],
        "HomeTeam": ["A", "B", "A", "B"],
        "AwayTeam": ["C", "C", "D", "D"],
        "FTR": ["H", "H", "H", "H"],
    })
    elo = legg_til_elo(df, k=20, behold=1.0)[0]["EloDiff"]
    endring = 20 * (1 - forventet_hjemme(0))
    a, c = 1500 + endring, 1500 - endring
    c -= 20 * (1 - forventet_hjemme(1500 - c))
    assert np.isclose(elo[2], a - c)
