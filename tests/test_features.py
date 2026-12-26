import numpy as np
import pandas as pd

from src.data import last_alt
from src.features import legg_til_elo, legg_til_form


def test_features_ser_ikke_fremtiden():
    # Bytter ut alle resultater etter kamp nr. 1000 med tull.
    # Featurene til og med kamp 1000 skal være helt like.
    df = last_alt().head(2280)
    tull = df.copy()
    etter = tull.index >= 1000
    tull.loc[etter, ["FTHG", "FTAG", "HST", "AST"]] = [9, 0, 30, 0]
    tull.loc[etter, "FTR"] = "H"

    ekte = legg_til_form(legg_til_elo(df)[0])[0]
    falsk = legg_til_form(legg_til_elo(tull)[0])[0]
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
    elo = legg_til_elo(df, k=20, behold=1.0, hjemmefordel=0)[0]["EloDiff"]
    a = 1510
    c = 1490 - 20 * (1 - 1 / (1 + 10 ** ((1490 - 1500) / 400)))
    assert np.isclose(elo[2], a - c)
