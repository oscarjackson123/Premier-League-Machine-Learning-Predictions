import numpy as np
from src.data import last_alt
from src.simuler import plassering, simuler


def test_plassering_bruker_maalforskjell_ved_lik_poengsum():
    plass = plassering(np.array([[10, 12, 10]]), np.array([[5, 0, 3]]), np.array([[9, 9, 9]]))
    assert plass.tolist() == [[2, 1, 3]]


def test_simulering_gir_gyldig_tabell():
    df = last_alt()
    denne = df[df["Sesong"] == 2026].reset_index(drop=True)
    t = simuler(df[df["Sesong"].between(2015, 2025)], denne.head(300), denne.iloc[300:])
    assert np.isclose(t["Gull %"].sum(), 100)
    assert np.isclose(t["Topp 4 %"].sum(), 400)
    assert np.isclose(t["Nedrykk %"].sum(), 300)
    assert (t["Snitt poeng"] >= t["Poeng nå"]).all()
    assert sorted(t["Plass nå"]) == list(range(1, 21))
