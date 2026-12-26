import numpy as np
import pandas as pd
import pytest

from src.evaluate import (metrikker, kalibrering, baseline_klassefrekvens,
                          baseline_bookmaker, walk_forward)


def test_perfekt_prediksjon():
    r = metrikker(["H", "D", "A"], np.eye(3))
    assert r["acc"] == 1
    assert r["logloss"] == pytest.approx(0)
    assert r["brier"] == pytest.approx(0)
    assert r["rps"] == pytest.approx(0)


def test_lik_sannsynlighet():
    r = metrikker(["H", "D", "A"], np.full((3, 3), 1 / 3))
    assert r["logloss"] == pytest.approx(np.log(3))
    assert r["brier"] == pytest.approx(2 / 3)


def test_kolonnerekkefolge():
    # Feiler hvis kolonnene tolkes alfabetisk (A, D, H)
    r = metrikker(["H"], np.array([[0.7, 0.2, 0.1]]))
    assert r["logloss"] == pytest.approx(-np.log(0.7))


def test_rps_straffer_borteseier_mer_enn_uavgjort():
    P = np.array([[0.8, 0.1, 0.1]])
    assert metrikker(["D"], P)["rps"] < metrikker(["A"], P)["rps"]


def test_kalibrering():
    P = np.array([[0.75, 0.15, 0.10]] * 4)
    tabell = kalibrering(["H", "H", "H", "D"], P, "H")
    assert len(tabell) == 1
    assert tabell["n"][0] == 4
    assert tabell["pred"][0] == pytest.approx(0.75)
    assert tabell["faktisk"][0] == pytest.approx(0.75)


def test_klassefrekvens_bruker_bare_train():
    train = pd.DataFrame({"FTR": ["H", "H", "D", "A"]})
    test = pd.DataFrame({"FTR": ["A", "A"]})
    P = baseline_klassefrekvens(train, test)
    assert P == pytest.approx(np.array([[0.5, 0.25, 0.25]] * 2))


def test_bookmaker_fjerner_margin():
    test = pd.DataFrame({"B365H": [1.8], "B365D": [3.6], "B365A": [3.6]})
    assert baseline_bookmaker(test) == pytest.approx(np.array([[0.5, 0.25, 0.25]]))


def test_walk_forward_trener_bare_paa_tidligere_sesonger():
    df = pd.DataFrame({"Sesong": [1, 1, 2, 2, 3, 3], "FTR": list("HDAHDA")})
    sett = []

    def modell(train, test):
        sett.append((train["Sesong"].max(), test["Sesong"].unique().tolist()))
        return np.full((len(test), 3), 1 / 3)

    walk_forward(df, {"m": modell}, test_sesonger=[2, 3])
    assert sett == [(1, [2]), (2, [3])]
