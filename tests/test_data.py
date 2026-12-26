import pytest
from src.data import last_alt


# Én delt DataFrame for alle testene i fila, så vi ikke leser 23 filer per test
@pytest.fixture(scope="module")
def df():
    return last_alt()


def test_antall_kamper_per_sesong(df):
    # 20 lag, alle møter alle hjemme og borte = 380 kamper
    assert df["Sesong"].nunique() == 23
    assert (df.groupby("Sesong").size() == 380).all()


def test_ingen_manglende_resultat(df):
    assert df["FTR"].isin(["H", "D", "A"]).all()


def test_resultat_stemmer_med_maal(df):
    # Fanger opp rader som er forskjøvet når de kuttes
    assert ((df["FTHG"] > df["FTAG"]) == (df["FTR"] == "H")).all()
    assert ((df["FTHG"] < df["FTAG"]) == (df["FTR"] == "A")).all()


def test_sortert_paa_dato(df):
    assert df["Date"].is_monotonic_increasing


def test_lagnavn_er_standardisert(df):
    lag = set(df["HomeTeam"]) | set(df["AwayTeam"])
    assert "Man United" not in lag and "Tottenham" not in lag
    assert "Man Utd" in lag and "Spurs" in lag


def test_poeng(df):
    uavgjort = df["FTR"] == "D"
    poeng = df["HomePoints"] + df["AwayPoints"]
    assert (poeng[uavgjort] == 2).all()
    assert (poeng[~uavgjort] == 3).all()
