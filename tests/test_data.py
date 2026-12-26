import pytest
from src.data import last_alt, last_denne_sesongen


# Én delt DataFrame for alle testene i fila, så vi ikke leser alle filene per test
@pytest.fixture(scope="module")
def df():
    return last_alt()


def test_ingen_sesonger_mangler(df):
    # Alle år fra 2004 til den nyeste sesongen skal være med
    sesonger = sorted(df["Sesong"].unique())
    assert sesonger == list(range(2004, sesonger[-1] + 1))
    # 20 lag, alle møter alle hjemme og borte = 380 kamper
    assert (df.groupby("Sesong").size() == 380).all()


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


def test_denne_sesongen_har_alle_kampene():
    spilt, gjenstaar = last_denne_sesongen()
    spilte = set(zip(spilt["HomeTeam"], spilt["AwayTeam"]))
    igjen = set(zip(gjenstaar["HomeTeam"], gjenstaar["AwayTeam"]))

    assert len(spilt) + len(gjenstaar) == 380
    assert not spilte & igjen           # ingen kamp er både spilt og gjenstående
    assert len(spilte | igjen) == 380   # ingen kamp er med to ganger
