import pytest
from src.data import last_alt


# Én delt DataFrame for alle testene i fila, så vi ikke leser 23 filer per test
@pytest.fixture(scope="module")
def df():
    return last_alt()


def test_antall_kamper_per_sesong(df):
    # 20 lag, alle møter alle hjemme og borte = 380 kamper
    assert (df.groupby("Sesong").size() == 380).all()


def test_ingen_manglende_resultat(df):
    assert df["FTR"].isin(["H", "D", "A"]).all()


# TODO (Oscar): skriv minst to tester til. Forslag:
#  - datoene er sortert stigende
#  - "Man United" og "Tottenham" finnes ikke lenger som lagnavn
#  - HomePoints + AwayPoints er alltid 3 (seier) eller 2 (uavgjort)
