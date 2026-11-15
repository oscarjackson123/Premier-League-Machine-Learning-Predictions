import numpy as np
from src.evaluate import metrikker

# TODO (Oscar): tester for metrikker(). Poenget med disse er at du vet fasiten
# på forhånd, så en feil i formelen blir oppdaget med en gang.
#
# Forslag:
#  - perfekte prediksjoner (P = 1 på riktig klasse): acc 1, logloss 0, brier 0, rps 0
#  - uniform (1/3 på alt): logloss = ln(3) ≈ 1.0986, brier = 2/3
#  - rps: "tippet H, ble D" skal gi lavere rps enn "tippet H, ble A"
#    med samme sannsynlighet på tipset. Det er hele poenget med RPS.


def test_perfekt_prediksjon():
    y = np.array(["H", "D", "A"])
    P = np.eye(3)
    r = metrikker(y, P)
    assert r["acc"] == 1
    assert abs(r["logloss"]) < 1e-6
    assert abs(r["brier"]) < 1e-6
