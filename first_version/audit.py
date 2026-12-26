"""
Audit-skript for model.py. Rører ikke model.py, men bygger de samme
featurene på nytt med en "lekkasje"-bryter, slik at vi kan måle hva
lekkasjen faktisk er verdt. Kjør fra prosjektmappa:

    .venv/bin/python first_version/audit.py
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROT, "data")
KLASSER = ["H", "D", "A"]


# ----------------------------------------------------------------------
# 1. Innlasting
# ----------------------------------------------------------------------
def les_sesong(sti):
    # football-data.co.uk har rader med ekstra kommaer på slutten i noen
    # gamle filer. on_bad_lines="skip" kaster disse radene. Her kutter vi
    # dem til header-lengden i stedet, så ingen kamper forsvinner.
    with open(sti, encoding="latin-1") as f:
        n = len(f.readline().rstrip("\n").split(","))
    d = pd.read_csv(sti, encoding="latin-1", engine="python",
                    on_bad_lines=lambda rad: rad[:n])
    d = d[d["FTR"].notna()].copy()           # tom rad i 2015.csv
    d["Sesong"] = int(os.path.basename(sti)[:4])  # 2026 = sesongen 2025/26
    return d


def last_alt():
    filer = sorted(f for f in glob.glob(os.path.join(DATA, "20??.csv"))
                   if not f.endswith("2027.csv"))
    df = pd.concat([les_sesong(f) for f in filer], ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df = df.sort_values(["Date"], kind="stable").reset_index(drop=True)
    for kol in ["HomeTeam", "AwayTeam"]:
        df[kol] = df[kol].replace({"Man United": "Man Utd", "Tottenham": "Spurs"})
    df["HomePoints"] = df["FTR"].map({"H": 3, "D": 1, "A": 0})
    df["AwayPoints"] = df["FTR"].map({"H": 0, "D": 1, "A": 3})
    return df


# ----------------------------------------------------------------------
# 2. Features. lekkasje=True gjenskaper model.py nøyaktig.
# ----------------------------------------------------------------------
def tabell(df_sesong):
    # Sluttabell for én sesong -> {lag: poeng}
    p = {}
    for _, r in df_sesong.iterrows():
        p[r["HomeTeam"]] = p.get(r["HomeTeam"], 0) + r["HomePoints"]
        p[r["AwayTeam"]] = p.get(r["AwayTeam"], 0) + r["AwayPoints"]
    return p


def rang_til_fdr(poeng):
    # Samme bøtter som model.py: topp 4 = 5, 5-8 = 4, 9-14 = 3, 15-17 = 2, resten 1
    sortert = sorted(poeng, key=poeng.get, reverse=True)
    fdr = {}
    for i, lag in enumerate(sortert):
        fdr[lag] = 5 if i < 4 else 4 if i < 8 else 3 if i < 14 else 2 if i < 17 else 1
    return fdr


def beregn_elo(df, k, lekkasje):
    elo = {}
    if lekkasje:
        # model.py: startverdi fra totale poeng over HELE datasettet (inkl. test)
        hp = df.groupby("HomeTeam")["HomePoints"].sum()
        ap = df.groupby("AwayTeam")["AwayPoints"].sum()
        tot = {t: hp.get(t, 0) + ap.get(t, 0) for t in set(hp.index) | set(ap.index)}
        lo, hi = min(tot.values()), max(tot.values())
        elo = {t: 1300 + (v - lo) / (hi - lo) * 500 for t, v in tot.items()}
    start_elo = dict(elo)

    h_list, a_list = [], []
    for _, r in df.iterrows():
        h, a = r["HomeTeam"], r["AwayTeam"]
        elo.setdefault(h, 1500)
        elo.setdefault(a, 1500)
        h_list.append(elo[h])
        a_list.append(elo[a])
        forv_h = 1 / (1 + 10 ** ((elo[a] - elo[h]) / 400))
        s_h = {"H": 1, "D": 0.5, "A": 0}[r["FTR"]]
        elo[h] += k * (s_h - forv_h)
        elo[a] += k * ((1 - s_h) - (1 - forv_h))
    return h_list, a_list, start_elo, elo


def lag_features(df, k, lekkasje):
    df = df.copy()
    df["HomeElo"], df["AwayElo"], start_elo, slutt_elo = beregn_elo(df, k, lekkasje)

    if lekkasje:
        # model.py: FDR fra sluttabellen i 2026 brukt på alle kamper
        fdr_2026 = rang_til_fdr(tabell(df[df["Date"].dt.year == 2026]))
        fdr_per_sesong = {s: fdr_2026 for s in df["Sesong"].unique()}
    else:
        # Ærlig variant: FDR fra FORRIGE sesongs sluttabell. Opprykkede lag = 1.
        fdr_per_sesong = {}
        for s in df["Sesong"].unique():
            forrige = df[df["Sesong"] == s - 1]
            fdr_per_sesong[s] = rang_til_fdr(tabell(forrige)) if len(forrige) else {}

    stats, h2h = {}, {}
    kol = {n: [] for n in ["HomeForm", "AwayForm", "HomeScored", "HomeConceded",
                           "AwayScored", "AwayConceded", "HomeFDR", "AwayFDR",
                           "H2H_Home", "H2H_Away", "H2H_Draw"]}

    def snitt5(lag, key):
        g = stats.get(lag, {}).get(key, [])
        return sum(g[-5:]) / len(g[-5:]) if g else 0

    for _, r in df.iterrows():
        h, a = r["HomeTeam"], r["AwayTeam"]
        fdr = fdr_per_sesong[r["Sesong"]]
        kol["HomeForm"].append(snitt5(h, "p")); kol["AwayForm"].append(snitt5(a, "p"))
        kol["HomeScored"].append(snitt5(h, "s")); kol["HomeConceded"].append(snitt5(h, "c"))
        kol["AwayScored"].append(snitt5(a, "s")); kol["AwayConceded"].append(snitt5(a, "c"))
        kol["HomeFDR"].append(fdr.get(h, 3 if lekkasje else 1))
        kol["AwayFDR"].append(fdr.get(a, 3 if lekkasje else 1))
        key = tuple(sorted([h, a]))
        hh = h2h.get(key, {"D": 0})
        tot = sum(hh.values()) or 1
        kol["H2H_Home"].append(hh.get(h, 0) / tot)
        kol["H2H_Away"].append(hh.get(a, 0) / tot)
        kol["H2H_Draw"].append(hh["D"] / tot)

        for lag, p, s, c in [(h, r["HomePoints"], r["FTHG"], r["FTAG"]),
                             (a, r["AwayPoints"], r["FTAG"], r["FTHG"])]:
            st = stats.setdefault(lag, {"p": [], "s": [], "c": []})
            st["p"].append(p); st["s"].append(s); st["c"].append(c)
        hh = h2h.setdefault(key, {"D": 0})
        if r["FTR"] == "D":
            hh["D"] += 1
        else:
            v = h if r["FTR"] == "H" else a
            hh[v] = hh.get(v, 0) + 1

    for n, v in kol.items():
        df[n] = v
    return df, start_elo, slutt_elo


FEATURES = ["HomeElo", "AwayElo", "HomeForm", "AwayForm", "HomeScored", "HomeConceded",
            "AwayScored", "AwayConceded", "HomeFDR", "AwayFDR", "H2H_Home", "H2H_Away", "H2H_Draw"]


# ----------------------------------------------------------------------
# 3. Metrikker
# ----------------------------------------------------------------------
def metrikker(y, P):
    # y: array med "H"/"D"/"A". P: (n,3) i rekkefølgen H, D, A
    P = np.clip(P, 1e-9, 1)
    P = P / P.sum(axis=1, keepdims=True)
    Y = np.array([[c == k for k in KLASSER] for c in y], dtype=float)
    pred = np.array(KLASSER)[P.argmax(axis=1)]
    brier = np.mean(np.sum((P - Y) ** 2, axis=1))
    # Log loss regnes for hånd: sklearn sin log_loss sorterer klassene alfabetisk (A, D, H)
    # og ville tolket kolonnene feil.
    logloss = -np.mean(np.log(np.sum(P * Y, axis=1)))
    # RPS (ranked probability score): straffer "nesten riktig" mindre enn "helt feil",
    # fordi utfallene har en rekkefølge H > D > A. Standard i fotballprediksjon.
    rps = np.mean(np.sum((np.cumsum(P, axis=1) - np.cumsum(Y, axis=1)) ** 2, axis=1)[:, ] / 2)
    return {
        "acc": accuracy_score(y, pred),
        "logloss": logloss,
        "brier": brier,
        "rps": rps,
        "pred_H%": np.mean(pred == "H"), "pred_D%": np.mean(pred == "D"), "pred_A%": np.mean(pred == "A"),
    }


def kalibrering(y, P, kolonne, bins=(0, .2, .3, .4, .5, .6, .7, .8, 1.01)):
    # Reliability-tabell for én klasse: predikert snitt vs faktisk andel
    i = KLASSER.index(kolonne)
    p = P[:, i]
    treff = (np.array(y) == kolonne).astype(float)
    rader = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            rader.append((f"[{lo:.1f},{hi:.1f})", int(m.sum()), p[m].mean(), treff[m].mean()))
    return pd.DataFrame(rader, columns=["bin", "n", "pred", "faktisk"])


def xgb():
    return XGBClassifier(random_state=1, eval_metric="mlogloss", n_estimators=200)


def tren_pred(modell, tr, te, feats):
    # XGBoost trenger 0/1/2 i stedet for H/D/A. Vi holder fast på rekkefølgen H, D, A.
    ytr = tr["FTR"].map({"H": 0, "D": 1, "A": 2})
    modell.fit(tr[feats], ytr)
    return modell.predict_proba(te[feats])


def bookmaker(te, pre):
    # Implisitte sannsynligheter fra odds, normalisert for å fjerne bookmakerens margin.
    # Pinnacle mangler for 170 kamper i 2025/26, da brukes B365 i stedet.
    odds = te[[pre + "H", pre + "D", pre + "A"]].values.astype(float)
    b365 = te[["B365H", "B365D", "B365A"]].values.astype(float)
    mangler = np.isnan(odds).any(axis=1)
    odds[mangler] = b365[mangler]
    inv = 1 / odds
    return inv / inv.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------
# 4. Selve auditen
# ----------------------------------------------------------------------
def hoved():
    pd.set_option("display.width", 200)
    df = last_alt()
    print("=" * 80)
    print("A. DATA")
    print("=" * 80)
    print(f"Kamper totalt: {len(df)}   (model.py laster {len(df) - 90} pga on_bad_lines='skip')")
    print(df.groupby("Sesong").size().to_string())

    # ---- A2: split i model.py
    test_m = df[df["Date"].dt.year >= 2026]
    print(f"\nmodel.py sitt testsett (år >= 2026): {len(test_m)} kamper, "
          f"{test_m['Date'].min().date()} til {test_m['Date'].max().date()}")
    print(f"Hele sesongen 2025/26: {len(df[df['Sesong'] == 2026])} kamper")

    # ---- B: Gjenskap model.py med lekkasje
    print("\n" + "=" * 80)
    print("B. model.py GJENSKAPT (med lekkasje, k=2) på samme split")
    print("=" * 80)
    dfl, start_l, slutt_l = lag_features(df, k=2, lekkasje=True)
    tr, te = dfl[dfl["Date"].dt.year < 2026], dfl[dfl["Date"].dt.year >= 2026]
    m = xgb()
    P = tren_pred(m, tr, te, FEATURES)
    res_l = metrikker(te["FTR"].values, P)
    P_tr = m.predict_proba(tr[FEATURES])
    print("Test:", {k: round(v, 3) for k, v in res_l.items()})
    print("Train-accuracy (overfitting-sjekk):", round(metrikker(tr["FTR"].values, P_tr)["acc"], 3))
    imp = pd.Series(m.get_booster().get_score(importance_type="gain"))
    imp = imp.reindex(FEATURES).fillna(0)
    print("\nFeature importance (gain), relativt:")
    print((imp / imp.sum()).round(3).sort_values(ascending=False).to_string())
    print("\nKalibrering P(D) på testsettet:")
    print(kalibrering(te["FTR"].values, P, "D").round(3).to_string(index=False))
    print(f"Faktisk uavgjortandel i test: {np.mean(te['FTR'] == 'D'):.3f}, "
          f"snitt predikert P(D): {P[:, 1].mean():.3f}")

    # ---- B2: hvor mye hjelper lekkasje-FDR?
    uten_fdr = [f for f in FEATURES if "FDR" not in f]
    P2 = tren_pred(xgb(), tr, te, uten_fdr)
    print("\nSamme modell uten FDR-features:", {k: round(v, 3) for k, v in metrikker(te["FTR"].values, P2).items() if k in ["acc", "logloss", "brier"]})

    # ---- C: ELO-stivhet
    print("\n" + "=" * 80)
    print("C. ELO: hvor mye beveger ratingen seg?")
    print("=" * 80)
    for k in [2, 20]:
        dk, s0, s1 = lag_features(df, k=k, lekkasje=True)
        lag = [t for t in s0 if t in s1]
        spenn = pd.concat([dk[["HomeTeam", "HomeElo"]].rename(columns={"HomeTeam": "lag", "HomeElo": "elo"}),
                           dk[["AwayTeam", "AwayElo"]].rename(columns={"AwayTeam": "lag", "AwayElo": "elo"})])
        spenn = spenn.groupby("lag")["elo"].agg(["min", "max"])
        spenn["spenn"] = spenn["max"] - spenn["min"]
        rk = pd.Series(s0).rank().corr(pd.Series(s1).rank())
        print(f"k={k:>2}: median ELO-spenn per lag over 23 sesonger = {spenn['spenn'].median():.0f} poeng, "
              f"maks = {spenn['spenn'].max():.0f}. Rangkorrelasjon start-ELO vs slutt-ELO = {rk:.3f}")
    d2, s0, s1 = lag_features(df, k=2, lekkasje=True)
    print("Startverdier (lekkasje-init) for et utvalg lag:",
          {t: round(s0[t]) for t in ["Man City", "Arsenal", "Leicester", "Sunderland", "Luton", "Burnley"] if t in s0})
    print(f"Nytt lag uten historikk (Coventry) får 1500. Antall lag med slutt-ELO under 1500: "
          f"{sum(v < 1500 for v in s1.values())} av {len(s1)}")

    # ---- D: train/serve-skew på FDR
    print("\n" + "=" * 80)
    print("D. FDR: trening vs fixtures (train/serve skew)")
    print("=" * 80)
    fdr27 = pd.read_csv(os.path.join(os.path.dirname(__file__), "fdr_2027.csv"))
    fdr_2026 = rang_til_fdr(tabell(df[df["Sesong"] == 2026]))
    fdr27["fallback_home"] = fdr27["HomeTeam"].map(fdr_2026)
    fdr27["fallback_away"] = fdr27["AwayTeam"].map(fdr_2026)
    print("Trening: HomeFDR = bøtte for HJEMMELAGETS styrke (2026-tabell).")
    print("Fixtures: HomeFDR = offisiell vanskelighetsgrad for hjemmelaget, dvs. en funksjon av MOTSTANDEREN.")
    print(f"corr(offisiell HomeFDR, fallback[HomeTeam]) = {fdr27['HomeFDR'].corr(fdr27['fallback_home']):.2f}")
    print(f"corr(offisiell HomeFDR, fallback[AwayTeam]) = {fdr27['HomeFDR'].corr(fdr27['fallback_away']):.2f}")
    print("Eksempel Arsenal-Coventry: trening ville gitt HomeFDR=%d, fixture-fila gir HomeFDR=%d"
          % (fdr_2026.get("Arsenal", -1), fdr27.loc[(fdr27.HomeTeam == "Arsenal") & (fdr27.AwayTeam == "Coventry"), "HomeFDR"].iloc[0]))

    # ---- E: Walk-forward uten lekkasje + baselines
    print("\n" + "=" * 80)
    print("E. WALK-FORWARD (test = én sesong om gangen, tren på alt før). Uten lekkasje.")
    print("=" * 80)
    df2, _, _ = lag_features(df, k=2, lekkasje=False)
    df20, _, _ = lag_features(df, k=20, lekkasje=False)
    df20["EloDiff"] = df20["HomeElo"] - df20["AwayElo"]
    test_sesonger = list(range(2017, 2027))
    samlet = {}
    per_sesong = []

    def legg_til(navn, y, P, sesong):
        r = metrikker(y, P)
        samlet.setdefault(navn, {"y": [], "P": []})
        samlet[navn]["y"].extend(y); samlet[navn]["P"].append(P)
        per_sesong.append({"sesong": sesong, "modell": navn, **{k: r[k] for k in ["acc", "logloss", "brier", "rps"]}})

    for s in test_sesonger:
        tr2, te2 = df2[df2["Sesong"] < s], df2[df2["Sesong"] == s]
        tr20, te20 = df20[df20["Sesong"] < s], df20[df20["Sesong"] == s]
        y = te2["FTR"].values
        n = len(te2)

        frek = tr2["FTR"].value_counts(normalize=True).reindex(KLASSER).values
        legg_til("Klassefrekvens (=alltid hjemme)", y, np.tile(frek, (n, 1)), s)
        legg_til("Bookmaker B365", y, bookmaker(te2, "B365"), s)
        legg_til("Bookmaker Pinnacle", y, bookmaker(te2, "PS"), s)
        lr = LogisticRegression(max_iter=1000)
        legg_til("ELO-only (k=20, logreg)", y, tren_pred(lr, tr20, te20, ["EloDiff"]), s)
        legg_til("XGB som model.py, uten lekkasje (k=2)", y, tren_pred(xgb(), tr2, te2, FEATURES), s)
        legg_til("XGB same features, ELO k=20", y, tren_pred(xgb(), tr20, te20, FEATURES), s)
        lr2 = LogisticRegression(max_iter=3000)
        legg_til("LogReg same features, ELO k=20", y, tren_pred(lr2, tr20, te20, FEATURES), s)

    print(f"\nSamlet over {len(test_sesonger)} testsesonger ({test_sesonger[0]-1}/{str(test_sesonger[0])[2:]} til "
          f"{test_sesonger[-1]-1}/{str(test_sesonger[-1])[2:]}), n = {sum(len(v['y']) for v in samlet.values()) // len(samlet)} kamper:")
    rader = []
    for navn, v in samlet.items():
        r = metrikker(np.array(v["y"]), np.vstack(v["P"]))
        rader.append({"modell": navn, **r})
    tab = pd.DataFrame(rader).set_index("modell")
    print(tab.round(3).to_string())

    ps = pd.DataFrame(per_sesong).pivot(index="sesong", columns="modell", values="logloss")
    print("\nLog loss per testsesong:")
    print(ps.round(3).to_string())

    print("\nKalibrering P(D), XGB uten lekkasje k=2, alle testsesonger:")
    v = samlet["XGB som model.py, uten lekkasje (k=2)"]
    print(kalibrering(np.array(v["y"]), np.vstack(v["P"]), "D").round(3).to_string(index=False))
    print("\nKalibrering P(H), XGB uten lekkasje k=2:")
    print(kalibrering(np.array(v["y"]), np.vstack(v["P"]), "H").round(3).to_string(index=False))
    print("\nKalibrering P(H), Pinnacle (referanse for hvordan det skal se ut):")
    v = samlet["Bookmaker Pinnacle"]
    print(kalibrering(np.array(v["y"]), np.vstack(v["P"]), "H").round(3).to_string(index=False))

    # ---- F: Samme split som model.py (jan-mai 2026), uten lekkasje
    print("\n" + "=" * 80)
    print("F. model.py sin egen split (test = jan-mai 2026, 194 kamper), uten lekkasje")
    print("=" * 80)
    tr, te = df2[df2["Date"].dt.year < 2026], df2[df2["Date"].dt.year >= 2026]
    r = metrikker(te["FTR"].values, tren_pred(xgb(), tr, te, FEATURES))
    print("XGB uten lekkasje (k=2):", {k: round(v, 3) for k, v in r.items()})
    print("Alltid hjemme:", round(np.mean(te["FTR"] == "H"), 3))
    print("B365:", {k: round(v, 3) for k, v in metrikker(te["FTR"].values, bookmaker(te, "B365")).items() if k in ["acc", "logloss", "brier"]})


if __name__ == "__main__":
    hoved()
