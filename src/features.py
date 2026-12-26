import numpy as np

# Alle tall for en kamp regnes ut FØR resultatet av kampen brukes.
# Slik får modellen aldri se fremtiden.

K = 10             # hvor mye ratingen endres etter hver kamp (valgt i src/ideer.py)
BEHOLD = 0.65      # hvor mye av styrken et lag tar med seg over sommeren (valgt i src/ideer.py)
HJEMMEFORDEL = 60  # så mange ELO-poeng er hjemmebane verdt (antatt, ikke testet)


def forventet_hjemme(elo_diff):
    # ELO-formelen: forventet resultat for hjemmelaget, fra 0 (tap) til 1 (seier)
    return 1 / (1 + 10 ** (-(elo_diff + HJEMMEFORDEL) / 400))


def legg_til_elo(df, k=K, behold=BEHOLD):
    # Returnerer kampene med EloDiff, og ratingen hvert lag har etter siste kamp
    df = df.copy()
    elo = {}
    forrige_lag = set()
    elo_diff = []

    for _, sesong in df.groupby("Sesong"):
        lag = set(sesong["HomeTeam"]) | set(sesong["AwayTeam"])

        # Trekker alle litt mot midten (1500) i sommerpausen
        elo = {t: 1500 + behold * (r - 1500) for t, r in elo.items()}

        # Nyopprykkede lag starter på snittet av lagene som rykket ned
        nedrykk = forrige_lag - lag
        start = np.mean([elo[t] for t in nedrykk]) if nedrykk else 1500
        for t in lag - forrige_lag:
            elo[t] = start

        for kamp in sesong.itertuples():
            h, b = kamp.HomeTeam, kamp.AwayTeam
            diff = elo[h] - elo[b]
            elo_diff.append(diff)

            resultat = {"H": 1, "D": 0.5, "A": 0}[kamp.FTR]
            endring = k * (resultat - forventet_hjemme(diff))
            elo[h] += endring
            elo[b] -= endring
        forrige_lag = lag

    df["EloDiff"] = elo_diff
    return df, elo


def snitt_siste(tall, n):
    return np.mean(tall[-n:]) if tall else 0


def legg_til_skudd(df):
    # Skudd på mål for minus imot, snitt av de siste 20 kampene. Hjemmelaget minus bortelaget.
    # Returnerer også tallet hvert lag har etter siste kamp.
    df = df.copy()
    skudd = {}  # {lag: [skudd for minus imot, per kamp]}
    skudd20 = []

    for kamp in df.itertuples():
        hjemme = skudd.setdefault(kamp.HomeTeam, [])
        borte = skudd.setdefault(kamp.AwayTeam, [])
        skudd20.append(snitt_siste(hjemme, 20) - snitt_siste(borte, 20))

        hjemme.append(kamp.HST - kamp.AST)
        borte.append(kamp.AST - kamp.HST)

    df["Skudd20"] = skudd20
    return df, {lag: snitt_siste(tall, 20) for lag, tall in skudd.items()}


def legg_til_ideer(df):
    # Ideer som bare testes i src/ideer.py. Modellen bruker dem ikke.
    df = df.copy()
    maal = {}        # {lag: [målforskjell per kamp]}
    innbyrdes = {}   # {(lag, motstander): [målforskjell per kamp]}
    siste_dato = {}
    maal5, moter, hvile = [], [], []

    for kamp in df.itertuples():
        h, b = kamp.HomeTeam, kamp.AwayTeam
        maal5.append(snitt_siste(maal.get(h, []), 5) - snitt_siste(maal.get(b, []), 5))
        moter.append(snitt_siste(innbyrdes.get((h, b), []), 6))
        # Mer enn en uke hvile regnes likt
        dager = [min((kamp.Date - siste_dato.get(lag, kamp.Date)).days, 7) for lag in (h, b)]
        hvile.append(dager[0] - dager[1])

        forskjell = kamp.FTHG - kamp.FTAG
        for lag, motstander, m in [(h, b, forskjell), (b, h, -forskjell)]:
            maal.setdefault(lag, []).append(m)
            innbyrdes.setdefault((lag, motstander), []).append(m)
            siste_dato[lag] = kamp.Date

    df["Maal5"], df["Innbyrdes"], df["Hvile"] = maal5, moter, hvile
    return df
