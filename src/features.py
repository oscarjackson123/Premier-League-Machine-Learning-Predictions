import numpy as np

# Alle tall for en kamp regnes ut FØR resultatet av kampen brukes.
# Slik får modellen aldri se fremtiden.


# k og behold er valgt i src/ideer.py på sesongene 2008/09-2015/16
def legg_til_elo(df, k=10, behold=0.65, hjemmefordel=60):
    # Returnerer kampene med EloDiff, og ratingen hvert lag har etter siste kamp.
    # behold = hvor mye av styrken et lag tar med seg over sommeren
    df = df.copy()
    elo = {}
    forrige_lag = set()
    hjemme_elo, borte_elo = [], []

    for _, sesong in df.groupby("Sesong", sort=True):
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
            hjemme_elo.append(elo[h])
            borte_elo.append(elo[b])

            forventet = 1 / (1 + 10 ** ((elo[b] - elo[h] - hjemmefordel) / 400))
            resultat = {"H": 1, "D": 0.5, "A": 0}[kamp.FTR]
            endring = k * (resultat - forventet)
            elo[h] += endring
            elo[b] -= endring
        forrige_lag = lag

    df["EloDiff"] = np.array(hjemme_elo) - np.array(borte_elo)
    return df, elo


def snitt(verdier, demping=5):
    # Dempingen gjør at få kamper gir et tall nær 0, så én god start ikke teller for mye
    return sum(verdier) / (len(verdier) + demping)


def legg_til_form(df):
    # Alle kolonnene er hjemmelaget minus bortelaget.
    # Returnerer også skuddtallet hvert lag har etter siste kamp.
    df = df.copy()
    maal, skudd, hjemmebane = {}, {}, {}   # {lag: [tall per kamp]}
    maal_sesong, skudd_sesong = {}, {}     # det samme, men nullstilles hver sesong
    innbyrdes = {}
    siste_dato = {}
    sesong_naa = None
    rader = []

    for kamp in df.itertuples():
        h, b = kamp.HomeTeam, kamp.AwayTeam
        if kamp.Sesong != sesong_naa:
            sesong_naa = kamp.Sesong
            maal_sesong, skudd_sesong = {}, {}

        # Lag som har vært nede skal ikke få med seg gamle kamper
        for lag in (h, b):
            if lag in siste_dato and (kamp.Date - siste_dato[lag]).days > 300:
                maal[lag], skudd[lag] = [], []

        def diff(d, n=None):
            hv, bv = d.get(h, []), d.get(b, [])
            return snitt(hv[-n:] if n else hv) - snitt(bv[-n:] if n else bv)

        def hvile(lag):
            # Mer enn en uke hvile regnes likt
            return min((kamp.Date - siste_dato[lag]).days, 7) if lag in siste_dato else 7

        moter = [m if hjemme == h else -m for hjemme, m in innbyrdes.get(frozenset([h, b]), [])[-6:]]
        rader.append({
            "Maal5": diff(maal, 5), "Maal10": diff(maal, 10), "Maal20": diff(maal, 20),
            "MaalSesong": diff(maal_sesong), "SkuddSesong": diff(skudd_sesong),
            "Skudd20": diff(skudd, 20),
            "Hjemmebane": snitt(hjemmebane.get(h, [])[-38:], 10),
            "Innbyrdes": snitt(moter),
            "Hvile": hvile(h) - hvile(b),
        })

        # Oppdaterer først etter at tallene over er lagret
        m = kamp.FTHG - kamp.FTAG
        s = kamp.HST - kamp.AST
        for d, verdi in [(maal, m), (maal_sesong, m), (skudd, s), (skudd_sesong, s)]:
            d.setdefault(h, []).append(verdi)
            d.setdefault(b, []).append(-verdi)
        # Hvor mye bedre laget er hjemme enn borte
        hjemmebane.setdefault(h, []).append(m)
        hjemmebane.setdefault(b, []).append(m)
        innbyrdes.setdefault(frozenset([h, b]), []).append((h, m))
        siste_dato[h] = siste_dato[b] = kamp.Date

    for navn in rader[0]:
        df[navn] = [r[navn] for r in rader]
    return df, {lag: snitt(v[-20:]) for lag, v in skudd.items()}
