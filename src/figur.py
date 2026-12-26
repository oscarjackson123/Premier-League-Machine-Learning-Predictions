import glob
import logging
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
from matplotlib.patches import Rectangle

from src.data import DATA_DIR, PROSJEKT

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# Tegner sluttabellen fra den nyeste prediksjonsfila

# Nummeret Premier League bruker på hver klubblogo
LOGO_NR = {
    "Arsenal": 3, "Aston Villa": 7, "Bournemouth": 91, "Brentford": 94, "Brighton": 36,
    "Chelsea": 8, "Coventry": 9, "Crystal Palace": 31, "Everton": 11, "Fulham": 54,
    "Hull": 88, "Ipswich": 40, "Leeds": 2, "Liverpool": 14, "Man City": 43, "Man Utd": 1,
    "Newcastle": 4, "Nott'm Forest": 17, "Spurs": 6, "Sunderland": 56,
}
MAANEDER = ["januar", "februar", "mars", "april", "mai", "juni", "juli",
            "august", "september", "oktober", "november", "desember"]
KLUBBFARGE = {
    "Arsenal": "#DB0007", "Aston Villa": "#670E36", "Bournemouth": "#B50E12", "Brentford": "#D20000",
    "Brighton": "#0057B8", "Chelsea": "#034694", "Coventry": "#3E8EC9", "Crystal Palace": "#1B458F",
    "Everton": "#003399", "Fulham": "#111111", "Hull": "#E48A12", "Ipswich": "#2A44B0",
    "Leeds": "#1D428A", "Liverpool": "#C8102E", "Man City": "#559BD1", "Man Utd": "#DA291C",
    "Newcastle": "#241F20", "Nott'm Forest": "#C40010", "Spurs": "#132257", "Sunderland": "#E0162B",
}
SVART, GRAA, GRONN, ROD = "#161616", "#8A8A8A", "#0B8A43", "#D3222A"
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
TALL = ["DIN Alternate", "Arial", "DejaVu Sans"]
TITTEL = ["DIN Condensed", "Arial", "DejaVu Sans"]


def hent_logo(lag):
    # Logoene tilhører klubbene, så de lastes ned ved behov og ligger ikke i repoet
    mappe = os.path.join(DATA_DIR, "logoer")
    os.makedirs(mappe, exist_ok=True)
    sti = os.path.join(mappe, f"{LOGO_NR[lag]}.png")
    if not os.path.exists(sti):
        url = f"https://resources.premierleague.com/premierleague/badges/100/t{LOGO_NR[lag]}@x2.png"
        svar = requests.get(url, timeout=30)
        svar.raise_for_status()
        with open(sti, "wb") as f:
            f.write(svar.content)
    return plt.imread(sti)


def tegn_logo(ax, lag, x, y):
    # Hvit sirkel bak, så logoen synes på klubbfargen
    ax.plot(x, y, "o", ms=32, mew=0, color="white", zorder=2)
    logo = hent_logo(lag)
    h, b = logo.shape[:2]
    skala = 16 / max(h, b)
    ax.imshow(logo, extent=[x - b * skala, x + b * skala, y + h * skala, y - h * skala],
              interpolation="antialiased", zorder=3)


def tegn_endring(ax, x, y, endring):
    # Grønn pil opp, rød pil ned eller grå strek, med antall plasser
    if endring == 0:
        ax.plot([x - 7, x + 7], [y, y], color=GRAA, lw=2.5)
        return
    farge = GRONN if endring > 0 else ROD
    ax.plot(x - 11, y, "^" if endring > 0 else "v", color=farge, ms=8, mew=0)
    ax.text(x + 9, y, str(abs(endring)), fontsize=15, color=farge, family=TALL, ha="center", va="center")


def prosent(p):
    if p == 0:
        return "–"
    if p < 1:
        return "<1"
    return ">99" if p > 99 else f"{p:.0f}"


def lag_tabell(tabell, dato):
    # Koordinatene er piksler på et bilde på 1080 x 1350
    fig = plt.figure(figsize=(10.8, 13.5), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(40, 84, "Tabellen etter 38 runder", fontsize=52, color=SVART, family=TITTEL, weight="bold", va="center")
    ax.text(40, 136, f"Premier League 2026/27. 10 000 simuleringer, kamper til og med {dato}.",
            fontsize=14.5, color=GRAA, va="center")

    x = {"Endring": 480, "Poeng nå": 575, "Sluttpoeng": 685, "Gull %": 800, "Topp 4 %": 900, "Nedrykk %": 1000}
    for tekst, xx in x.items():
        ax.text(xx, 183, tekst, fontsize=11.5, color=GRAA, ha="center", va="center")

    topp, hoyde = 203, 54
    for i, rad in enumerate(tabell.to_dict("records")):
        y = topp + i * hoyde
        midt = y + hoyde / 2
        ax.add_patch(Rectangle((0, y + 1), 420, hoyde - 2, color=KLUBBFARGE[rad["Lag"]], lw=0))
        ax.plot([420, 1080], [y, y], color="#E3E3E3", lw=0.8)
        if i < 4 or i >= 17:
            # Smal markering helt til høyre for topp 4 og nedrykk
            ax.add_patch(Rectangle((1072, y + 2), 8, hoyde - 4, color=GRONN if i < 4 else ROD, lw=0))

        ax.text(60, midt, str(rad["Plass"]), fontsize=18, color="white", family=TALL, ha="center", va="center")
        tegn_logo(ax, rad["Lag"], 116, midt)
        ax.text(156, midt, rad["Lag"], fontsize=18, color="white", weight="bold", va="center")
        tegn_endring(ax, x["Endring"], midt, rad["Endring"])
        ax.text(x["Poeng nå"], midt, str(rad["Poeng nå"]), fontsize=16, color=GRAA, family=TALL,
                ha="center", va="center")
        ax.text(x["Sluttpoeng"], midt, f"{rad['Snitt poeng']:.0f}", fontsize=22, color=SVART, family=TALL,
                ha="center", va="center")
        for kol in ["Gull %", "Topp 4 %", "Nedrykk %"]:
            # Små sjanser er grå, resten er svarte
            ax.text(x[kol], midt, prosent(rad[kol]), fontsize=16.5, family=TALL,
                    color=SVART if rad[kol] >= 9.5 else GRAA, ha="center", va="center")

    ax.text(40, 1317, "Pilene viser endring fra plasseringen nå. Data: football-data.co.uk",
            fontsize=11.5, color=GRAA, va="center")

    # imshow endrer aksene, så de settes til slutt
    ax.set_aspect("auto")
    ax.set_xlim(0, 1080)
    ax.set_ylim(1350, 0)
    os.makedirs(os.path.join(PROSJEKT, "figurer"), exist_ok=True)
    sti = os.path.join(PROSJEKT, "figurer", "sluttabell.png")
    fig.savefig(sti, dpi=200)
    plt.close(fig)
    print("Lagret", sti)


def main():
    fil = sorted(glob.glob(os.path.join(DATA_DIR, "prediksjon_*.csv")))[-1]
    tabell = pd.read_csv(fil)
    tabell["Endring"] = tabell["Plass nå"] - tabell["Plass"]   # positiv = klatrer
    d = pd.Timestamp(os.path.basename(fil)[11:21])
    lag_tabell(tabell, f"{d.day}. {MAANEDER[d.month - 1]}")


if __name__ == "__main__":
    main()
