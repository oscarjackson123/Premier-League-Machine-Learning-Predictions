import glob
import os
import matplotlib.pyplot as plt
import pandas as pd

from src.data import DATA_DIR, PROSJEKT

# Tegner sluttabellen fra den nyeste prediksjonsfila


def endring(plasser):
    if plasser == 0:
        return "–"
    return f"▲ {plasser}" if plasser > 0 else f"▼ {-plasser}"


def main():
    fil = sorted(glob.glob(os.path.join(DATA_DIR, "prediksjon_*.csv")))[-1]
    df = pd.read_csv(fil)
    dato = os.path.basename(fil)[11:21]

    vis = df[["Plass", "Lag"]].copy()
    vis["Endring"] = (df["Plass nå"] - df["Plass"]).map(endring)
    vis["Poeng nå"] = df["Poeng nå"]
    for kolonne in ["Snitt poeng", "Gull %", "Topp 4 %", "Nedrykk %"]:
        vis[kolonne] = df[kolonne].round().astype(int)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.axis("off")
    ax.set_title(f"Forventet sluttabell 2026/27, kamper til og med {dato}")
    tabell = ax.table(cellText=vis.values, colLabels=vis.columns, cellLoc="center",
                      colWidths=[1, 2, 1.2, 1.4, 1.6, 1.1, 1.3, 1.5], bbox=[0, 0, 1, 1])
    tabell.auto_set_font_size(False)
    tabell.set_fontsize(11)

    for rad, tekst in enumerate(vis["Endring"], start=1):  # rad 0 er overskriftene
        farge = {"▲": "green", "▼": "red"}.get(tekst[0], "gray")
        tabell[rad, 2].get_text().set_color(farge)

    os.makedirs(os.path.join(PROSJEKT, "figurer"), exist_ok=True)
    fig.savefig(os.path.join(PROSJEKT, "figurer", "sluttabell.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
