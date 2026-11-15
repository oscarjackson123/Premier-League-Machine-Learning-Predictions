import os
import glob
import pandas as pd

# Stier relativt til prosjektmappa, så koden virker uansett hvor repoet er klonet
PROSJEKT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROSJEKT, "data")

# football-data.co.uk bruker andre lagnavn enn terminlista for 2026/27
LAGNAVN = {"Man United": "Man Utd", "Tottenham": "Spurs"}


def les_sesong(sti):
    # TODO (Oscar): les én sesongfil og returner en DataFrame.
    #
    # Krav:
    #  - encoding="latin-1"
    #  - noen gamle filer har rader med flere felt enn headeren. Ikke kast dem
    #    (det er det on_bad_lines="skip" gjør, og det mistet 90 kamper).
    #    Kutt dem heller til header-lengden.
    #  - fjern rader der FTR mangler (tom rad nederst i 2015.csv)
    #  - legg til kolonnen "Sesong" = året sesongen slutter, hentet fra filnavnet
    #    (2004.csv -> 2004, altså sesongen 2003/04)
    raise NotImplementedError


def last_alt():
    # TODO (Oscar): les alle sesongfilene (ikke 2027.csv, det er terminlista),
    # slå dem sammen, og:
    #  - parse Date (dayfirst=True, format="mixed")
    #  - sorter på Date med kind="stable" (stabil sortering gir samme rekkefølge hver gang)
    #  - map lagnavn med LAGNAVN
    #  - legg til HomePoints og AwayPoints (3/1/0)
    #  - valider: assert at hver sesong har 380 kamper, og at FTR bare er H/D/A.
    #    En assert som feiler høyt er bedre enn data som er stille feil.
    raise NotImplementedError
