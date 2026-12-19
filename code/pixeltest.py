import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from sternsensor import REFERENCE


# ==========================================
# FORSCHUNGSTAG 20
# EINFLUSS DER PIXELAUFLOESUNG
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "daten"
OUT = ROOT / "ergebnisse"

DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)


# Referenzmuster aus Forschungstag 19

P = 0.75 * (
    np.asarray(REFERENCE, dtype=float)
    - [320, 240]
) * [1, -1]

WINKEL = np.arange(360)


# ==========================================
# 1. MESSWERTE VON TAG 19 EINLESEN
# ==========================================

def tag19():

    datei = DATA / "tag19_einzelwerte.csv"

    if not datei.exists():
        print("Tag-19-CSV fehlt.")
        return None

    with datei.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        werte = {
            int(float(r["soll_grad"])):
            float(r["fehler_grad"])

            for r in csv.DictReader(f)

            if float(r["sigma"]) == 0
        }

    if set(werte) != set(range(360)):
        raise ValueError(
            "Messwerte aus Tag 19 unvollstaendig."
        )

    return np.array(
        [werte[w] for w in WINKEL]
    )


# ==========================================
# 2. SIMULATION DER PIXELAUFLOESUNG
# ==========================================

def modell(faktor, runden, versatz):

    ref = P * faktor

    a = ref - ref.mean(axis=0)

    fehler = []

    for grad in WINKEL:

        t = np.deg2rad(grad)

        c = np.cos(t)
        s = np.sin(t)

        rotationsmatrix = np.array([
            [c, s],
            [-s, c]
        ])

        bild = ref @ rotationsmatrix

        bild = bild + [versatz, 0]

        # Rundung auf ganze Pixel

        if runden:

            bild = np.rint(
                np.round(bild, 10)
            )

        # Schwerpunkt berechnen

        b = bild - bild.mean(axis=0)

        # Drehwinkel bestimmen

        skalar = np.sum(a * b)

        kreuz = np.sum(
            a[:, 0] * b[:, 1]
            - a[:, 1] * b[:, 0]
        )

        ist = np.degrees(
            np.arctan2(kreuz, skalar)
        )

        # Absoluter Winkelfehler

        differenz = abs(
            (ist - grad + 180) % 360 - 180
        )

        fehler.append(differenz)

    return np.array(fehler)


# ==========================================
# 3. 90-GRAD-PERIODIZITAET
# ==========================================

def delta90(e):

    return np.max(
        np.abs(e - np.roll(e, -90))
    )


# ==========================================
# 4. VERSUCHSREIHEN DURCHFUEHREN
# ==========================================

print("=" * 60)
print("FORSCHUNGSTAG 20 - PIXELTEST")
print("1800 MODELLVERSUCHE")
print("=" * 60)

alt = tag19()

reihen = {

    "Ohne Rundung":
        modell(1, False, 0),

    "320x240":
        modell(0.5, True, 0),

    "640x480":
        modell(1, True, 0),

    "1280x960":
        modell(2, True, 0),

    "640x480 + 0.25 px":
        modell(1, True, 0.25)

}

if alt is not None:

    reihen["Tag 19 (sigma 0)"] = alt


# ==========================================
# 5. ERGEBNISSE AUSGEBEN UND SPEICHERN
# ==========================================

print("\nAlle Winkelfehler in Grad\n")

print(
    f"{'Reihe':<20}"
    f"{'Mittel':>11}"
    f"{'Maximum':>11}"
    f"{'Delta90':>11}"
)

print("-" * 60)

with (DATA / "tag20_pixeltest.csv").open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "reihe",
        "soll_grad",
        "absoluter_fehler_grad"
    ])

    for name, e in reihen.items():

        print(
            f"{name:<20}"
            f"{e.mean():11.6f}"
            f"{e.max():11.6f}"
            f"{delta90(e):11.6f}"
        )

        writer.writerows(

            (name, w, wert)

            for w, wert in enumerate(e)

        )


# ==========================================
# 6. DIAGRAMME ERSTELLEN
# ==========================================

fig = Figure(
    figsize=(10, 7),
    layout="constrained"
)

oben, unten = fig.subplots(2, 1)

vergleich = [

    (
        oben,
        "Tag 19 (sigma 0)"
        if alt is not None
        else "640x480"
    ),

    (
        unten,
        "640x480 + 0.25 px"
    )

]

for ax, name in vergleich:

    e = reihen[name]

    ax.plot(
        range(90),
        e[:90],
        color="#175a81",
        label="0 bis 89 Grad"
    )

    ax.scatter(
        range(90),
        e[90:180],
        s=15,
        color="#d66122",
        label="90 bis 179 Grad"
    )

    ax.set(
        title=name,
        ylabel="Absoluter Fehler (°)",
        xlim=(-1, 90)
    )

    ax.set_ylim(bottom=0)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1, 1)
    )

    ax.grid(alpha=0.2)


unten.set_xlabel(
    "Winkel im jeweiligen Viertelkreis (°)"
)

fig.savefig(
    OUT / "tag20_pixeltest.png",
    dpi=160
)


# ==========================================
# 7. ABSCHLUSS
# ==========================================

print("\n" + "=" * 60)
print("ALLE 1800 MODELLVERSUCHE ABGESCHLOSSEN")
print("CSV-Datei gespeichert.")
print("Diagramm gespeichert.")
print("=" * 60)