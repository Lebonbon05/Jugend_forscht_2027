import csv
from pathlib import Path

import numpy as np

from scipy.ndimage import (
    gaussian_filter,
    median_filter
)

from matplotlib.figure import Figure

from sternsensor import (
    REFERENCE,
    rotate,
    make_image,
    detect,
    match
)


# ==========================================
# FORSCHUNGSTAG 21
# RAUSCHUNTERDRUECKUNG DURCH BILDFILTER
# ==========================================

root = Path(__file__).resolve().parents[1]

daten = root / "daten"
bilder = root / "ergebnisse"

daten.mkdir(exist_ok=True)
bilder.mkdir(exist_ok=True)


# ==========================================
# 1. VERSUCHSPARAMETER
# ==========================================

mitte = np.array([320.0, 240.0])

ref = mitte + 0.75 * (
    np.asarray(REFERENCE, float) - mitte
)

soll = 43.0
grenze = 0.5

stufen = [0, 10, 20, 25, 30, 40]

namen = [
    "Ohne",
    "Gauss",
    "Median"
]

punkte = rotate(ref.copy(), soll)

zeilen = []


# ==========================================
# 2. BILDFILTER
# ==========================================

def varianten(bild):

    # Gaussfilter mit 3x3 Pixeln

    g = gaussian_filter(
        bild.astype(float),
        sigma=0.8,
        radius=1,
        axes=(0, 1)
    )

    if np.issubdtype(
        bild.dtype,
        np.integer
    ):
        g = np.rint(g)

    # Medianfilter mit 3x3 Pixeln

    m = median_filter(
        bild,
        size=3,
        axes=(0, 1)
    )

    return (
        bild.copy(),
        g.astype(bild.dtype),
        m
    )


# ==========================================
# 3. AUTOMATISIERTE VERSUCHE
# ==========================================

print("=" * 60)
print("FORSCHUNGSTAG 21 - FILTERVERGLEICH")
print("303 AUSWERTUNGEN")
print("=" * 60)

for sigma in stufen:

    anzahl = 1 if sigma == 0 else 20

    for i in range(anzahl):

        seed = 21000 + 100 * sigma + i

        bild = make_image(
            punkte.copy(),
            noise=sigma,
            gradient=0,
            brightness=180,
            seed=seed
        )

        # Identisches Bild fuer alle Verfahren

        for name, testbild in zip(
            namen,
            varianten(bild)
        ):

            erkannt = detect(testbild)

            winkel, _ = match(
                ref.copy(),
                erkannt
            )

            # Ueberpruefung der Winkelbestimmung

            if (
                winkel is None
                or not np.isfinite(winkel)
            ):

                winkel = None
                fehler = None
                status = "kein Winkel"

            else:

                winkel = float(winkel) % 360

                fehler = abs(
                    (winkel - soll + 180)
                    % 360 - 180
                )

                if fehler <= grenze:
                    status = "ok"

                else:
                    status = "zu ungenau"

            # Messwerte speichern

            zeilen.append({

                "sigma": sigma,
                "seed": seed,
                "filter": name,
                "punkte": len(erkannt),
                "soll": soll,
                "ist": winkel,
                "fehler": fehler,
                "status": status

            })

    print(
        f"Rauschintensitaet {sigma} abgeschlossen"
    )


# ==========================================
# 4. CSV-DATEI SPEICHERN
# ==========================================

with (daten / "tag21_filtertest.csv").open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(zeilen[0])
    )

    writer.writeheader()

    writer.writerows(zeilen)


# ==========================================
# 5. STATISTISCHE AUSWERTUNG
# ==========================================

fig = Figure(
    figsize=(10, 5),
    layout="constrained"
)

ax = fig.subplots()

x = np.arange(len(stufen))

print("\n" + "=" * 65)
print("ERGEBNISSE DES FILTERVERGLEICHS")
print("=" * 65)

print(
    "Filter  Sigma    OK    Ohne Winkel"
    "   Punkte   MAE (Grad)"
)

print("-" * 65)

for j, name in enumerate(namen):

    quoten = []

    for s in stufen:

        gruppe = [

            r for r in zeilen

            if r["filter"] == name
            and r["sigma"] == s

        ]

        n = len(gruppe)

        # Erfolgreiche Messungen

        ok = sum(
            r["status"] == "ok"
            for r in gruppe
        )

        # Berechenbare Winkelfehler

        werte = [

            r["fehler"]

            for r in gruppe

            if r["fehler"] is not None

        ]

        fehlt = n - len(werte)

        # Mittlerer absoluter Winkelfehler

        if werte:

            mae = f"{np.mean(werte):.5f}"

        else:

            mae = "-"

        # Mittlere Anzahl erkannter Punkte

        p = np.mean([

            r["punkte"]
            for r in gruppe

        ])

        # Erfolgsquote

        quoten.append(
            100 * ok / n
        )

        print(
            f"{name:<7} "
            f"{s:>4} "
            f"{ok:>3}/{n:<2} "
            f"{fehlt:>9} "
            f"{p:>10.2f} "
            f"{mae:>11}"
        )


    # ======================================
    # 6. DIAGRAMM ERSTELLEN
    # ======================================

    ax.bar(
        x + (j - 1) * 0.25,
        quoten,
        width=0.24,
        label=name
    )


ax.set_xticks(
    x,
    [str(s) for s in stufen]
)

ax.set(

    xlabel="Rauschintensität σ",

    ylabel="Erfolgsquote (%)",

    title="Filtervergleich bei 43° "
          "(Toleranz ±0,5°)",

    ylim=(0, 105)

)

ax.legend(
    loc="upper left",
    bbox_to_anchor=(1, 1)
)

fig.savefig(

    bilder / "tag21_filtertest.png",

    dpi=160

)


# ==========================================
# 7. ABSCHLUSS
# ==========================================

print("\n" + "=" * 65)

print(
    f"Fertig: {len(zeilen)} Auswertungen"
)

print("CSV-Datei gespeichert.")
print("Diagramm gespeichert.")

print("=" * 65)