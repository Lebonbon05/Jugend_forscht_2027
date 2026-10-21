import cv2
import numpy as np
import math
from itertools import combinations
from pathlib import Path

projekt = Path(__file__).resolve().parent.parent

breite = 640
hoehe = 480

mitte = (breite // 2, hoehe // 2)

winkel = 30

sterne_original = [
    (80, 70),
    (250, 50),
    (520, 140),
    (160, 320),
    (390, 245),
    (560, 410)
]


def erzeuge_bild(punkte):

    bild = np.zeros((hoehe, breite), dtype=np.uint8)

    for x, y in punkte:
        cv2.circle(bild, (x, y), 4, 255, -1)

    return bild


def drehe_punkte(punkte, winkel_grad, mittelpunkt):

    cx, cy = mittelpunkt

    winkel_rad = math.radians(winkel_grad)

    gedreht = []

    for x, y in punkte:

        dx = x - cx
        dy = -(y - cy)

        dx_neu = (
            dx * math.cos(winkel_rad)
            - dy * math.sin(winkel_rad)
        )

        dy_neu = (
            dx * math.sin(winkel_rad)
            + dy * math.cos(winkel_rad)
        )

        x_neu = round(cx + dx_neu)
        y_neu = round(cy - dy_neu)

        gedreht.append((x_neu, y_neu))

    return gedreht


def erkenne_sterne(bild):

    _, maske = cv2.threshold(
        bild,
        150,
        255,
        cv2.THRESH_BINARY
    )

    anzahl, labels, stats, zentren = (
        cv2.connectedComponentsWithStats(maske)
    )

    return zentren[1:]


def berechne_abstaende(punkte):

    abstaende = []

    for punkt_a, punkt_b in combinations(punkte, 2):

        x1, y1 = punkt_a
        x2, y2 = punkt_b

        d = math.sqrt(
            (x2 - x1) ** 2
            + (y2 - y1) ** 2
        )

        abstaende.append(d)

    return sorted(abstaende)


def markiere_sterne(bild, zentren):

    ergebnis = cv2.cvtColor(
        bild,
        cv2.COLOR_GRAY2BGR
    )

    for x, y in zentren:

        cv2.circle(
            ergebnis,
            (round(x), round(y)),
            10,
            (0, 255, 0),
            1
        )

    return ergebnis


sterne_gedreht = drehe_punkte(
    sterne_original,
    winkel,
    mitte
)

bild_original = erzeuge_bild(
    sterne_original
)

bild_gedreht = erzeuge_bild(
    sterne_gedreht
)


cv2.imwrite(
    str(projekt / "bilder" / "sternmuster_original.png"),
    bild_original
)

cv2.imwrite(
    str(projekt / "bilder" / "sternmuster_gedreht.png"),
    bild_gedreht
)


zentren_original = erkenne_sterne(
    bild_original
)

zentren_gedreht = erkenne_sterne(
    bild_gedreht
)


abstaende_original = berechne_abstaende(
    zentren_original
)

abstaende_gedreht = berechne_abstaende(
    zentren_gedreht
)


print(
    f"Erkannte Sterne im Original: {len(zentren_original)}"
)

print(
    f"Erkannte Sterne im gedrehten Bild: {len(zentren_gedreht)}"
)

print(
    f"Berechnete Sternpaare je Bild: {len(abstaende_original)}"
)

print()

print("Vergleich der sortierten Abstände:")

abweichungen = []

for i, (d1, d2) in enumerate(
    zip(abstaende_original, abstaende_gedreht),
    start=1
):

    abweichung = abs(d1 - d2)

    abweichungen.append(abweichung)

    print(
        f"{i:2d}: "
        f"Original = {d1:7.2f} px | "
        f"Gedreht = {d2:7.2f} px | "
        f"Abweichung = {abweichung:.2f} px"
    )


print()

print(
    f"Mittlere Abweichung: {np.mean(abweichungen):.2f} px"
)

print(
    f"Maximale Abweichung: {np.max(abweichungen):.2f} px"
)


markiert_original = markiere_sterne(
    bild_original,
    zentren_original
)

markiert_gedreht = markiere_sterne(
    bild_gedreht,
    zentren_gedreht
)


cv2.imwrite(
    str(
        projekt
        / "ergebnisse"
        / "sternmuster_original_markiert.png"
    ),
    markiert_original
)

cv2.imwrite(
    str(
        projekt
        / "ergebnisse"
        / "sternmuster_gedreht_markiert.png"
    ),
    markiert_gedreht
)