import cv2
import numpy as np
import math
from itertools import combinations
from pathlib import Path

projekt = Path(__file__).resolve().parent.parent

breite = 640
hoehe = 480
mitte = (breite // 2, hoehe // 2)

toleranz = 1.0

referenz_sterne = [
    (80, 70),
    (250, 50),
    (520, 140),
    (160, 320),
    (390, 245),
    (560, 410)
]

anderes_muster = [
    (80, 70),
    (250, 50),
    (520, 140),
    (160, 320),
    (390, 245),
    (500, 370)
]


def erzeuge_bild(punkte):
    bild = np.zeros((hoehe, breite), dtype=np.uint8)

    for x, y in punkte:
        cv2.circle(bild, (x, y), 4, 255, -1)

    return bild


def drehe_punkte(punkte, winkel_grad):
    cx, cy = mitte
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


def berechne_fingerabdruck(punkte):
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


def vergleiche_muster(referenz, test):
    if len(referenz) != len(test):
        return False, None, None

    abweichungen = [
        abs(a - b)
        for a, b in zip(referenz, test)
    ]

    mittel = np.mean(abweichungen)
    maximum = np.max(abweichungen)

    erkannt = maximum <= toleranz

    return erkannt, mittel, maximum


referenz_bild = erzeuge_bild(referenz_sterne)

referenz_zentren = erkenne_sterne(
    referenz_bild
)

referenz_fingerabdruck = berechne_fingerabdruck(
    referenz_zentren
)


winkel_tests = [0, 15, 30, 45, 60]

print("POSITIVTESTS")
print("-----------------------------")

for winkel in winkel_tests:

    gedrehte_sterne = drehe_punkte(
        referenz_sterne,
        winkel
    )

    testbild = erzeuge_bild(
        gedrehte_sterne
    )

    test_zentren = erkenne_sterne(
        testbild
    )

    test_fingerabdruck = berechne_fingerabdruck(
        test_zentren
    )

    erkannt, mittel, maximum = vergleiche_muster(
        referenz_fingerabdruck,
        test_fingerabdruck
    )

    entscheidung = "JA" if erkannt else "NEIN"

    print(
        f"{winkel:2d}° | "
        f"MUSTER ERKANNT: {entscheidung} | "
        f"Mittlere Abweichung: {mittel:.2f} px | "
        f"Maximale Abweichung: {maximum:.2f} px"
    )


print()
print("NEGATIVTEST")
print("-----------------------------")

anderes_bild = erzeuge_bild(
    anderes_muster
)

andere_zentren = erkenne_sterne(
    anderes_bild
)

anderer_fingerabdruck = berechne_fingerabdruck(
    andere_zentren
)

erkannt, mittel, maximum = vergleiche_muster(
    referenz_fingerabdruck,
    anderer_fingerabdruck
)

entscheidung = "JA" if erkannt else "NEIN"

print(
    f"Anderes Muster | "
    f"MUSTER ERKANNT: {entscheidung} | "
    f"Mittlere Abweichung: {mittel:.2f} px | "
    f"Maximale Abweichung: {maximum:.2f} px"
)