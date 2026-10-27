import cv2
import numpy as np
import math
from pathlib import Path

projekt = Path(__file__).resolve().parent.parent

breite = 640
hoehe = 480

sterne = [
    (80, 70),
    (250, 50),
    (520, 140),
    (160, 320),
    (390, 245),
    (560, 410)
]

testwinkel = 43
rauschstaerken = [0, 20, 40, 60, 80]
wiederholungen = 10


def schwerpunkt(punkte):
    x = sum(p[0] for p in punkte) / len(punkte)
    y = sum(p[1] for p in punkte) / len(punkte)
    return x, y


def drehe_punkte(punkte, winkel_grad):
    cx, cy = schwerpunkt(punkte)

    winkel = math.radians(winkel_grad)

    gedreht = []

    for x, y in punkte:

        dx = x - cx
        dy = -(y - cy)

        dx_neu = (
            dx * math.cos(winkel)
            - dy * math.sin(winkel)
        )

        dy_neu = (
            dx * math.sin(winkel)
            + dy * math.cos(winkel)
        )

        x_neu = round(cx + dx_neu)
        y_neu = round(cy - dy_neu)

        gedreht.append((x_neu, y_neu))

    return gedreht


def erzeuge_bild(punkte):

    bild = np.zeros(
        (hoehe, breite),
        dtype=np.uint8
    )

    for x, y in punkte:
        cv2.circle(
            bild,
            (x, y),
            4,
            255,
            -1
        )

    return bild


def fuege_rauschen_hinzu(bild, sigma):

    if sigma == 0:
        return bild.copy()

    rauschen = np.random.normal(
        0,
        sigma,
        bild.shape
    )

    verrauscht = (
        bild.astype(np.float32)
        + rauschen
    )

    verrauscht = np.clip(
        verrauscht,
        0,
        255
    )

    return verrauscht.astype(np.uint8)


def erkenne_sterne(bild):

    _, maske = cv2.threshold(
        bild,
        150,
        255,
        cv2.THRESH_BINARY
    )

    anzahl, labels, stats, zentren = \
        cv2.connectedComponentsWithStats(maske)

    erkannte = []

    for i in range(1, anzahl):

        flaeche = stats[
            i,
            cv2.CC_STAT_AREA
        ]

        if flaeche >= 10:
            erkannte.append(
                tuple(zentren[i])
            )

    return erkannte


def sortiere_nach_referenz(
    erkannte,
    erwartete
):

    zugeordnet = []

    noch_frei = list(erkannte)

    for ex, ey in erwartete:

        bester = min(
            noch_frei,
            key=lambda p:
            (p[0] - ex) ** 2
            + (p[1] - ey) ** 2
        )

        zugeordnet.append(bester)
        noch_frei.remove(bester)

    return zugeordnet


def bestimme_drehwinkel(
    referenz,
    test
):

    cx_ref, cy_ref = schwerpunkt(
        referenz
    )

    cx_test, cy_test = schwerpunkt(
        test
    )

    differenzen = []

    for (xr, yr), (xt, yt) in zip(
        referenz,
        test
    ):

        dx_ref = xr - cx_ref
        dy_ref = -(yr - cy_ref)

        dx_test = xt - cx_test
        dy_test = -(yt - cy_test)

        winkel_ref = math.atan2(
            dy_ref,
            dx_ref
        )

        winkel_test = math.atan2(
            dy_test,
            dx_test
        )

        diff = math.degrees(
            winkel_test
            - winkel_ref
        )

        diff = (
            diff + 180
        ) % 360 - 180

        differenzen.append(diff)

    return np.mean(differenzen)


gedrehte_sterne = drehe_punkte(
    sterne,
    testwinkel
)

original = erzeuge_bild(
    gedrehte_sterne
)

print("RAUSCHTEST DER WINKELBESTIMMUNG")
print("-------------------------------------------")

for sigma in rauschstaerken:

    fehler_liste = []
    sternzahlen = []

    for versuch in range(
        wiederholungen
    ):

        bild = fuege_rauschen_hinzu(
            original,
            sigma
        )

        erkannte = erkenne_sterne(
            bild
        )

        sternzahlen.append(
            len(erkannte)
        )

        if len(erkannte) == 6:

            zugeordnet = \
                sortiere_nach_referenz(
                    erkannte,
                    gedrehte_sterne
                )

            winkel = \
                bestimme_drehwinkel(
                    sterne,
                    zugeordnet
                )

            fehler = abs(
                testwinkel
                - winkel
            )

            fehler_liste.append(
                fehler
            )

    if len(fehler_liste) > 0:

        print(
            f"Sigma = {sigma:2d} | "
            f"Sterne: {min(sternzahlen)}-{max(sternzahlen)} | "
            f"Mittlerer Fehler: {np.mean(fehler_liste):.3f}° | "
            f"Maximaler Fehler: {np.max(fehler_liste):.3f}°"
        )

    else:

        print(
            f"Sigma = {sigma:2d} | "
            f"Keine gültige Winkelmessung"
        )