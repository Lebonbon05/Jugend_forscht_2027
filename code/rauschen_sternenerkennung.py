import cv2
import numpy as np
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

rauschstaerken = [0, 20, 40, 60, 80]

np.random.seed(42)


def erzeuge_sternbild():
    bild = np.zeros((hoehe, breite), dtype=np.uint8)

    for x, y in sterne:
        cv2.circle(bild, (x, y), 4, 255, -1)

    return bild


def fuege_rauschen_hinzu(bild, sigma):
    if sigma == 0:
        return bild.copy()

    rauschen = np.random.normal(
        0,
        sigma,
        bild.shape
    )

    verrauscht = bild.astype(np.float32) + rauschen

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

    erkannte_sterne = []

    for i in range(1, anzahl):

        flaeche = stats[i, cv2.CC_STAT_AREA]

        if flaeche >= 10:
            erkannte_sterne.append(zentren[i])

    return erkannte_sterne


original = erzeuge_sternbild()

print("RAUSCHTEST DER STERNENERKENNUNG")
print("--------------------------------")

for sigma in rauschstaerken:

    testbild = fuege_rauschen_hinzu(
        original,
        sigma
    )

    erkannte_sterne = erkenne_sterne(
        testbild
    )

    print(
        f"Sigma = {sigma:2d} | "
        f"Erkannte Sterne: {len(erkannte_sterne)}"
    )

    cv2.imwrite(
        str(
            projekt
            / "ergebnisse"
            / f"rauschen_sigma_{sigma}.png"
        ),
        testbild
    )