import cv2
import numpy as np
from pathlib import Path

projekt = Path(__file__).resolve().parent.parent

breite = 640
hoehe = 480
schwellenwert = 150

sterne = [
    (80, 70),
    (250, 50),
    (520, 140),
    (160, 320),
    (390, 245),
    (560, 410)
]

stoerlicht_tests = [0, 50, 100, 140, 170, 200]
helligkeits_tests = [255, 220, 190, 170, 155, 145, 130]


def erkenne_sterne(bild):

    _, maske = cv2.threshold(
        bild,
        schwellenwert,
        255,
        cv2.THRESH_BINARY
    )

    anzahl, labels, stats, zentren = \
        cv2.connectedComponentsWithStats(maske)

    erkannte = []

    for i in range(1, anzahl):

        flaeche = stats[i, cv2.CC_STAT_AREA]

        # Echte Sterne haben in unserem Test eine kleine,
        # aber zusammenhängende Fläche.
        if 10 <= flaeche <= 200:
            erkannte.append(tuple(zentren[i]))

    return erkannte


def sternbild_mit_stoerlicht(staerke):

    # Seitlich zunehmende Hintergrundhelligkeit
    gradient = np.linspace(
        0,
        staerke,
        breite,
        dtype=np.float32
    )

    bild = np.tile(
        gradient,
        (hoehe, 1)
    )

    bild = np.clip(
        bild,
        0,
        255
    ).astype(np.uint8)

    # Helle Sterne hinzufügen
    for x, y in sterne:
        cv2.circle(
            bild,
            (x, y),
            4,
            255,
            -1
        )

    return bild


def sternbild_mit_helligkeit(helligkeit):

    bild = np.full(
        (hoehe, breite),
        20,
        dtype=np.uint8
    )

    for x, y in sterne:
        cv2.circle(
            bild,
            (x, y),
            4,
            helligkeit,
            -1
        )

    return bild


print("TEST A: STOERLICHT")
print("--------------------------------")

for staerke in stoerlicht_tests:

    bild = sternbild_mit_stoerlicht(
        staerke
    )

    erkannt = erkenne_sterne(
        bild
    )

    print(
        f"Stoerlicht = {staerke:3d} | "
        f"Erkannte Sterne: {len(erkannt)}"
    )

    cv2.imwrite(
        str(
            projekt
            / "ergebnisse"
            / f"stoerlicht_{staerke}.png"
        ),
        bild
    )


print()
print("TEST B: STERNHELLIGKEIT")
print("--------------------------------")

for helligkeit in helligkeits_tests:

    bild = sternbild_mit_helligkeit(
        helligkeit
    )

    erkannt = erkenne_sterne(
        bild
    )

    print(
        f"Helligkeit = {helligkeit:3d} | "
        f"Erkannte Sterne: {len(erkannt)}"
    )

    cv2.imwrite(
        str(
            projekt
            / "ergebnisse"
            / f"sternhelligkeit_{helligkeit}.png"
        ),
        bild
    )