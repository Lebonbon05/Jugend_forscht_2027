import cv2
import numpy as np
import math
from itertools import permutations
from pathlib import Path

projekt = Path(__file__).resolve().parent.parent

breite = 640
hoehe = 480

testwinkel = 43
toleranz = 2.5

referenz = [
    (80, 70),
    (250, 50),
    (520, 140),
    (160, 320),
    (390, 245),
    (560, 410)
]

falsche_sterne = [
    (100, 420),
    (320, 100),
    (600, 250)
]


def schwerpunkt(punkte):
    x = sum(p[0] for p in punkte) / len(punkte)
    y = sum(p[1] for p in punkte) / len(punkte)

    return x, y


def drehe_punkte(punkte, winkel_grad):

    cx, cy = schwerpunkt(punkte)

    w = math.radians(winkel_grad)

    ergebnis = []

    for x, y in punkte:

        dx = x - cx
        dy = -(y - cy)

        xn = (
            dx * math.cos(w)
            - dy * math.sin(w)
        )

        yn = (
            dx * math.sin(w)
            + dy * math.cos(w)
        )

        ergebnis.append(
            (
                round(cx + xn),
                round(cy - yn)
            )
        )

    return ergebnis


def erzeuge_bild(punkte):

    bild = np.zeros(
        (hoehe, breite),
        dtype=np.uint8
    )

    for x, y in punkte:

        cv2.circle(
            bild,
            (int(x), int(y)),
            4,
            255,
            -1
        )

    return bild


def erkenne_sterne(bild):

    _, maske = cv2.threshold(
        bild,
        150,
        255,
        cv2.THRESH_BINARY
    )

    anzahl, labels, stats, zentren = \
        cv2.connectedComponentsWithStats(
            maske
        )

    punkte = []

    for i in range(1, anzahl):

        if stats[
            i,
            cv2.CC_STAT_AREA
        ] >= 10:

            punkte.append(
                tuple(zentren[i])
            )

    return punkte


def kartesisch(punkte):

    return np.array(
        [(x, -y) for x, y in punkte],
        dtype=float
    )


def robustes_matching(
    referenz_punkte,
    test_punkte,
    toleranz=2.5
):

    ref = kartesisch(
        referenz_punkte
    )

    test = kartesisch(
        test_punkte
    )

    if len(test) < 2:
        return None, 0

    bestes_ergebnis = None

    for i, j in permutations(
        range(len(ref)),
        2
    ):

        vr = ref[j] - ref[i]

        laenge_ref = np.linalg.norm(
            vr
        )

        for a, b in permutations(
            range(len(test)),
            2
        ):

            vt = test[b] - test[a]

            laenge_test = np.linalg.norm(
                vt
            )

            if abs(
                laenge_ref
                - laenge_test
            ) > 5:
                continue

            winkel = (
                math.atan2(
                    vt[1],
                    vt[0]
                )
                -
                math.atan2(
                    vr[1],
                    vr[0]
                )
            )

            c = math.cos(winkel)
            s = math.sin(winkel)

            R = np.array([
                [c, -s],
                [s, c]
            ])

            verschiebung = (
                test[a]
                - R @ ref[i]
            )

            vorhergesagt = (
                R @ ref.T
            ).T + verschiebung

            distanzen = np.linalg.norm(
                vorhergesagt[:, None, :]
                - test[None, :, :],
                axis=2
            )

            kandidaten = []

            for r in range(len(ref)):

                for t in range(
                    len(test)
                ):

                    if distanzen[
                        r, t
                    ] <= toleranz:

                        kandidaten.append(
                            (
                                distanzen[r, t],
                                r,
                                t
                            )
                        )

            benutzt_ref = set()
            benutzt_test = set()

            matches = []

            for distanz, r, t in sorted(
                kandidaten
            ):

                if (
                    r not in benutzt_ref
                    and
                    t not in benutzt_test
                ):

                    benutzt_ref.add(r)
                    benutzt_test.add(t)

                    matches.append(
                        distanz
                    )

            anzahl_matches = len(
                matches
            )

            mittlere_abweichung = (
                np.mean(matches)
                if matches
                else 999
            )

            score = (
                anzahl_matches,
                -mittlere_abweichung
            )

            if (
                bestes_ergebnis is None
                or
                score
                > bestes_ergebnis[0]
            ):

                bestes_ergebnis = (
                    score,
                    winkel
                )

    if bestes_ergebnis is None:
        return None, 0

    winkel = bestes_ergebnis[1]

    grad = math.degrees(
        winkel
    )

    grad = (
        grad + 180
    ) % 360 - 180

    matches = (
        bestes_ergebnis[0][0]
    )

    return grad, matches


gedreht = drehe_punkte(
    referenz,
    testwinkel
)


print(
    "ROBUSTHEITSTEST: FEHLENDE STERNE"
)

print(
    "---------------------------------------------"
)


for fehlend in [0, 1, 2, 3]:

    if fehlend == 0:

        testpunkte = gedreht.copy()

    else:

        testpunkte = gedreht[
            :len(gedreht) - fehlend
        ]

    bild = erzeuge_bild(
        testpunkte
    )

    erkannt = erkenne_sterne(
        bild
    )

    winkel, matches = \
        robustes_matching(
            referenz,
            erkannt,
            toleranz
        )

    if winkel is None:

        print(
            f"Fehlend: {fehlend} | "
            "Keine Winkelbestimmung möglich"
        )

    else:

        fehler = abs(
            testwinkel
            - winkel
        )

        print(
            f"Fehlend: {fehlend} | "
            f"Erkannt: {len(erkannt)} | "
            f"Matches: {matches} | "
            f"Winkel: {winkel:.2f}° | "
            f"Fehler: {fehler:.2f}°"
        )

    cv2.imwrite(
        str(
            projekt
            / "ergebnisse"
            / f"fehlende_sterne_{fehlend}.png"
        ),
        bild
    )


print()

print(
    "ROBUSTHEITSTEST: ZUSÄTZLICHE STERNE"
)

print(
    "---------------------------------------------"
)


for extra in [0, 1, 2, 3]:

    testpunkte = (
        gedreht.copy()
        + falsche_sterne[:extra]
    )

    bild = erzeuge_bild(
        testpunkte
    )

    erkannt = erkenne_sterne(
        bild
    )

    winkel, matches = \
        robustes_matching(
            referenz,
            erkannt,
            toleranz
        )

    if winkel is None:

        print(
            f"Zusätzlich: {extra} | "
            "Keine Winkelbestimmung möglich"
        )

    else:

        fehler = abs(
            testwinkel
            - winkel
        )

        print(
            f"Zusätzlich: {extra} | "
            f"Erkannt: {len(erkannt)} | "
            f"Matches: {matches} | "
            f"Winkel: {winkel:.2f}° | "
            f"Fehler: {fehler:.2f}°"
        )

    cv2.imwrite(
        str(
            projekt
            / "ergebnisse"
            / f"zusaetzliche_sterne_{extra}.png"
        ),
        bild
    )