import math
import numpy as np

sterne_referenz = [
    (80, 70),
    (250, 50),
    (520, 140),
    (160, 320),
    (390, 245),
    (560, 410)
]

testwinkel = [12, 27, 43, 71, 88]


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


def bestimme_drehwinkel(referenz, test):

    cx_ref, cy_ref = schwerpunkt(referenz)
    cx_test, cy_test = schwerpunkt(test)

    winkel_differenzen = []

    for (xr, yr), (xt, yt) in zip(referenz, test):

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

        differenz = math.degrees(
            winkel_test - winkel_ref
        )

        differenz = (
            differenz + 180
        ) % 360 - 180

        winkel_differenzen.append(
            differenz
        )

    return sum(winkel_differenzen) / len(
        winkel_differenzen
    )


fehler_liste = []

print("DREHWINKELBESTIMMUNG")
print("---------------------------------------------")

for winkel in testwinkel:

    test_sterne = drehe_punkte(
        sterne_referenz,
        winkel
    )

    berechneter_winkel = bestimme_drehwinkel(
        sterne_referenz,
        test_sterne
    )

    fehler = abs(
        winkel - berechneter_winkel
    )

    fehler_liste.append(fehler)

    print(
        f"Vorgegeben: {winkel:5.1f}° | "
        f"Berechnet: {berechneter_winkel:6.2f}° | "
        f"Fehler: {fehler:.2f}°"
    )


print()
print(
    f"Mittlerer Winkelfehler: "
    f"{np.mean(fehler_liste):.3f}°"
)

print(
    f"Maximaler Winkelfehler: "
    f"{np.max(fehler_liste):.3f}°"
)