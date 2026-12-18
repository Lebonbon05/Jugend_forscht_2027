"""Forschungstag 19: Winkeltest für den Sternsensor V1.0."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sternsensor import REFERENCE, rotate, make_image, detect, match

# 1. Einstellungen
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "daten"
OUT = ROOT / "ergebnisse"

DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

CENTER = np.array([320.0, 240.0])

REF = CENTER + 0.75 * (
    np.asarray(REFERENCE, dtype=float) - CENTER
)

LIMIT = 0.5
rows = []


# 2. Kleinster Winkelabstand auf dem Kreis
def error_deg(measured, target):
    return abs((measured - target + 180) % 360 - 180)


assert np.isclose(error_deg(359.9, 0.1), 0.2)
assert np.isclose(error_deg(0, 360), 0)


# 3. Pro Winkel ein sauberes und
# drei verrauschte Bilder

print("TAG 19 - WINKELTEST MIT 1440 VERSUCHEN")

for target in range(360):

    points = np.asarray(
        rotate(REF.copy(), target)
    )

    # Kontrolle des Bildrandes
    if not np.all(
        (points >= 10) &
        (points < [630, 470])
    ):
        raise ValueError(
            f"Stern zu nah am Bildrand bei {target} Grad"
        )

    for rep, sigma in enumerate([0, 10, 10, 10]):

        seed = 19000 + 4 * target + rep

        image = make_image(
            points,
            noise=sigma,
            gradient=0,
            brightness=180,
            seed=seed
        )

        observed = detect(image)

        angle, pairs = match(
            REF, observed
        )

        if angle is None or not np.isfinite(angle):

            angle = None
            error = None
            status = "kein Winkel"

        else:

            angle = float(angle) % 360

            error = error_deg(
                angle, target
            )

            status = (
                "ok" if error <= LIMIT
                else "ausser Toleranz"
            )

        rows.append({
            "soll_grad": target,
            "sigma": sigma,
            "lauf": rep,
            "seed": seed,
            "punkte": len(observed),
            "zugeordnet": (
                len(pairs)
                if pairs is not None else 0
            ),
            "ist_grad": angle,
            "fehler_grad": error,
            "status": status
        })

    if (target + 1) % 60 == 0:

        print(
            f"{len(rows)} / 1440 "
            "Versuche abgeschlossen"
        )


# 4. Einzelmessungen speichern

with (DATA / "tag19_einzelwerte.csv").open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)


# 5. Beide Messreihen getrennt auswerten

fig, axes = plt.subplots(
    2, 1,
    figsize=(11, 7),
    sharex=True
)

for sigma, color in [
    (0, "navy"),
    (10, "darkorange")
]:

    group = [
        r for r in rows
        if r["sigma"] == sigma
    ]

    valid = [
        r for r in group
        if r["fehler_grad"] is not None
    ]

    ok = sum(
        r["status"] == "ok"
        for r in group
    )

    wrong = len(valid) - ok
    missing = len(group) - len(valid)

    print(f"\nRauschintensitaet: {sigma}")

    print(
        f"Erfolgreich: {ok}/{len(group)} "
        f"({100*ok/len(group):.2f} %)"
    )

    print(
        f"Ausser Toleranz: {wrong} | "
        f"Kein Winkel: {missing}"
    )

    if valid:

        errors = [
            r["fehler_grad"]
            for r in valid
        ]

        worst = max(
            valid,
            key=lambda r: r["fehler_grad"]
        )

        print(
            f"Mittlerer absoluter Fehler: "
            f"{np.mean(errors):.5f} Grad"
        )

        print(
            f"Maximaler Fehler: "
            f"{max(errors):.5f} Grad"
        )

        print(
            f"Beispiel mit maximalem Fehler: "
            f"Soll {worst['soll_grad']} Grad,"
            f" Ist {worst['ist_grad']:.5f} Grad"
        )

    else:

        print(
            "Keine Winkel ausgegeben, "
            "Fehler nicht berechenbar."
        )


    # 6. Diagramm der Winkelfehler

    axes[0].scatter(
        [r["soll_grad"] for r in valid],
        [r["fehler_grad"] for r in valid],
        s=9,
        alpha=0.65,
        color=color,
        label=f"σ = {sigma}"
    )


    # 7. Erfolgsquote je Sollwinkel

    rates = []

    for target in range(360):

        tests = [
            r for r in group
            if r["soll_grad"] == target
        ]

        rates.append(
            100 * sum(
                r["status"] == "ok"
                for r in tests
            ) / len(tests)
        )

    axes[1].scatter(
        range(360),
        rates,
        s=22 if sigma == 0 else 6,
        color=color,
        label=f"σ = {sigma}"
    )


# 8. Diagramme beschriften

axes[0].set_ylabel(
    "Absoluter Winkelfehler (°)"
)

axes[0].set_ylim(bottom=0)

axes[0].set_title(
    "Alle ausgegebenen Winkel"
)

axes[1].set_ylabel(
    "Erfolgsquote (%)"
)

axes[1].set_ylim(-5, 105)

axes[1].set_xlabel(
    "Sollwinkel (°)"
)

axes[1].set_xticks(
    range(0, 361, 30)
)

for ax in axes:

    ax.grid(alpha=0.25)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1, 1)
    )

fig.tight_layout()

fig.savefig(
    OUT / "tag19_winkeltest.png",
    dpi=180
)

plt.close(fig)

print("\nFertig. CSV und Diagramm gespeichert.")