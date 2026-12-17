
import numpy as np
import matplotlib.pyplot as plt
import csv

from pathlib import Path
from time import perf_counter

from sternsensor import (
    REFERENCE,
    rotate,
    make_image,
    detect,
    match
)


# ==========================================
# 1. VERSUCHSPARAMETER
# ==========================================

TARGET = 43.0
NOISE_LEVELS = [0, 10, 20, 30, 40]
REPETITIONS = 20

GRADIENT = 120
BRIGHTNESS = 180
TOLERANCE = 0.5

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "daten"
OUTPUT = ROOT / "ergebnisse"

DATA.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)


# ==========================================
# 2. STERNMUSTER VORBEREITEN
# ==========================================

rotated = rotate(REFERENCE, TARGET)

# Zwei Sterne entfernen
remaining = rotated[[0, 1, 3, 5]]

# Zwei kuenstliche Lichtpunkte hinzufuegen
extra = np.array([
    [100, 420],
    [320, 100]
])

points = np.vstack([remaining, extra])

results = []
summary = []


# ==========================================
# 3. AUTOMATISIERTE MESSREIHE
# ==========================================

print("=" * 60)
print("FORSCHUNGSTAG 18 - ROBUSTHEITSTEST")
print("100 automatisierte Einzelversuche")
print("=" * 60)

for noise in NOISE_LEVELS:

    current = []

    for repetition in range(REPETITIONS):

        seed = 1000 + repetition

        image = make_image(
            points,
            noise=noise,
            gradient=GRADIENT,
            brightness=BRIGHTNESS,
            seed=seed
        )

        start = perf_counter()

        observed = detect(image)
        angle, pairs = match(
            REFERENCE, observed
        )

        runtime = (
            perf_counter() - start
        ) * 1000

        if angle is None:
            error = None
            success = False

        else:
            error = abs(
                (angle - TARGET + 180)
                % 360 - 180
            )

            success = error <= TOLERANCE

        record = {
            "rauschen": noise,
            "wiederholung": repetition + 1,
            "seed": seed,
            "erkannte_punkte": len(observed),
            "zugeordnete_sterne": len(pairs),
            "sollwinkel": TARGET,
            "istwinkel": angle,
            "winkelfehler": error,
            "erfolgreich": int(success),
            "rechenzeit_ms": runtime
        }

        results.append(record)
        current.append(record)


    # ======================================
    # 4. STATISTISCHE AUSWERTUNG
    # ======================================

    errors = [
        r["winkelfehler"]
        for r in current
        if r["winkelfehler"] is not None
    ]

    successful = sum(
        r["erfolgreich"] for r in current
    )

    recognized = len(errors)

    success_rate = (
        successful / REPETITIONS * 100
    )

    mean_error = (
        np.mean(errors)
        if errors else float("nan")
    )

    max_error = (
        np.max(errors)
        if errors else float("nan")
    )

    std_error = (
        np.std(errors, ddof=1)
        if len(errors) > 1
        else float("nan")
    )

    mean_runtime = np.mean([
        r["rechenzeit_ms"]
        for r in current
    ])

    mean_points = np.mean([
        r["erkannte_punkte"]
        for r in current
    ])

    summary.append({
        "rauschen": noise,
        "messungen": REPETITIONS,
        "winkel_ausgegeben": recognized,
        "erfolgreich": successful,
        "erfolgsquote": success_rate,
        "mittlerer_fehler": mean_error,
        "maximaler_fehler": max_error,
        "standardabweichung": std_error,
        "mittlere_rechenzeit_ms": mean_runtime,
        "mittlere_punktzahl": mean_points
    })

    print(f"\nRauschintensitaet: {noise}")
    print("-" * 40)

    print(
        f"Winkel ausgegeben: "
        f"{recognized}/{REPETITIONS}"
    )

    print(
        f"Erfolgreiche Messungen: "
        f"{successful}/{REPETITIONS}"
    )

    print(
        f"Erfolgsquote: "
        f"{success_rate:.1f} %"
    )

    print(
        f"Mittlerer Winkelfehler: "
        f"{mean_error:.4f} Grad"
    )

    print(
        f"Maximaler Winkelfehler: "
        f"{max_error:.4f} Grad"
    )

    print(
        f"Standardabweichung: "
        f"{std_error:.4f} Grad"
    )

    print(
        f"Mittlere Rechenzeit: "
        f"{mean_runtime:.2f} ms"
    )

    print(
        f"Mittlere Punktzahl: "
        f"{mean_points:.2f}"
    )


# ==========================================
# 5. MESSDATEN ALS CSV SPEICHERN
# ==========================================

with open(
    DATA / "robustheit_tag18_einzelwerte.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


with open(
    DATA / "robustheit_tag18_auswertung.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary)


# ==========================================
# 6. DIAGRAMME ERSTELLEN
# ==========================================

def plot_result(
    key, ylabel, title, filename,
    ylim=None
):

    x = [r["rauschen"] for r in summary]
    y = [r[key] for r in summary]

    plt.figure(figsize=(8, 5))

    plt.plot(
        x, y,
        marker="o",
        linewidth=2
    )

    plt.xlabel("Rauschintensitaet Sigma")
    plt.ylabel(ylabel)
    plt.title(title)

    plt.xticks(NOISE_LEVELS)

    if ylim is not None:
        plt.ylim(*ylim)

    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / filename,
        dpi=200
    )

    plt.close()


plot_result(
    "erfolgsquote",
    "Erfolgsquote (%)",
    "Einfluss des Bildrauschens auf die Erfolgsquote",
    "tag18_erfolgsquote.png",
    ylim=(0, 105)
)

plot_result(
    "mittlerer_fehler",
    "Mittlerer absoluter Winkelfehler (Grad)",
    "Einfluss des Bildrauschens auf die Genauigkeit",
    "tag18_winkelfehler.png"
)

plot_result(
    "mittlere_rechenzeit_ms",
    "Mittlere Rechenzeit (ms)",
    "Einfluss des Bildrauschens auf die Rechenzeit",
    "tag18_rechenzeit.png"
)

plot_result(
    "mittlere_punktzahl",
    "Mittlere Anzahl erkannter Punkte",
    "Einfluss des Bildrauschens auf die Punkterkennung",
    "tag18_punktzahl.png"
)


# ==========================================
# 7. ABSCHLUSS
# ==========================================

total_success = sum(
    r["erfolgreich"] for r in results
)

print("\n" + "=" * 60)
print("MESSREIHE ABGESCHLOSSEN")
print(f"Gesamtzahl der Versuche: {len(results)}")
print(f"Erfolgreiche Versuche: {total_success}")
print(
    f"Gesamterfolgsquote: "
    f"{total_success / len(results) * 100:.1f} %"
)
print("CSV-Dateien gespeichert.")
print("Vier Diagramme gespeichert.")
print("=" * 60)
