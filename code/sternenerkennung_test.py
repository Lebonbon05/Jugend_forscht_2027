
import cv2
import numpy as np
from pathlib import Path

# Projektverzeichnis bestimmen
projekt = Path(__file__).resolve().parent.parent

# Künstliches Sternbild erzeugen
bild = np.zeros((480, 640), dtype=np.uint8)

sterne = [
    (80, 70),
    (250, 50),
    (520, 140),
    (160, 320),
    (390, 245),
    (560, 410)
]

for x, y in sterne:
    cv2.circle(bild, (x, y), 4, 255, -1)

# Bild speichern
cv2.imwrite(str(projekt / "bilder" / "sternbild_test.png"), bild)

# Automatische Sternenerkennung
_, maske = cv2.threshold(bild, 150, 255, cv2.THRESH_BINARY)

anzahl, labels, stats, zentren = cv2.connectedComponentsWithStats(
    maske
)

# Ergebnisbild für Markierungen
ergebnis = cv2.cvtColor(bild, cv2.COLOR_GRAY2BGR)

print("Erkannte Sterne:")

for i in range(1, anzahl):
    x, y = zentren[i]

    print(f"Stern {i}: x = {x:.1f}, y = {y:.1f}")

    cv2.circle(ergebnis, (round(x), round(y)), 10, (0, 255, 0), 1)

cv2.imwrite(
    str(projekt / "ergebnisse" / "sternenerkennung_test.png"),
    ergebnis
)

print(f"Insgesamt erkannte Sterne: {anzahl - 1}")
