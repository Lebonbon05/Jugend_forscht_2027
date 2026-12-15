
import cv2
import numpy as np
from pathlib import Path
from time import perf_counter
from itertools import combinations


# ==========================================
# 1. GRUNDEINSTELLUNGEN
# ==========================================

WIDTH, HEIGHT = 640, 480

REFERENCE = np.array([
    [80, 70],
    [250, 50],
    [520, 140],
    [160, 320],
    [390, 245],
    [560, 410]
], dtype=float)

CENTER = np.array([WIDTH / 2, HEIGHT / 2])
TARGET = 43.0

OUTPUT = Path(__file__).resolve().parent.parent / "ergebnisse"
OUTPUT.mkdir(exist_ok=True)


# ==========================================
# 2. DREHUNG DES STERNMUSTERS
# ==========================================

def rotate(points, angle):
    a = np.deg2rad(angle)

    R = np.array([
        [np.cos(a), np.sin(a)],
        [-np.sin(a), np.cos(a)]
    ])

    return (points - CENTER) @ R.T + CENTER


# ==========================================
# 3. KÜNSTLICHE KAMERABILDER
# ==========================================

def make_image(points, noise=0, gradient=0,
               brightness=255, seed=42):

    image = np.tile(
        np.linspace(0, gradient, WIDTH),
        (HEIGHT, 1)
    ).astype(np.float32)

    stars = np.zeros((HEIGHT, WIDTH), np.uint8)

    for x, y in points:
        cv2.circle(
            stars,
            (int(round(x)), int(round(y))),
            4, 255, -1
        )

    image += stars.astype(float) * brightness / 255

    rng = np.random.default_rng(seed)
    image += rng.normal(0, noise, image.shape)

    return np.clip(image, 0, 255).astype(np.uint8)


# ==========================================
# 4. BILDVERARBEITUNG UND STERNERKENNUNG
# ==========================================

def detect(image):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (31, 31)
    )

    background = cv2.morphologyEx(
        image, cv2.MORPH_OPEN, kernel
    )

    corrected = cv2.subtract(image, background)

    smooth = cv2.GaussianBlur(
        corrected, (5, 5), 0
    )

    _, mask = cv2.threshold(
        smooth, 70, 255, cv2.THRESH_BINARY
    )

    n, labels, stats, centers = (
        cv2.connectedComponentsWithStats(mask)
    )

    points = []

    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]

        if 10 <= area <= 200:
            points.append(centers[i])

    return np.array(points).reshape(-1, 2)


# ==========================================
# 5. ZUORDNUNG DER STERNPUNKTE
# ==========================================

def assign(predicted, observed, tolerance=3):

    distances = np.linalg.norm(
        predicted[:, None] - observed[None, :],
        axis=2
    )

    matches = []
    used_r = set()
    used_o = set()

    for k in np.argsort(distances, axis=None):

        i, j = np.unravel_index(
            k, distances.shape
        )

        if distances[i, j] > tolerance:
            break

        if i not in used_r and j not in used_o:

            matches.append((i, j))
            used_r.add(i)
            used_o.add(j)

    error = sum(
        distances[i, j] ** 2
        for i, j in matches
    )

    return matches, error


# ==========================================
# 6. GEOMETRISCHE MUSTERERKENNUNG
# ==========================================

def match(reference, observed):

    if len(observed) < 3 or len(observed) > 30:
        return None, []

    best = []
    best_error = float("inf")

    for i, j in combinations(
        range(len(reference)), 2
    ):

        u = reference[j] - reference[i]

        for k, l in combinations(
            range(len(observed)), 2
        ):

            for p, q in [(k, l), (l, k)]:

                v = observed[q] - observed[p]

                distance_error = abs(
                    np.linalg.norm(u)
                    - np.linalg.norm(v)
                )

                if distance_error > 6:
                    continue

                a = (
                    np.arctan2(v[1], v[0])
                    - np.arctan2(u[1], u[0])
                )

                R = np.array([
                    [np.cos(a), -np.sin(a)],
                    [np.sin(a), np.cos(a)]
                ])

                predicted = (
                    (reference - reference[i])
                    @ R.T + observed[p]
                )

                pairs, error = assign(
                    predicted, observed
                )

                if (
                    len(pairs) > len(best)
                    or (
                        len(pairs) == len(best)
                        and error < best_error
                    )
                ):
                    best = pairs
                    best_error = error

    if len(best) < 3:
        return None, []


    # ======================================
    # 7. PRÄZISE DREHWINKELBESTIMMUNG
    # ======================================

    X = np.array([
        reference[i] for i, j in best
    ])

    Y = np.array([
        observed[j] for i, j in best
    ])

    X -= X.mean(axis=0)
    Y -= Y.mean(axis=0)

    dot = np.sum(X * Y)

    cross = np.sum(
        X[:, 0] * Y[:, 1]
        - X[:, 1] * Y[:, 0]
    )

    angle = (
        -np.degrees(np.arctan2(cross, dot))
    ) % 360

    return angle, best


# ==========================================
# 8. AUSWERTUNG UND BILDSPEICHERUNG
# ==========================================

def evaluate(name, points, noise=0,
             gradient=0, brightness=255,
             target=TARGET):

    image = make_image(
        points, noise, gradient, brightness
    )

    start = perf_counter()

    observed = detect(image)
    angle, pairs = match(REFERENCE, observed)

    runtime = (perf_counter() - start) * 1000

    marked = cv2.cvtColor(
        image, cv2.COLOR_GRAY2BGR
    )

    matched = {j for i, j in pairs}

    for j, (x, y) in enumerate(observed):

        if j in matched:
            color = (0, 255, 0)
        else:
            color = (0, 165, 255)

        cv2.circle(
            marked,
            (round(x), round(y)),
            8, color, 1
        )

    filename = OUTPUT / f"sensor_v1_{name}.png"

    cv2.imwrite(str(filename), marked)

    if angle is None or target is None:
        error = None
    else:
        error = abs(
            (angle - target + 180) % 360 - 180
        )

    angle_text = (
        "nicht erkannt"
        if angle is None
        else f"{angle:.3f} Grad"
    )

    error_text = (
        "-"
        if error is None
        else f"{error:.3f} Grad"
    )

    print(f"\nVersuch: {name}")
    print(f"Erkannte Punkte: {len(observed)}")
    print(f"Zugeordnete Sterne: {len(pairs)}")
    print(f"Drehwinkel: {angle_text}")
    print(f"Winkelfehler: {error_text}")
    print(f"Rechenzeit: {runtime:.2f} ms")


# ==========================================
# 9. AUTOMATISCHE TESTVERSUCHE
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("STERN SENSOR - VERSION 1.0")
    print("Forschungstag 17")
    print("=" * 50)

    rotated = rotate(REFERENCE, TARGET)

    extra = np.array([
        [100, 420],
        [320, 100],
        [600, 250]
    ])

    evaluate("ideal", rotated)

    evaluate(
        "rauschen", rotated,
        noise=20
    )

    evaluate(
        "stoerlicht", rotated,
        gradient=200
    )

    evaluate(
        "lichtschwach", rotated,
        brightness=130
    )

    evaluate(
        "fehlend",
        rotated[[0, 1, 3, 5]]
    )

    evaluate(
        "zusaetzlich",
        np.vstack([rotated, extra])
    )

    evaluate(
        "kombiniert",
        np.vstack([
            rotated[[0, 1, 3, 5]],
            extra[:2]
        ]),
        noise=20,
        gradient=120,
        brightness=180
    )

    evaluate(
        "fremdmuster",
        np.array([
            [60, 60],
            [100, 100],
            [200, 320],
            [300, 180],
            [400, 400],
            [500, 60]
        ]),
        target=None
    )

    print("\n" + "=" * 50)
    print("Alle Testversuche abgeschlossen.")
    print("Bilder wurden gespeichert.")
    print("=" * 50)
