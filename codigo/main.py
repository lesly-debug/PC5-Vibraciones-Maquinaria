"""
PC5: Diagnóstico numérico de vibraciones y detección de anomalías.

Los datos generados son SIMULADOS y no corresponden a mediciones
experimentales de una máquina real.

Ejecución desde la raíz:
    python codigo/main.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datos"
OUT_DIR = ROOT / "resultados"

DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

FS = 512.0
N = 1024
SEED = 2026

T = np.arange(N) / FS

F1 = 30.0
F2 = 75.0

REFERENCE = (
    np.sin(2 * np.pi * F1 * T + 0.25)
    + 0.35 * np.sin(2 * np.pi * F2 * T - 0.40)
)

rng = np.random.default_rng(SEED)
NOISE = rng.normal(0.0, 0.12, N)

SIGNAL = REFERENCE + NOISE

df = pd.DataFrame({
    "time_s": T,
    "acceleration_m_s2": SIGNAL,
    "reference_without_noise_m_s2": REFERENCE
})

df.to_csv(DATA_DIR / "vibraciones_simuladas.csv", index=False)

def bspline_basis_one(x, i, degree, knots):

    if degree == 0:
        inside = knots[i] <= x < knots[i + 1]

        if x == knots[-1] and knots[i + 1] == knots[-1]:
            inside = True

        return 1.0 if inside else 0.0

    left_den = knots[i + degree] - knots[i]
    right_den = knots[i + degree + 1] - knots[i + 1]

    left = 0.0
    right = 0.0

    if left_den > 0:
        left = (
            (x - knots[i]) / left_den
            * bspline_basis_one(
                x, i, degree - 1, knots
            )
        )

    if right_den > 0:
        right = (
            (knots[i + degree + 1] - x) / right_den
            * bspline_basis_one(
                x, i + 1, degree - 1, knots
            )
        )

    return left + right


def bspline_matrix(x, knots, degree=3):

    n_basis = len(knots) - degree - 1

    return np.array([
        [
            bspline_basis_one(float(v), j, degree, knots)
            for j in range(n_basis)
        ]
        for v in x
    ])


def clamped_knots(n_internal, degree=3):

    internal = np.linspace(
        0.0, 1.0, n_internal + 2
    )[1:-1]

    return np.r_[
        np.zeros(degree + 1),
        internal,
        np.ones(degree + 1)
    ]


def fit_spline(x, y, n_internal=8):

    knots = clamped_knots(n_internal)

    B = bspline_matrix(x, knots)

    coeff = np.linalg.lstsq(
        B, y, rcond=None
    )[0]

    return B @ coeff, knots


spline_fit, spline_knots = fit_spline(
    T, SIGNAL, n_internal=8
)

def adaptive_spline(x, y, max_insertions=8):

    internal = list(
        np.linspace(0.0, 1.0, 9)[1:-1]
    )

    prediction = None

    for _ in range(max_insertions + 1):

        knots = np.r_[
            np.zeros(4),
            np.sort(internal),
            np.ones(4)
        ]

        B = bspline_matrix(x, knots)

        coeff = np.linalg.lstsq(
            B, y, rcond=None
        )[0]

        prediction = B @ coeff

        residual = np.abs(y - prediction)

        if len(internal) >= 16:
            break

        candidate = float(x[np.argmax(residual)])

        if min(
            [abs(candidate - u) for u in internal] + [1.0]
        ) < 1e-3:
            break

        internal.append(candidate)

    return prediction, np.r_[
        np.zeros(4),
        np.sort(internal),
        np.ones(4)
    ]


adaptive_fit, adaptive_knots = adaptive_spline(
    T, SIGNAL
)

def trigonometric_approximation(
    y, retained_harmonics=100
):

    spectrum = np.fft.rfft(y)

    spectrum[retained_harmonics + 1:] = 0.0

    return np.fft.irfft(
        spectrum, n=len(y)
    )


trig_fit = trigonometric_approximation(
    SIGNAL, retained_harmonics=100
)

Y = np.fft.rfft(SIGNAL)

freq = np.fft.rfftfreq(
    N, d=1 / FS
)

amplitude = np.abs(Y) * (2.0 / N)

amplitude[0] /= 2.0

if N % 2 == 0:
    amplitude[-1] /= 2.0

local = np.where(
    (amplitude[1:-1] > amplitude[:-2])
    & (amplitude[1:-1] >= amplitude[2:])
)[0] + 1

top = local[
    np.argsort(amplitude[local])[-5:]
][::-1]

peaks = pd.DataFrame({
    "frequency_hz": freq[top],
    "amplitude_m_s2": amplitude[top]
})

peaks.to_csv(
    OUT_DIR / "picos_fft.csv",
    index=False
)

def householder_qr(A):

    R = np.array(A, dtype=float, copy=True)

    m, n = R.shape

    Q = np.eye(m)

    for k in range(min(m, n)):

        x = R[k:, k]

        norm_x = np.linalg.norm(x)

        if norm_x == 0:
            continue

        alpha = -np.copysign(
            norm_x,
            x[0] if x[0] != 0 else 1.0
        )

        v = x.copy()
        v[0] -= alpha

        norm_v = np.linalg.norm(v)

        if norm_v == 0:
            continue

        v /= norm_v

        R[k:, k:] -= (
            2.0 * np.outer(
                v, v @ R[k:, k:]
            )
        )

        Q[:, k:] -= (
            2.0 * np.outer(
                Q[:, k:] @ v, v
            )
        )

    return Q, R


def least_squares_qr(A, y):

    Q, R = householder_qr(A)

    n = A.shape[1]

    rhs = Q.T @ y

    return np.linalg.solve(
        R[:n, :n],
        rhs[:n]
    )


A = np.column_stack([
    np.cos(2 * np.pi * F1 * T),
    np.sin(2 * np.pi * F1 * T),
    np.cos(2 * np.pi * F2 * T),
    np.sin(2 * np.pi * F2 * T)
])

coef = least_squares_qr(A, SIGNAL)

qr_fit = A @ coef

def metrics(reference, approximation):

    error = reference - approximation

    return {
        "Emax": np.max(np.abs(error)),
        "ECM": np.mean(error ** 2),
        "RMSE": np.sqrt(np.mean(error ** 2))
    }


rows = []

methods = [
    ("B-splines", spline_fit),
    ("Adaptativa", adaptive_fit),
    ("Trigonometrica", trig_fit),
    ("Ajuste QR", qr_fit)
]

for name, approximation in methods:

    rows.append({
        "Metodo": name,
        **metrics(REFERENCE, approximation)
    })


errors = pd.DataFrame(rows)

errors.to_csv(
    OUT_DIR / "errores.csv",
    index=False
)

plt.figure(figsize=(9, 3.5))

plt.plot(
    T, SIGNAL,
    linewidth=0.65,
    label="Señal simulada"
)

plt.plot(
    T, REFERENCE,
    linewidth=1.1,
    label="Referencia sin ruido"
)

plt.xlabel("Tiempo (s)")
plt.ylabel("Aceleración (m/s²)")
plt.title("Señal de vibración simulada")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT_DIR / "senal_tiempo.png",
    dpi=180
)

plt.close()


plt.figure(figsize=(9, 3.5))

sl = slice(0, 180)

plt.plot(
    T[sl], SIGNAL[sl],
    color="0.65",
    linewidth=0.8,
    label="Señal"
)

plt.plot(
    T[sl], REFERENCE[sl],
    linewidth=1.2,
    label="Referencia"
)

plt.plot(
    T[sl], spline_fit[sl],
    label="B-splines"
)

plt.plot(
    T[sl], adaptive_fit[sl],
    label="Adaptativa"
)

plt.plot(
    T[sl], trig_fit[sl],
    label="Trigonométrica"
)

plt.plot(
    T[sl], qr_fit[sl],
    linestyle="--",
    label="QR"
)

plt.xlabel("Tiempo (s)")
plt.ylabel("Aceleración (m/s²)")
plt.title("Comparación de aproximaciones")
plt.legend(ncol=2)
plt.tight_layout()

plt.savefig(
    OUT_DIR / "reconstruccion.png",
    dpi=180
)

plt.close()


plt.figure(figsize=(9, 3.5))

plt.plot(
    freq, amplitude,
    linewidth=0.9
)

plt.xlim(0, 120)
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Amplitud (m/s²)")
plt.title("Espectro unilateral de amplitud")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    OUT_DIR / "fft.png",
    dpi=180
)

plt.close()


plt.figure(figsize=(9, 3.5))

plt.plot(
    T[sl], SIGNAL[sl],
    linewidth=0.7,
    label="Señal simulada"
)

plt.plot(
    T[sl], qr_fit[sl],
    linewidth=1.3,
    label="Modelo armónico QR"
)

plt.xlabel("Tiempo (s)")
plt.ylabel("Aceleración (m/s²)")
plt.title("Ajuste armónico por QR de Householder")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT_DIR / "qr.png",
    dpi=180
)

plt.close()

print("Ejecución terminada.")

print(f"Frecuencia de muestreo: {FS} Hz")
print(f"Número de muestras: {N}")
print(f"Duración: {N / FS:.2f} segundos")
print(f"Resolución espectral: {FS / N:.2f} Hz")
print(f"Frecuencia de Nyquist: {FS / 2:.1f} Hz")

print("\nPicos espectrales:")
print(peaks.to_string(index=False))

print("\nErrores frente a la referencia:")
print(errors.to_string(index=False))

print("\nResultados guardados en:", OUT_DIR)