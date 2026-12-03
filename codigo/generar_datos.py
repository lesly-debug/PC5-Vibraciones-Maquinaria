"""
Generación de datos simulados de vibración para maquinaria rotativa.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datos"

FS = 512.0
N = 1024
SEED = 2026
F1 = 30.0
F2 = 75.0


def generate_vibration_data(
    output_path: Path | None = None,
    fs: float = FS,
    n: int = N,
    seed: int = SEED,
) -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    if output_path is None:
        output_path = DATA_DIR / "vibraciones_simuladas.csv"

    t = np.arange(n) / fs
    reference = np.sin(2 * np.pi * F1 * t + 0.25) + 0.35 * np.sin(
        2 * np.pi * F2 * t - 0.40
    )

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.12, n)
    signal = reference + noise

    df = pd.DataFrame(
        {
            "time_s": t,
            "acceleration_m_s2": signal,
            "reference_without_noise_m_s2": reference,
            "noise_m_s2": noise,
        }
    )
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    csv_path = DATA_DIR / "vibraciones_simuladas.csv"
    generate_vibration_data(csv_path)
    print(f"Archivo generado correctamente: {csv_path}")
