import numpy as np
import pandas as pd

fs = 512
N = 1024
t = np.arange(N) / fs

senal_limpia = np.sin(2 * np.pi * 30 * t + 0.25) + 0.35 * np.sin(
    2 * np.pi * 75 * t - 0.40
)

rng = np.random.default_rng(2026)
ruido = rng.normal(0, 0.12, N)

senal_observada = senal_limpia + ruido

datos = pd.DataFrame(
    {
        "tiempo_s": t,
        "senal_limpia": senal_limpia,
        "ruido": ruido,
        "senal_observada": senal_observada,
    }
)

datos.to_csv("vibraciones_simuladas.csv", index=False)

transformada = np.fft.rfft(senal_observada)
frecuencias = np.fft.rfftfreq(N, d=1 / fs)

amplitudes = 2 * np.abs(transformada) / N
amplitudes[0] /= 2

if N % 2 == 0:
    amplitudes[-1] /= 2

espectro = pd.DataFrame({"frecuencia_Hz": frecuencias, "amplitud": amplitudes})

espectro.to_csv("espectro_fft.csv", index=False)

parametros = pd.DataFrame(
    {
        "Parametro": [
            "Tipo de datos",
            "Frecuencia de muestreo (Hz)",
            "Numero de muestras",
            "Duracion (s)",
            "Resolucion frecuencial (Hz)",
            "Frecuencia de Nyquist (Hz)",
            "Primera frecuencia (Hz)",
            "Amplitud primera componente",
            "Segunda frecuencia (Hz)",
            "Amplitud segunda componente",
            "Desviacion estandar del ruido",
            "Semilla aleatoria",
        ],
        "Valor": [
            "Simulados",
            fs,
            N,
            N / fs,
            fs / N,
            fs / 2,
            30,
            1.0,
            75,
            0.35,
            0.12,
            2026,
        ],
    }
)

parametros.to_csv("parametros_simulacion.csv", index=False)

with pd.ExcelWriter("datos_vibraciones_PC5.xlsx", engine="openpyxl") as writer:
    parametros.to_excel(writer, sheet_name="Parametros", index=False)

    datos.to_excel(writer, sheet_name="Senal", index=False)

    espectro.to_excel(writer, sheet_name="Espectro_FFT", index=False)

print("Archivos generados correctamente:")
print("- vibraciones_simuladas.csv")
print("- espectro_fft.csv")
print("- parametros_simulacion.csv")
print("- datos_vibraciones_PC5.xlsx")
