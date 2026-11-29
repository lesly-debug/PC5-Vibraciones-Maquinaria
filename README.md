# Diagnóstico numérico de vibraciones y detección de anomalías en maquinaria industrial

## 1. Descripción

El presente proyecto realiza un estudio numérico de señales de vibración con el fin de abordar la identificación de frecuencias dominantes y la reconstrucción de señales.

Se emplea una señal simulada constituida por dos componentes sinusoidales más ruido aleatorio gaussiano.

**Importante:** Los datos usados son simulados y no corresponden a mediciones experimentales de una máquina real.

## 2. Objetivos

- Realizar un análisis de una señal de vibración en el dominio del tiempo y del dominio de la frecuencia.
- Comparar los métodos de reconstrucción numérica.
- Identificar las frecuencias dominantes utilizando la Transformada Rápida de Fourier (FFT).
- Aplicar técnicas numéricas y valorar sus errores.
-  Resolver un problema auxiliar con factorización QR y mínimos cuadrados.

## 3. Métodos numéricos

Se desarrollan los siguientes métodos:

1. B-splines cúbicas mediante la recurrencia de Cox-de Boor.
2. Aproximación adaptativa mediante inserción de nodos.
3. Aproximación trigonométrica mediante truncamiento de coeficientes de Fourier.
4. Transformada Rápida de Fourier (FFT).
5. Factorización QR mediante reflectores de Householder.

## 4. Estructura del repositorio

- `codigo/`: implementación de los algoritmos.
- `datos/`: conjunto de datos de la señal simulada.
- `resultados/`: gráficas y tablas generadas.
- `documentacion/`: explicación de la metodología.
- `monografia.tex`: documento técnico en LaTeX.

## 5. Requisitos

Se necesita Python 3 y las siguientes bibliotecas:

- NumPy
- Pandas
- Matplotlib

## 6. Instalación

Desde la carpeta principal ejecutar:

```bash
python -m pip install -r requirements.txt
```

## 7. Ejecución

Ejecutar:

```bash
python codigo/main.py
```

El programa genera los datos y resultados dentro de las carpetas correspondientes.

## 8. Reproducibilidad

Se utiliza una semilla aleatoria fija igual a 2026, con el propósito de obtener los mismos datos simulados en cada ejecución.

## 9. Limitaciones

El estudio utiliza datos simulados. Por tanto, los resultados permiten evaluar los métodos numéricos implementados, pero no constituyen un diagnóstico de una máquina industrial real.