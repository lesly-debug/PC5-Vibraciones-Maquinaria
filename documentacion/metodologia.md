# Metodología numérica

## 1. Modelo de señal

Se considera una señal compuesta por dos componentes sinusoidales y ruido gaussiano:

\[
x(t)=\sin(2\pi 30t+0.25)
+0.35\sin(2\pi 75t-0.40)+\varepsilon(t)
\]

donde:

\[
\varepsilon(t)\sim N(0,0.12^2)
\]

La frecuencia de muestreo es de 512 Hz y se consideran 1024 muestras.

## 2. Reconstrucción mediante B-splines

Se emplean B-splines cúbicas. Las funciones base se construyen mediante la recurrencia de Cox-de Boor.

Los coeficientes se determinan mediante mínimos cuadrados.

## 3. Aproximación adaptativa

Se realiza un refinamiento de la distribución de nodos. En cada iteración se identifica el punto con mayor residuo absoluto y se incorpora como nuevo nodo.

## 4. Aproximación trigonométrica

Se calcula la transformada discreta de Fourier y se conservan los primeros armónicos para obtener una aproximación trigonométrica de la señal.

## 5. Análisis frecuencial

Se utiliza la FFT para identificar las frecuencias dominantes.

La resolución frecuencial está dada por:

\[
\Delta f=\frac{f_s}{N}
\]

La frecuencia de Nyquist es:

\[
f_N=\frac{f_s}{2}
\]

## 6. Problema auxiliar: mínimos cuadrados

Se construye una matriz de diseño con funciones seno y coseno de las frecuencias consideradas.

El sistema de mínimos cuadrados se resuelve mediante factorización QR de Householder.

## 7. Evaluación numérica

Se calculan las siguientes métricas:

- Error máximo.
- Error cuadrático medio (ECM).
- Raíz del error cuadrático medio (RMSE).

Los errores se calculan comparando las aproximaciones con la señal determinista sin ruido.

## 8. Reproducibilidad

Se fija la semilla aleatoria en 2026. De esta manera, la señal simulada se puede regenerar bajo los mismos parámetros.