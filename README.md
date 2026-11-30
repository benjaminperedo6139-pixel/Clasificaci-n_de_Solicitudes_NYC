# Clasificación de Solicitudes NYC 311: ¿se cierra en menos de 24 h?

> Informe final de la actividad. Cada sección indica su responsable; se completa en la rama de cada integrante.

## 1. Objetivo
<!-- Jose Carlos Isai Huitron Barron-->
Determinar qué modelo predice mejor si una solicitud de NYC 311 se cerrará en menos de 24 horas, haciendo la predicción en el momento en que se registra la solicitud.

## 2. Fuente de datos
<!-- Luis Angel Pardave Garcia -->
- NYC Open Data, *311 Service Requests from 2010 to Present* (API Socrata `erm2-nwe9`).
- Periodo: 2025-01-01 a 2025-03-31, muestra determinística del 10 % (`unique_key` termina en 0).
- Descarga: **88 503** solicitudes (≈ 983 por día). Tras los filtros del target quedan **86 656**.
- La primera ejecución de `python train.py` descarga los datos y los guarda en caché en `data/nyc311_ene_mar2025.json` (junto con la consulta y la fecha de descarga). Las cifras de este informe corresponden a la caché descargada el **2026-11-25**. Si se cambia la consulta en [src/config.py](src/config.py), la caché ya no coincide y [src/io.py](src/io.py) lanza un error en lugar de usar datos de otra consulta: hay que renombrar o borrar el archivo para volver a descargar.

## 3. Definición del target `P_24h`
<!-- Luis Angel Pardave Garcia -->

$$
P_{24h} = \begin{cases} 1 & \text{si } closed\_date - created\_date < 24\text{ h} \\ 0 & \text{si tardó } \ge 24\text{ h o sigue abierta tras } 24\text{ h} \end{cases}
$$

Implementado en [src/target.py](src/target.py).

| Caso | Solicitudes | Tratamiento |
|---|---|---|
| Cerradas en < 24 h | 49 540 | `P_24h = 1` |
| Cerradas en ≥ 24 h | 36 073 | `P_24h = 0` |
| **Siguen abiertas** (`closed_date` nulo) | 1 043 | `P_24h = 0`: llevan más de 24 h abiertas al momento de la descarga, así que su etiqueta ya se conoce. La versión de clase las descartaba sin querer (la diferencia de fechas era `NaT`), lo que sesgaba el target hacia la clase 1. |
| Duración negativa | 35 | Se descartan (error de captura). |
| Duración entre 0 y 150 s | 1 812 | Se descartan: son cierres automáticos o duplicados, no atención real (mismo filtro de clase). 1 146 de ellas tienen duración exactamente 0. |

Proporción final: **57.2 % de solicitudes con `P_24h = 1`**, clases razonablemente balanceadas.

**¿Cuándo se conoce la etiqueta?** Como muy tarde en `created_date + 24 h`: para ese momento la solicitud ya se cerró (→ 1) o no se cerró a tiempo (→ 0). Esa fecha se guarda en la columna `label_known_at` y se usa para verificar cada corte (ver sección 6). Una solicitud abierta creada menos de 24 h antes de la descarga tendría etiqueta desconocida y se descartaría; en esta muestra no hay ninguna.

## 4. Variables disponibles al registrar la solicitud
<!-- Luis Angel Pardave Garcia -->

Solo se usan variables que existen **en el momento en que se registra la solicitud** (lista en `CAT_FEATURES` y `NUM_FEATURES` de [src/config.py](src/config.py)). Conteos sobre las 86 656 solicitudes que quedan tras los filtros del target:

| Variable | Tipo | Valores distintos | Nulos | Origen |
|---|---|---|---|---|
| `agency` | categórica | 14 | 0 | API (se asigna al registrar la solicitud) |
| `complaint_type` | categórica | 150 (152 en la descarga completa) | 0 | API |
| `borough` | categórica | 6 | 0 | API |
| `open_data_channel_type` | categórica | 5 (ONLINE, PHONE, MOBILE, UNKNOWN, OTHER) | 0 | API |
| `location_type` | categórica | 84 (87 en la descarga completa) | 9 252 (10.7 %) | API |
| `hour` | numérica | 0 a 23 | 0 | derivada de `created_date` |
| `weekday` | categórica | 7 | 0 | derivada de `created_date` |

**¿Por qué agregamos `agency`?** La dependencia responsable es la variable más asociada al target:

| Agencia | Solicitudes | % P_24h |
|---|---|---|
| NYPD (policía) | 38 280 | 97.3 % |
| HPD (vivienda) | 24 701 | 16.2 % |
| DSNY (limpieza) | 7 295 | 39.1 % |
| DOT (transporte) | 5 123 | 41.5 % |
| DEP (ambiente) | 4 015 | 47.9 % |
| Otras 9 | 7 242 | 0 % a 33 % |

Cada `complaint_type` pertenece como máximo a 2 agencias, así que `agency` es en parte redundante con `complaint_type`. Aun así ayuda a los modelos a agrupar tipos de queja poco frecuentes de la misma dependencia, y es la variable más fácil de interpretar.

**Se excluyen** `closed_date`, `status`, `resolution_description` y `duration_hours`, porque solo se conocen después del cierre: usarlas sería fuga de información. `closed_date` se usa únicamente para construir el target.

## 5. Dependencias y reproducción
```bash
pip install -r requirements.txt
python train.py            # descarga los datos (caché en data/) y corre el experimento
streamlit run app.py       # interfaz gráfica
```
Opcional: definir `SOCRATA_APP_TOKEN` para evitar límites de la API.

Probado con Python 3.13, pandas 3.0, scikit-learn 1.9 y Streamlit 1.66.

`python train.py` corre el experimento completo en unos **10 minutos** en secuencial (72 ajustes + reentrenamiento final), muestra el avance de cada ajuste y deja en `results/`:

| Archivo | Contenido |
|---|---|
| `folds.csv` | Fechas, tamaños y % de `P_24h` de cada corte y del bloque de prueba |
| `metrics_by_fold.csv` | Una fila por modelo × configuración × corte: accuracy, precision, recall, F1, ROC AUC y segundos de ajuste |
| `test_metrics.json` | Modelo elegido, sus hiperparámetros y las métricas en el bloque de prueba |
| `confusion_matrix.csv` | Matriz 2×2 del bloque de prueba (filas = real, columnas = predicho) |
| `best_model.joblib` | Pipeline completo (preprocesador + modelo) reentrenado, que usa la interfaz |

**Estructura del repositorio**

| Archivo | Contenido | Responsable |
|---|---|---|
| [train.py](train.py) | Orquesta el experimento: datos → cortes → modelos → comparación → prueba final | Todos |
| [src/config.py](src/config.py) | Consulta a la API, variables, parámetros del target y de los cortes, métrica y rutas de salida | Todos |
| [src/io.py](src/io.py) | Clase `Dataset`: descarga paginada con reintentos, caché y carga como `DataFrame` | Luis Angel Pardave Garcia |
| [src/target.py](src/target.py) | Construcción de `P_24h`, filtros, `label_known_at`, `hour` y `weekday` | Luis Angel Pardave Garcia |
| [src/temporal_split.py](src/temporal_split.py) | Cortes temporales con ventana expansiva, gap de 24 h y verificación de etiquetas | Luis Angel Pardave Garcia |
| [src/preprocessor.py](src/preprocessor.py) | Imputación, escalado y one-hot comunes a todos los modelos | Jorge Alberto Laureano Corona |
| [src/models.py](src/models.py) | Pipelines y rejillas de hiperparámetros | Jorge Alberto Laureano Corona |
| [src/evaluation.py](src/evaluation.py) | Comparación por corte, selección y evaluación final | Jose Carlos Isai Huitron Barron |
| [app.py](app.py) | Interfaz gráfica en Streamlit | Benjamin Peredo Alonso |

## 6. Validación temporal
<!-- Luis Angel Pardave Garcia -->

Implementado en [src/temporal_split.py](src/temporal_split.py).

**Diseño**
1. Las solicitudes se ordenan por `created_date`.
2. Los **últimos 14 días** (18 al 31 de marzo) se reservan como **prueba final**. No se usan para elegir el modelo ni sus hiperparámetros.
3. Con los días anteriores se construyen **3 cortes** con bloques de validación consecutivos de **14 días**.
4. **Ventana expansiva:** cada corte entrena con todo el pasado disponible. Así se simula la operación real (se reentrena con toda la historia acumulada) y se aprovechan más datos, algo importante para categorías poco frecuentes de `complaint_type` y `location_type`. Elegimos expansiva y no deslizante porque solo hay 3 meses de datos: recortar el entrenamiento dejaría el primer corte muy pequeño.
5. **Gap de 24 h:** una solicitud solo entra al entrenamiento si `created_date + 24 h ≤ inicio de la validación`. La etiqueta `P_24h` tarda hasta 24 h en conocerse, así que las solicitudes del último día antes del corte todavía no tenían etiqueta en la fecha del corte.

**¿Por qué cortes por días y no `TimeSeriesSplit` directamente?** `TimeSeriesSplit` corta por número de filas y su `gap` también se mide en filas. Como el volumen diario varía (de ≈ 720 a 1 500 solicitudes), cortar por fecha garantiza bloques de calendario completos y un gap de exactamente 24 h. La salida tiene el mismo formato que `TimeSeriesSplit.split()` (lista de `(train_idx, valid_idx)`), así que puede pasarse como `cv=` a `GridSearchCV`.

**Verificación de que las etiquetas ya se conocían.** En cada corte, y en el reentrenamiento final, se comprueba con `assert` que:
- toda solicitud de entrenamiento se creó antes del corte, y
- su `label_known_at` (`created_date + 24 h`) es menor o igual a la fecha del corte.

Además se probó que una fuga forzada (meter filas de validación al entrenamiento) hace fallar el `assert`.

| Corte | Train inicio | Train fin | Validación inicio | Validación fin | n train | n validación | % P_24h train | % P_24h validación |
|---|---|---|---|---|---|---|---|---|
| 1 | 2025-01-01 | 2025-02-03 00:00 | 2025-02-04 | 2025-02-17 | 35 789 | 12 074 | 56.2 % | 54.0 % |
| 2 | 2025-01-01 | 2025-02-16 | 2025-02-18 | 2025-03-03 | 47 878 | 12 961 | 55.8 % | 56.5 % |
| 3 | 2025-01-01 | 2025-03-03 00:00 | 2025-03-04 | 2025-03-17 | 60 775 | 12 560 | 55.9 % | 60.2 % |
| **Prueba final** | 2025-01-01 | 2025-03-16 | **2025-03-18** | **2025-03-31** | 73 287 | 12 356 | 56.6 % | 60.8 % |

La fila *Prueba final* muestra con qué datos se reentrena el modelo elegido (todo lo anterior al 17 de marzo, por el gap) y el bloque reservado donde se evalúa una sola vez. Los "Train fin" a las 00:00 aparecen porque la última solicitud con etiqueta conocida se creó exactamente 24 h antes del corte.

La proporción de `P_24h` sube de 54 % a 61 % hacia marzo (deriva temporal), y por eso es importante validar respetando el orden del tiempo en lugar de con un split aleatorio.

## 7. Métrica principal
<!-- Jose Carlos Isai Huitron Barron -->
**F1** de la clase positiva (`P_24h = 1`), definida antes de comparar resultados (`PRIMARY_METRIC` en [src/config.py](src/config.py)) y usada para elegir el modelo y la configuración.

$$
F1 = \frac{2 \cdot precision \cdot recall}{precision + recall}, \qquad precision = \frac{VP}{VP + FP}, \qquad recall = \frac{VP}{VP + FN}
$$

**Justificación**
- **Pide acertar en los dos tipos de error que importan.** La pregunta operativa es "¿esta solicitud se resolverá en menos de 24 h?". La precisión mide cuántas de las solicitudes que el modelo promete rápidas lo son de verdad: un falso positivo da al ciudadano una expectativa falsa y deja sin prioridad una solicitud que iba a tardar. El recall mide cuántas de las solicitudes rápidas detecta: un falso negativo asigna seguimiento o recursos de más. F1 solo es alto si ambas lo son, así que no premia a un modelo que gane en una a costa de hundir la otra.
- **Es más exigente que la accuracy con la clase que importa.** Las clases están razonablemente balanceadas (57 % / 43 %), pero la proporción de positivos cambia con el tiempo (54 % a 61 % entre cortes, sección 6). La accuracy cuenta igual los aciertos de las dos clases y su valor de referencia se mueve con esa proporción. F1 se centra en la clase positiva y en sus errores.
- **Depende del umbral de decisión, como el uso real.** El modelo se usaría para decir "sí" o "no" al registrar la solicitud, no para ordenarlas. Por eso la métrica principal evalúa las predicciones finales y no solo los puntajes.

**Precauciones al leerla**
- **F1 no parte de cero.** Un modelo que siempre responde "1" obtiene F1 = 2p/(1+p), es decir, de 0.70 a 0.76 según la proporción p de cada bloque, porque su recall es 1. Por eso todo resultado se compara contra el baseline en los mismos cortes, no contra 0.
- **No distingue qué error es peor.** F1 pesa igual FP y FN, aunque el FP sea el más costoso (sección 10). Por eso también se reportan la precisión y el recall por separado.
- **Se reportan métricas complementarias:** accuracy, precision, recall y **ROC AUC**. ROC AUC no depende del umbral y permite comparar también el `LinearSVC`, que solo da puntajes de decisión. Estas métricas ayudan a interpretar los resultados, pero **no se usaron para elegir el modelo**.

## 8. Modelos e hiperparámetros
<!-- Jorge Alberto Laureano Corona -->

| Modelo | Ventaja esperada | Limitación | Rejilla de hiperparámetros |
|---|---|---|---|
| Baseline (Dummy) | Fija el piso sin usar ninguna variable: un modelo que no lo supere claramente no está aprovechando los datos. Casi no cuesta entrenarlo. | No distingue entre solicitudes. Aun así su F1 no es bajo: prediciendo siempre 1, F1 = 2p/(1+p) ≈ 0.70 a 0.75 según la proporción p de cada validación (sección 6). | `strategy`: `most_frequent`, `stratified`<br>**2** combinaciones<br>Fijo: `random_state=42` |
| Regresión logística | Aprende un peso por columna one-hot, así que aprovecha directamente la asociación de `agency` y `complaint_type` con el target. La regularización (`C`) frena los pesos de categorías poco frecuentes. Rápida e interpretable. | Los efectos solo se suman: no capta interacciones (p. ej. un mismo `complaint_type` con distinto comportamiento según `borough` u `hour`). `hour` tiene un solo coeficiente: su efecto solo puede subir o bajar de 0 a 23, sin picos intermedios. | `C`: 0.01, 0.1, 1, 10<br>**4** combinaciones<br>Fijos: `max_iter=1000`, `random_state=42` |
| Random Forest | Puede capturar interacciones (p. ej. `complaint_type` × `borough` × `hour`) sin definirlas a mano y usar `hour` de forma no lineal con varios cortes. | Con one-hot cada división separa una sola categoría, así que aprovechar muchos de los 150 `complaint_type` exige árboles profundos; si se sortean pocas columnas por división, las informativas entran pocas veces. Puede sobreajustar categorías raras; es más costoso y menos interpretable. | `min_samples_leaf`: 1, 5, 20<br>`max_features`: `"sqrt"`, 0.2<br>**6** combinaciones<br>Fijos: `n_jobs=-1`, `random_state=42` |
| KNN | No supone una forma para la relación: predice con las solicitudes pasadas más parecidas, por lo que puede reflejar combinaciones locales (misma queja, mismo `borough`, hora cercana). | Cambiar de categoría suma la misma distancia en cualquier variable (`weekday` pesa igual que `complaint_type`); una diferencia grande en `hour` estandarizada puede pesar más, y las 23 h quedan lejos de las 0 h. Predecir es lento: compara con todas las filas de entrenamiento. | `n_neighbors`: 5, 15, 51, 101<br>`weights`: `uniform`, `distance`<br>**8** combinaciones<br>Fijos: ninguno |
| SVM | Un margen lineal regularizado suele funcionar bien con muchas columnas one-hot, y `LinearSVC` escala a ~73 000 filas. | Igual que la regresión logística, no capta interacciones y trata `hour` linealmente, así que se esperan resultados parecidos. No tiene `predict_proba`: su `decision_function` sirve para ROC AUC, pero no es una probabilidad. | `LinearSVC`<br>`C`: 0.001, 0.01, 0.1, 1<br>**4** combinaciones<br>Fijo: `random_state=42` |

Son expectativas previas, a contrastar con las secciones 9 y 10.

- **¿Por qué SVM lineal y no con kernel?** El tiempo de entrenamiento de `SVC` con kernel crece al menos con el cuadrado del número de filas: con ~73 000 filas y varias configuraciones por corte no es práctico, y usar una submuestra lo compararía con menos datos que a los demás. A cambio se renuncia a fronteras no lineales.
- **Limitación común:** ningún modelo corrige por sí solo la deriva temporal (sección 6), porque todos aprenden del pasado. Una categoría no vista en el entrenamiento queda en ceros en el one-hot (`handle_unknown="ignore"`).

**Preprocesamiento** ([src/preprocessor.py](src/preprocessor.py)), común a los cinco modelos:

| Columnas | Pasos |
|---|---|
| `hour` (numérica) | Imputación con la mediana → estandarización (`StandardScaler`). |
| Las 6 categóricas (incluida `weekday`) | Nulos unificados como `NaN` → imputación con `"sin_dato"` → one-hot (`handle_unknown="ignore"`, salida densa). |

Va como primer paso del `Pipeline` de cada modelo: al ajustar el `Pipeline` solo con el entrenamiento de un corte, la mediana, el escalado y las categorías se aprenden sin ver la validación. Con los datos reales completos el preprocesamiento produce **268 columnas** (1 de `hour` y 267 one-hot); en cada corte son algunas menos, porque solo aparecen las categorías vistas en su entrenamiento.

**Búsqueda y selección.** Las rejillas ([src/models.py](src/models.py)) suman **24 combinaciones**; con 3 cortes son **72 ajustes** (24 × 3). Lo que no figura en la tabla queda en el valor por defecto de scikit-learn. Se elegirá el modelo y la configuración con mayor **F1 promedio en los 3 cortes**, sin usar el bloque de prueba.

Los 72 ajustes se evaluaron con los datos reales en [src/evaluation.py](src/evaluation.py) (resultados en las secciones 9 y 10). Antes, mientras se definían las rejillas, se había comprobado con datos sintéticos que corrían sin errores.

## 9. Resultados por corte
<!-- Jose Carlos Isai Huitron Barron -->

Implementado en [src/evaluation.py](src/evaluation.py). Cada configuración se ajusta desde cero (`clone`) en los **mismos 3 cortes** de la sección 6 y se evalúa en su bloque de validación. Todas las filas quedan en `results/metrics_by_fold.csv`.

**Mejor configuración de cada modelo** (ordenadas por F1 promedio):

| Modelo | Mejor configuración | F1 corte 1 | F1 corte 2 | F1 corte 3 | **F1 promedio** | ROC AUC promedio | Tiempo total de sus ajustes |
|---|---|---|---|---|---|---|---|
| **Random Forest** | `max_features=0.2`, `min_samples_leaf=5` | **0.883** | 0.886 | **0.902** | **0.8905** | **0.943** | 178 s |
| SVM (`LinearSVC`) | `C=1` | 0.879 | 0.892 | 0.898 | 0.8897 | 0.939 | 11 s |
| Regresión logística | `C=10` (empata con `C=1`) | 0.879 | **0.893** | 0.897 | 0.8895 | 0.941 | 25 s |
| KNN | `n_neighbors=51`, `weights=uniform` | 0.873 | 0.876 | 0.894 | 0.8811 | 0.933 | 368 s |
| Baseline | `most_frequent` | 0.701 | 0.722 | 0.751 | 0.7247 | 0.500 | 4 s |

**Modelo elegido:** Random Forest con `max_features=0.2` y `min_samples_leaf=5`, por tener el mayor F1 promedio. El bloque de prueba no se usó para elegirlo.

Lectura de los resultados, frente a las expectativas de la sección 8:
- **Todos los modelos superan claramente al baseline** (+0.16 de F1 y ROC AUC de 0.93 a 0.94 frente a 0.50): las variables disponibles al registrar la solicitud sí permiten anticipar el cierre en 24 h.
- **Random Forest, SVM y regresión logística quedan prácticamente empatados**: los separan 0.001 de F1, diez veces menos que la variación entre cortes (≈ 0.01). Random Forest gana en los cortes 1 y 3 y la regresión logística en el 2. Las interacciones que puede captar el bosque aportan poco: casi toda la señal viene de `agency` y `complaint_type`, que los modelos lineales ya aprovechan.
- **SVM y regresión logística dan resultados casi idénticos**, como se esperaba. El SVM es además el más rápido.
- **KNN es el peor de los modelos que aprenden y el más lento** (368 s, la mitad del experimento). Con `weights=distance` empeora en todos los `k`. Mejora al pasar de `k=5` (0.874) a `k=15` o `k=51` (0.881) y vuelve a bajar con `k=101` (0.879).
- **En Random Forest, `max_features=0.2` supera a `"sqrt"` con cualquier `min_samples_leaf`**, y `min_samples_leaf=1` es la peor opción (0.872 a 0.873, por sobreajuste), como se anticipaba. En los modelos lineales, la regularización más fuerte (`C=0.01` en la logística, `C=0.001` en el SVM) es la que peor funciona.
- **El F1 sube del corte 1 al 3 en todos los modelos**, incluido el baseline. Una parte se debe a que la proporción de `P_24h` en validación sube (54 % → 60 %, sección 6), y otra a que cada corte entrena con más datos.

## 10. Resultado final en el bloque de prueba
<!-- Jose Carlos Isai Huitron Barron: métricas + matriz de confusión + significado de FP / FN -->

El modelo elegido se reentrena con las 73 287 solicitudes cuya etiqueta ya se conocía al inicio de la prueba (gap de 24 h) y se evalúa **una sola vez** en el bloque reservado del 18 al 31 de marzo (12 356 solicitudes, 60.8 % con `P_24h = 1`).

| Métrica | Random Forest | Baseline (siempre 1) en el mismo bloque |
|---|---|---|
| **F1** | **0.911** | 0.756 |
| Accuracy | 0.895 | 0.608 |
| Precision | 0.935 | 0.608 |
| Recall | 0.889 | 1.000 |
| ROC AUC | 0.957 | 0.500 |

El F1 de prueba (0.911) es parecido al del último corte (0.902) y algo mayor que el promedio de validación (0.891). Esto es coherente con que el modelo final entrena con más datos y con la mayor proporción de positivos del bloque. No hay señales de sobreajuste a la validación.

**Matriz de confusión** (filas = real, columnas = predicho):

| | Predicho ≥ 24 h (0) | Predicho < 24 h (1) |
|---|---|---|
| **Real ≥ 24 h (0)** | VN = 4 379 | FP = 465 |
| **Real < 24 h (1)** | FN = 834 | VP = 6 678 |

- **Falso positivo (465; 9.6 % de las solicitudes lentas):** el modelo predice que se cerrará en menos de 24 h y tarda más. Es el error más costoso: el ciudadano recibe una expectativa falsa y la solicitud no se prioriza aunque iba a tardar.
- **Falso negativo (834; 11.1 % de las solicitudes rápidas):** el modelo predice 24 h o más y se cierra rápido. Se asignan seguimiento o recursos de más, pero nadie sale perjudicado.
- La precisión (0.935) es mayor que el recall (0.889): el modelo comete menos FP que FN, lo que va en la dirección deseada por el costo de cada error.

## 11. Conclusión
<!-- Todos -->

- **Sí se puede predecir al registrar una solicitud si se cerrará en menos de 24 h.** El modelo elegido, Random Forest (`max_features=0.2`, `min_samples_leaf=5`), logra F1 = 0.911 y ROC AUC = 0.957 en dos semanas que no se usaron para elegirlo, frente a F1 = 0.756 del baseline.
- **La dependencia y el tipo de queja explican casi todo.** NYPD cierra el 97 % de sus solicitudes en menos de 24 h y HPD solo el 16 %, y por eso modelos lineales simples quedan a 0.001 de F1 del bosque. Si se prioriza la interpretabilidad o la velocidad, la regresión logística (`C=1` o `C=10`) es una alternativa casi equivalente.
- **La validación temporal fue importante.** La proporción de cierres rápidos sube de 54 % a 61 % entre febrero y marzo; un split aleatorio habría ocultado esa deriva.
- **Limitaciones:** solo hay 3 meses de datos (invierno), una muestra del 10 % y ninguna variable de carga de trabajo de cada agencia. Si la deriva continúa, el modelo debería reentrenarse periódicamente con la historia reciente.

## 12. Interfaz gráfica
<!-- Benjamin Peredo Alonso -->

Implementada en [app.py](app.py) con Streamlit. Se ejecuta desde la raíz del repo **después** de `python train.py`:

```bash
streamlit run app.py
```
or

```bash
py -m streamlit run app.py
```

La app **no reentrena**: solo lee lo que deja `train.py` en `results/` (rutas en la sección *SALIDAS* de [src/config.py](src/config.py)). Si falta algún archivo, lo avisa y deja vacía la pestaña correspondiente. Si se vuelve a correr `train.py` con la app abierta, al recargar la página se leen los archivos nuevos, porque la fecha de modificación de cada archivo forma parte de la caché.

Se probó con `streamlit.testing` y los resultados reales: las 5 pestañas cargan sin errores. Con el modelo elegido y los demás campos en sus valores por defecto, una solicitud de NYPD da 92.5 % de probabilidad de cierre en menos de 24 h y una de HPD 20.4 %.

| Pestaña | Contenido | Archivo que lee |
|---|---|---|
| Validación temporal | Línea de tiempo de los 3 cortes y del bloque de prueba, con fechas, tamaños y % de `P_24h` | `folds.csv` |
| Comparación de modelos | Mejor configuración de cada modelo por corte, comparación contra el baseline y todas las configuraciones probadas. Se puede cambiar la métrica | `metrics_by_fold.csv` |
| Prueba final | Métricas en el bloque reservado, matriz de confusión e interpretación de FP y FN | `test_metrics.json`, `confusion_matrix.csv` |
| Predecir solicitud | Formulario con las variables que se conocen al registrar una solicitud. Devuelve la predicción del modelo elegido (o el puntaje de decisión si el ganador es `LinearSVC`) | `best_model.joblib` |
| Datos | % de `P_24h` por categoría y deriva diaria | caché `data/` |

Decisiones:
- **Las opciones del formulario salen del `OneHotEncoder` del pipeline entrenado**, así que solo se ofrecen categorías que el modelo vio. Si existe la caché de datos, `complaint_type` se filtra según la `agency` elegida.
- **`hour` y `weekday` se calculan a partir de la fecha y hora de registro**, igual que en [src/target.py](src/target.py), para que la entrada tenga el mismo formato que en el entrenamiento.
- **La app solo lee archivos y nunca vuelve a correr el experimento**, para evitar abrirla y tener que esperar los 72 ajustes.

Formato que espera de los archivos de `evaluation.py`:
- `confusion_matrix.csv`: matriz 2×2 con filas = real y columnas = predicho, en orden `0, 1`. Se aceptan etiquetas en la primera columna o en el encabezado.
- `test_metrics.json`: `{"f1": 0.81, "accuracy": 0.80, ...}`, o bien esas métricas dentro de una clave `"metrics"`.

## 13. Contribuciones

| Integrante | Rama | Contribución | Commits |
|---|---|---|---|    
| Luis Angel Pardave Garcia | `main` | Fase 0: estructura base, contratos entre módulos | 3 |
| Luis Angel Pardave Garcia | `datos-validacion` (PR #1) | Datos, target, validación temporal y secciones 2, 3, 4 y 6 | 4 |
| Jorge Alberto Laureano Corona | `feature/modelos` (PR #2) | Preprocesamiento, modelos, hiperparámetros y sección 8 | 17 |
| Jose Carlos Isai Huitron Barron | `feature/evaluacion-reporte` | Métrica, evaluación, selección, prueba final y secciones 7, 9, 10 y 11 | 4 |
| Benjamin Peredo Alonso | `benjaminperedo6139-pixel-patch-1` (PR #3) | Interfaz gráfica y sección 12 | 2 |

Commits sin contar los *merge* de los pull requests, al 2026-11-30.
