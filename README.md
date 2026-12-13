# INSE Challenge 2026/27 · Tennis Gesture HAR

**Equipo:** Abner Suárez, Carlos López, Daniela Montaño y Minerva Pla
Inteligencia de Sistemas Electrónicos · MUISE · UPM

**Envío final (v2):** `submissions/INSE_Abner_Carlos_Daniela_Minerva_v2.csv`.
**Macro F1 en LOSO-12: 95,93 %** (IC 95 % 92,43–98,51), frente al 69,47 % del baseline.
**Macro F1 en el test oficial (P13–P20): 97,51 %**, 2.º puesto del leaderboard.

**Póster:** [`poster/poster_INSE_Tennis_HAR.pdf`](poster/poster_INSE_Tennis_HAR.pdf) · *Clasificador de gestos de tenis independiente del jugador* (A0).

## Equipo y roles

Nos repartimos el trabajo en cuatro roles. El seguimiento de tareas y sprints se hizo en el
[Tablero INSE](https://claude.ai/artifact/TPspdn6aRiFdyCGkG3jsxD), que usamos como
herramienta de gestión del proyecto.

| Rol | Quién | Qué |
|---|---|---|
| R1 · Coordinación y protocolo | Abner | Arnés de validación LOSO, registro de experimentos, envíos y, desde el 4 dic, las redes |
| R2 · Señal y features | Carlos | Features de tenis y normalización por sujeto |
| R3 · Modelos clásicos | Daniela | LogReg, SVM, HistGB, k vecinos, Extra Trees y ensembles |
| R4 · Redes sobre la señal cruda | Minerva | FCN, CNN profunda, ruido y aumentación |

## Problema y protocolo

El objetivo es reconocer 6 gestos de tenis (derecha, saque, revés a una mano, revés a dos
manos, globo y espera) con 4 acelerómetros: pecho, cintura y las dos muñecas. Cada muestra
es una ventana de 4 s (200 muestras × 12 canales). Se entrena con 12 jugadores (P1–P12) y el
test son 8 jugadores distintos.

- **Validación:** LOSO-12. En cada ronda se entrena con 11 personas y se valida con la que
  falta. Las ventanas se solapan un 75 %, así que una división aleatoria inflaría la nota.
- **Métrica:** Macro F1 sobre las predicciones fuera de ronda (OOF) de las 12 personas
  juntas, con **IC 95 % por bootstrap de personas** (1000 réplicas, semilla 0).
- **Registro:** toda cifra sale del arnés `lib/validacion.py:evaluar_loso`. Este guarda un
  CSV por experimento en `results/experimentos/` y sus predicciones OOF en `results/oof/`.

## Resultados (LOSO-12)

| Paso | id en el registro | Macro F1 (%) | IC 95 % |
|---|---|---:|---|
| Baseline: 72 funcionales + Random Forest | `baseline_rf72` | 69,47 | 62,58–75,45 |
| + features de tenis (forma de la muñeca) · R2 | `r2_rf88_forma_muneca` | 72,44 | 66,02–78,34 |
| + normalización por sujeto (mismo RF) | `r1_rf72_normsuj_senal` | 80,69 | 77,07–84,03 |
| LogReg + 75 features de forma · R2 | `r2_logreg75_forma_normsuj_feat` | 84,67 | 79,96–88,88 |
| Ensemble LogReg + HistGB + SVM · R3 | `r3_ensemble3_85_normfeat` | 84,29 | 79,32–89,18 |
| FCN, 3 bloques · R4 | `r4_fcn_853_interno_v1` | 89,28 | 85,02–93,31 |
| CNN sobre la señal cruda (envío v1) | `r1_cnn_profunda_sin_int_e15` | 92,19 | 88,31–95,37 |
| CNN + aumentación, 3 semillas · R4 | `r4_s2_cnn_profunda_escalado_3sem` | 93,25 | 89,59–96,31 |
| CNN, 5 semillas | `r1_cnn_profunda_e15_5sem` | 93,19 | 89,34–96,25 |
| + AdaBN | `r1_5sem_adabn_colab` | 94,23 | 89,94–97,29 |
| **+ pseudoetiquetado (modelo final, envío v2)** | `r1_5sem_adabn_pseudo95` | **95,93** | **92,43–98,51** |

El registro completo, con 79 experimentos, está en `results/experimentos/`.

**Modelo final.** La red es `cnn_profunda` (4 bloques Conv1D 32-64-128-128 con BatchNorm,
GAP y Dropout 0,3), sobre la señal normalizada por sujeto × aparato. Se entrena 15 épocas
fijas, y se promedia el softmax de 5 semillas. Al predecir se aplica **AdaBN**: la BatchNorm
se recalcula en cada sujeto × aparato, sin etiquetas. Después viene el **pseudoetiquetado**:
se reentrenan otras 5 redes con el train más las ventanas sin etiqueta cuya probabilidad
media es ≥ 0,95. AdaBN y el pseudoetiquetado los autorizó el profesor el 10 dic. Cada ventana
se clasifica sola: no se usa ni el orden ni el `timestamp`.

## Estructura

```
lib/            código común: carga de datos, normalización, features, aumentación,
                redes (red_loso, AdaBN, pseudoetiquetado), arnés LOSO y envíos
ref/            scripts de los profesores (challenge_utils, download_data, …)
notebooks/      trabajo de cada rol (R1–R4) y la exploración inicial (00, 01)
scripts/        verificar_registro.py y predecir_final.py
results/        experimentos/ (registro) y oof/ (predicciones fuera de ronda)
models/final/   pesos del modelo final: etapa1/, etapa2/ y pseudoetiquetas.csv
submissions/    los CSV enviados (v1, v2) y el regenerado desde los pesos
poster/         el póster en PDF (A0)
  figuras/      sus figuras y los scripts que las generan
```

## Cómo reproducir

Todo se ejecuta desde la raíz del repo.

**1. Datos.** No se redistribuyen. Se descargan con el script oficial, que los deja en
`challenge_data/`:

```bash
python ref/download_data.py
```

**2. Entorno** (Python 3.14; ver `requirements.txt`):

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows / Git Bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # o el de CPU
pip install -r requirements.txt
export KERAS_BACKEND=torch
```

**3. Verificar todas las cifras LOSO** (segundos, sin entrenar). Recalcula el Macro F1, el
IC y la accuracy desde `results/oof/` y los compara con el registro:

```bash
python scripts/verificar_registro.py
```

Resultado: **73 experimentos coinciden y ninguno es distinto**. Hay 6 experimentos de R2
(`r2_*_forma_normsuj_*`, `r2_rf85/88_normsuj_*`) que se registraron desde sus notebooks
(`notebooks/R2_features/03_features.ipynb` y `05_aporte_85_88_normalizadas.ipynb`) sin
guardar las OOF. Se reproducen ejecutando esos notebooks: son modelos clásicos, deterministas,
y tardan minutos.

**4. Regenerar el CSV final desde los pesos** (un par de minutos, sin entrenar):

```bash
python scripts/predecir_final.py
```

Carga las 5 redes de `models/final/etapa2/` y predice el test con AdaBN. Escribe
`submissions/v2_reproducible_desde_pesos.csv` con **exactamente las mismas 11 520
predicciones** que `submissions/v2_reproducible.csv`: el script imprime la coincidencia, que
da 100 %. Lo comprobamos en GPU y en CPU. En Windows el archivo sale además idéntico byte a
byte; en otros sistemas solo pueden cambiar los finales de línea.

**5. Repetir el LOSO del modelo final** (~80 min con GPU):

```bash
python notebooks/R1_coordinacion/r1_red.py --id r1_5sem_adabn_pseudo95_repe --arq cnn_profunda \
    --internos 0 --epocas 15 --semillas 5 --adabn --pseudo 0.95
```

**6. Reentrenar el modelo final desde cero y generar el envío** (~12 min con una RTX 3050):

```bash
python notebooks/R1_coordinacion/r1_red.py --id r1_5sem_adabn_pseudo95 --arq cnn_profunda \
    --internos 0 --epocas 15 --semillas 5 --adabn --pseudo 0.95 \
    --solo-envio --envio v2_reproducible --modelos models/final
```

Así se generaron los pesos de `models/final/` y `submissions/v2_reproducible.csv`.

### Nota sobre la v2 enviada

La v2 se generó el 10 dic con este mismo comando, pero **sin guardar los pesos**, y en GPU el
entrenamiento no es determinista bit a bit. Por eso el 13 dic se reentrenó una vez y se
guardaron los pesos (paso 6). El CSV resultante coincide con la v2 enviada en un
**99,07 %** de las ventanas (cambian 107 de 11 520). Es una variación del mismo orden que la
que vimos entre ejecuciones de la misma red. Con los pesos publicados, `v2_reproducible.csv`
se reproduce exactamente.

### Envíos

| Envío | Experimento | LOSO Macro F1 | Cómo se generó |
|---|---|---:|---|
| v1 (6 dic) | `r1_cnn_profunda_sin_int_e15` | 92,19 % | `notebooks/R1_coordinacion/05_red_colab.ipynb` (Colab, GPU), celda 9b |
| v2 (final) | `r1_5sem_adabn_pseudo95` | 95,93 % | `r1_red.py` con el comando del paso 6, en la GPU del PC |

### Notebooks

Los notebooks se ejecutaron en Google Colab con esta carpeta en Google Drive
(`/content/drive/MyDrive/INSE_Challenge`). Para ejecutarlos, hay dos opciones: subir el repo
a Drive con ese nombre, o cambiar la ruta `BASE` de su primera celda por la ruta local.
`lib/` y `scripts/` no dependen de Colab.
