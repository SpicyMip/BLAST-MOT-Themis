# Manual de Referencia de la API de BLAST-MOT (Español)

**`BLAST-MOT`** (*Ballistic & Latent Analysis for Self-evaluating Trackers in Multi-Object Tracking*) es un framework no supervisado e informado por la física para la evaluación de algoritmos de seguimiento de múltiples objetos sin necesidad de Verdad Terreno (*Ground Truth*).

---

## 1. Instalación e Importación Rápida

```bash
# Instalación en modo editable
git clone https://github.com/SpicyMip/BLAST-MOT-Themis.git
cd BLAST-MOT-Themis
pip install -e .
```

Para instalar la interfaz web y dependencias fijadas, sigue la [guía de instalación](instalacion.md). Este manual de referencia conserva detalles de la API de alto nivel; para el contrato vigente de recursos y trackers externos, consulta [integración Python](integracion_python.md).

```python
import blast_mot as bm
```

---

## 2. API de Alto Nivel (`BLASTMOT`)

### Clase `bm.BLASTMOT`
Orquestador principal que ejecuta de forma automática los 3 módulos del framework y la suite de benchmarking no supervisado.

#### Constructor
```python
bm.BLASTMOT(config: Union[dict, str, Path] = "config/default_config.yaml")
```
* **Parámetros:**
  * `config` (*dict | str | Path*): Diccionario de configuración o ruta al archivo YAML con los parámetros de la cámara, física y umbrales.

#### Métodos

##### `evaluate(tracks, run_mt_ideal=True) -> BLASTReport`
Ejecuta la evaluación completa sobre el conjunto de trayectorias.
* **Parámetros:**
  * `tracks` (*TrackDict | pd.DataFrame*): Diccionario de trayectorias estructurado o DataFrame de pandas generado por el tracker.
  * `run_mt_ideal` (*bool*, opcional, por defecto `True`): Si es `True`, ejecuta el motor metamórfico analítico en memoria.
* **Retorno:**
  * Objeto `BLASTReport` con las métricas consolidadas.

---

### Clase `bm.BLASTReport`
Contenedor estructurado de resultados.

#### Métodos y Atributos
* `report.summary() -> str`: Retorna una cadena formateada con la tabla de benchmark y el resumen clínico de cada módulo.
* `report.sqe_result`: Resultados del Módulo 1 (SQE).
* `report.nis_result`: Resultados del Módulo 2 (NIS EKF).
* `report.mt_report`: Resultados del Módulo 3 (Robustez Metamórfica).
* `report.benchmark_report`: Resultados de los 5 estimadores de matrices de confusión no supervisadas.
* `report.mcf_score` (*float*): Suma ponderada de SQE, `phys_score` y `rob_score`, usando los pesos `composer.weights` de la configuración. Los valores predeterminados son 0.40, 0.35 y 0.25.

---

## 3. Entrada de Datos y Conversión (`TrajectoryParser`)

### Clase `bm.TrajectoryParser`
Utilidad estática para cargar y convertir archivos de texto o DataFrames en memoria.

#### Métodos

##### `TrajectoryParser.from_dataframe(df, min_track_length=1) -> TrackDict`
Convierte un `pandas.DataFrame` de detecciones al formato interno del framework.
* **Parámetros:**
  * `df` (*pd.DataFrame*): DataFrame con columnas estándar MOT (`frame`, `track_id`, `bb_left`, `bb_top`, `bb_width`, `bb_height`) o de detección de flyrock (`frame`, `track_id`, `u`, `v`, `area`, `peak_intensity`).
  * `min_track_length` (*int*, por defecto `1`): Longitud mínima de cuadros para conservar la trayectoria.
* **Retorno:**
  * `TrackDict`: Diccionario `{track_id: [Detection, ...]}` ordenado por `frame_id`.

##### `TrajectoryParser.load(path, min_track_length=1, delimiter=",") -> TrackDict`
Carga un archivo de texto en formato MOTChallenge (`.txt` o `.csv`).
* **Parámetros:**
  * `path` (*str | Path*): Ruta al archivo en disco.
  * `delimiter` (*str*, por defecto `","`): Separador de columnas.

---

## 4. Módulo 1: Calidad Estadística (`SQEEvaluator`)

### Clase `bm.SQEEvaluator`
Evalúa la regularidad morfológica intra-track y detecta *ID switches* y falsas alarmas mediante modelos de mezclas gaussianas (GMM).

```python
sqe_eval = bm.SQEEvaluator(config)
sqe_result = sqe_eval.evaluate(tracks, video_frames=None)
```
* **Métricas Retornadas (`SQEResult`):**
  * `sqe_result.sqe_score` (*float*): Índice global armónico $\text{SQE} \in [0, 1]$.
  * `sqe_result.n_valid` (*int*): Cantidad de trayectorias morfológicamente válidas.
  * `sqe_result.n_false_alarms` (*int*): Cantidad de detecciones espurias (polvo).
  * `sqe_result.n_id_switches` (*int*): Cantidad de saltos de identidad bimodal.

---

## 5. Módulo 2: Validación Cinemática EKF (`NISEvaluator`)

### Clase `bm.NISEvaluator`
Contrasta cada trayectoria con la dinámica balística configurada usando el filtro sigma-point y los residuos NIS suavizados.

```python
nis_eval = bm.NISEvaluator(config)
nis_result = nis_eval.evaluate(tracks)
```
* **Métricas Retornadas (`NISResult`):**
  * `nis_result.phys_score` (*float*): Puntuación física de cumplimiento $\text{PhysScore} \in [0, 1]$.
  * `nis_result.n_valid` (*int*): Cantidad de trayectorias cinemáticamente válidas ($\chi^2 \le 5.991$).
  * `nis_result.n_violations` (*int*): Trayectorias que violan las leyes del movimiento balístico.

---

## 6. Módulo 3: Pruebas Metamórficas (`MetamorphicTestingEngine`)

### Clase `bm.MetamorphicTestingEngine`
Evalúa la invarianza del tracker ante perturbaciones geométricas isomórficas (180°, espejados), fotométricas (luz/sombra) y ruido de sensor con *Soft-Scoring* ponderado por dominio.

```python
mt_engine = bm.MetamorphicTestingEngine(config)
mt_report = mt_engine.evaluate_ideal_robustness(tracks)
```
* **Métricas Retornadas (`MTReport`):**
  * `mt_report.rob_score` (*float*): Puntuación ponderada de robustez $\text{RobScore} \in [0, 1]$.
  * `mt_report.n_violations` (*int*): Cantidad de relaciones metamórficas violadas.
  * `mt_report.mr_results`: Diccionario detallado con el score de cada prueba individual.

---

## 7. Suite de 5 Estimadores de Matrices de Confusión No Supervisadas

### Clase `bm.UnsupervisedConfusionMatrixHub`
Ejecuta concurrentemente los 5 marcos del estado del arte para resolver el problema del oráculo y calcular $\widehat{\text{TP}}, \widehat{\text{FP}}, \widehat{\text{FN}}, \widehat{\text{TN}}$:

```python
hub = bm.UnsupervisedConfusionMatrixHub(config)
report = hub.evaluate_all(tracks, sqe_res=sqe_res, nis_res=nis_res)
print(report.comparison_table)
print(f"MCC Consenso: {report.consensus_mcc:.4f}")
```

#### Los 5 Estimadores Individuales Disponibles:
1. **`bm.ForwardBackwardEstimator(drift_threshold_px=15.0)`**:
   Mide el error de deriva cíclica $d_{FB}$ bajo reversión temporal newtoniana.
2. **`bm.LatentClassEstimator(n_classes=3)`**:
   Ajusta un modelo de Análisis de Clases Latentes (LCA) sobre el vector multivariante $\mathbf{U}_i$ mediante EM.
3. **`bm.DawidSkeneEstimator()`**:
   Calcula la matriz estocástica individual de error $\mathbf{M}^{(k)}$ para consenso multimodelo.
4. **`bm.RoyleLinkMillerEstimator(grid_x=128, grid_y=72)`**:
   Modela la ocupación jerárquica en vóxeles 3D ($30 \times 30\text{ px}$) desacoplando detección real de clutter.
5. **`bm.GMPHDEstimator()`**:
   Estima la densidad de clutter espacial de Poisson ($\lambda_c$) y la masa total de rocas mediante RFS.

---

## 8. Ejemplo Mínimo para Jupyter Notebook

```python
import blast_mot as bm

# 1. Cargar datos del tracker (DataFrame en memoria)
tracks = bm.TrajectoryParser.from_dataframe(df_tracks, min_track_length=5)

# 2. Evaluar con BLAST-MOT
evaluator = bm.BLASTMOT()
report = evaluator.evaluate(tracks)

# 3. Mostrar reporte completo
print(report.summary())
```
