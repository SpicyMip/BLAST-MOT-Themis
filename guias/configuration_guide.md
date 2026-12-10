# Guía de Configuración y Calibración del Framework

Esta guía detalla los parámetros de configuración del evaluador MOT para flyrocks sin Ground Truth ([`config/default_config.yaml`](../src/blast_mot/config/default_config.yaml)), explicando su fundamento físico, la conversión de unidades, la calibración de umbrales y el esquema de puntuación continua.

---

## 1. Geometría de Captura y Escala (`camera`)

Para evaluar la física de las trayectorias (velocidad, aceleración, arrastre balístico), el evaluador convierte las posiciones de los bounding boxes $(x_{px}, y_{px})$ a coordenadas métricas $(x_m, y_m)$ en el plano del suelo. **Estos dos parámetros, `fps` y `gsd_m_per_px`, son los que fijan toda la escala física del módulo 2.**

```yaml
camera:
  fps: 29.97                    # Medido con ffprobe (30000/1001)
  altitude_agl_m: 173.2         # DJI RelativeAltitude, media sobre 787 frames
  focal_length_px: 2699.0       # fx de la matriz intrínseca calibrada — parámetro autoritativo
  gsd_m_per_px: 0.0642          # = altitude_agl_m / focal_length_px
  focal_length_mm: 24.0         # Nominal, superado por focal_length_px
  pixel_pitch_um: 6.4           # Nominal, superado por focal_length_px
  image_width_px: 3840
  image_height_px: 2160
```

### Cálculo del factor de escala (GSD)

Cuando existe una calibración de cámara, la GSD se obtiene **directamente** del término $f_x$ de la matriz intrínseca, que es la misma definición que usa el tracker (`PIXELS_PER_METER = camMatrix[0,0] / distance_m`):

$$\text{GSD} = \frac{h_{\text{clearance}}}{f_x} = \frac{173.2}{2699} = 0.0642\ \text{m/px}$$

Usar `gsd_from_calibration(clearance_m, focal_length_px)` en vez de `estimate_gsd(altitud, focal_mm, pitch_um)`. La forma con milímetros y micrómetros solo sirve para *reconstruir* $f_x$ a partir de una ficha técnica, y es precisamente ahí donde se cuela un error de escala sin que nada falle de forma visible.

### El error de escala que estos valores corrigen

La configuración anterior era `fps: 60` y `gsd_m_per_px: 0.032`, derivada de $120\ \text{m} / 24\ \text{mm} / 6.4\ \mu\text{m}$. Ambos valores eran incorrectos, y por un factor de dos **en direcciones opuestas**:

| Parámetro | Valor anterior | Valor medido | Fuente de la medición | Factor |
| :--- | ---: | ---: | :--- | ---: |
| `fps` | 60 | 29.97 | `ffprobe` (30000/1001) | 2.00× alto |
| `altitude_agl_m` | 120.0 | 173.2 | Telemetría DJI `RelativeAltitude` | 1.44× bajo |
| $f_x$ implícito | 3750 px | 2699 px | Calibración de tablero, 45 imágenes, error de reproyección 0.57 px | 1.39× alto |
| `gsd_m_per_px` | 0.032 | 0.0642 | $h/f_x$ | 2.01× bajo |

La velocidad se calcula como $v = \Delta_{px}\cdot \text{GSD}\cdot \text{fps}$, y $0.032\times 60 = 1.920$ frente a $0.0642\times 29.97 = 1.924$. **Los dos errores se cancelaban casi exactamente en la velocidad**, que es la razón por la que nada parecía estar mal. No se cancelan en:

* las **posiciones métricas**, que valían la mitad de lo real;
* el **coeficiente de arrastre** $\beta$, en unidades $1/\text{m}$, que valía el doble;
* la **prueba $\chi^2$**, porque $\mathbf{R}$ está en $\text{px}^2$ y la dinámica en metros, de modo que $\mathbf{S}_k$ no es invariante ante el cambio de escala.

Sobre los 1428 tracks reales, corregir la escala reclasificó el **6.9 %** de las trayectorias y llevó la velocidad de lanzamiento mediana de $14.8$ a $29.7$ m/s (p90 de $43$ a $86$ m/s), que es el rango físicamente esperable para flyrock.

### Identificabilidad de $\beta$ y longitud de track

El coeficiente de arrastre solo es recuperable si el track dura lo suficiente. Medido sobre los datos reales:

| Longitud | Tracks | $\hat\beta$ mediano | % en el clamp superior |
| :--- | ---: | ---: | ---: |
| 5–9 frames | 1045 | 0.142 | 31.3 % |
| 10–19 | 254 | 0.402 | 35.4 % |
| 20–49 | 113 | 0.148 | 24.8 % |
| **50+** | **16** | **0.00766** | **12.5 %** |

Con menos de ~20 detecciones el término de arrastre aporta menos que el ruido de medición, y la estimación la dominan el prior y el clamp en vez de los datos. Solo los tracks largos devuelven un $\hat\beta$ dentro del rango físico ($0.004$–$0.006\ 1/\text{m}$). Léase $\hat\beta$ como diagnóstico únicamente cuando `n_frames` es grande.

---

## 2. Parámetros Físicos de la Tronadura (`blast`)

Definen el modelo balístico 2D con resistencia aerodinámica cuadrática ($F_d = \frac{1}{2}\rho C_d A v^2$).

```yaml
blast:
  rock_density_kg_m3: 2700.0     # Densidad típica de roca andesítica/granítica (kg/m³)
  drag_coefficient: 0.47         # Coeficiente de arrastre aerodinámico (esfera ≈ 0.47)
  fragment_area_m2: 0.01         # Área frontal promedio del fragmento (m²)
  fragment_mass_kg: 0.5          # Masa estimada promedio (kg)
  max_initial_velocity_ms: 150.0 # Límite superior físico de eyección (m/s)
  gravity_ms2: 9.81              # Aceleración de gravedad (m/s²)
  air_density_kg_m3: 1.225       # Densidad del aire a nivel del mar (kg/m³)
```

* **Límite de velocidad (`max_initial_velocity_ms`):** Las rocas eyectadas en minería a cielo abierto raramente superan los $80-120\text{ m/s}$. Cualquier trayectoria con $v_0 > 150\text{ m/s}$ es un error de asociación (teleportación del tracker) y se penaliza asignando `phys_score = 0.0`.

---

## 3. Módulo 1: Calidad Geométrica y Estadística (`module1_sqe`)

Evalúa la coherencia interna de la trayectoria usando extracción de features intra-track y modelos de mezclas gaussianas (GMM).

```yaml
module1_sqe:
  sigma_threshold: 2.5          # Desviación estándar máxima intra-track antes de marcar como False Alarm
  delta_mu_threshold: 2.0       # Diferencia mínima de medias GMM para detectar ID Switch (|μ₁ - μ₂|)
  max_direction_smoothness: 0.8 # Cambio medio angular máximo permitido (rad)
  max_angular_kink: 1.35        # Quiebre angular máximo en un solo frame (rad ≈ 77°)
  max_curvature: 4.0            # Curvatura espacial máxima permitida (1/m)
  min_track_length: 5           # Longitud mínima de frames para evaluar un track
```

### Justificación de Umbrales:
* **`max_angular_kink = 1.35 rad` ($\approx 77^\circ$):** Una roca en vuelo balístico libre no puede cambiar bruscamente de rumbo en el aire. Si entre el frame $t-1$, $t$ y $t+1$ el ángulo de velocidad cambia bruscamente ($\Delta\theta > 1.35\text{ rad}$), se clasifica de inmediato como `FALSE_ALARM` (descarte de patrones en rayo/zigzag).
* **`max_direction_smoothness = 0.8 rad`:** Limita el promedio de cambios de dirección en todo el track.

---

## 4. Módulo 2: Validación Física (UKF/CKF + Suavizado RTS + NIS) (`module2_nis`, `dem`)

Audita cada track en cuatro etapas: inicialización robusta Theil-Sen, filtrado
sigma-point sobre un estado aumentado de 5 dimensiones, suavizado retrospectivo
de Rauch-Tung-Striebel, y prueba $\chi^2$ sobre el residuo suavizado.

```yaml
module2_nis:
  confidence_level: 0.95
  violation_rate_threshold: 0.15
  min_track_length: 5

  filter_type: "ukf"                 # "ukf" (2L+1 puntos sigma) o "ckf" (2L puntos cubatura)
  residual_covariance_mode: "exact"  # "exact" → R − H·Pˢ·Hᵀ  |  "conservative" → H·Pˢ·Hᵀ + R
  ukf: {alpha: 1.0e-3, beta: 2.0, kappa: 0.0}

  init_estimator: "theil_sen"        # "theil_sen" o "tempsac"
  init_window: 10
  init_outlier_sigma: 3.0

  beta_parameterization: "log"
  beta_prior: 0.0058
  beta_prior_var: 1.0

  accel_psd: 2.0
  beta_psd: 1.0e-4
  measurement_noise_std_px: 2.0

  adaptive_noise: {enabled: true, window: 15, adaptation_rate: 0.10, prior_pull: 0.05}

dem:
  enabled: false
  geotiff_path: null
```

### Estado aumentado y coeficiente balístico

El estado es $\mathbf{X}_a = [p_x, p_y, v_x, v_y, \beta]^T$, donde
$\beta = \tfrac{1}{2}\rho_{aire} C_d A/m$ deja de ser una constante configurada y
pasa a **estimarse por track**. Un fragmento que voltea caóticamente cambia su
área frontal en vuelo, y con $\beta$ fijo ese error se absorbe como aceleración
espuria.

* **`beta_parameterization: "log"`** almacena $\ln\beta$, lo que garantiza
  $\beta > 0$ por construcción. Con parametrización lineal, un punto sigma que
  caiga en $\beta < 0$ produce arrastre que *acelera* al fragmento y la
  covarianza diverge en pocos pasos.
* **`beta_prior_var: 1.0`** — mantener $\le 1.0$. En unidades logarítmicas esto
  es una dispersión de los puntos sigma de $9\times$ en $\beta$. Con $4.0$ los
  puntos de cubatura alcanzan $\beta \times 88$, un régimen tan no lineal que el
  CKF converge a arrastre nulo en 3 de 12 tracks sintéticos. El UKF lo tolera
  solo porque $\alpha = 10^{-3}$ colapsa sus puntos hacia la media.

### Calibración del estadístico $\chi^2$

`residual_covariance_mode` decide si el umbral 5.991 significa lo que dice.
El suavizador **ya consumió** $\mathbf{z}_k$ al calcular $\hat{\mathbf{X}}^s_k$,
de modo que estimación y medición están correlacionadas y la covarianza correcta
del residuo es $\mathbf{R} - \mathbf{H}\mathbf{P}^s_k\mathbf{H}^T$, no la suma.
Medido por Monte Carlo sobre tracks sintéticos limpios:

| modo | NISˢ medio (teórico 2.0) | tasa de violación (nominal 0.05) |
|---|---|---|
| `exact` | 1.94 | 0.048 |
| `conservative` | 1.64 | 0.031 |

`exact` es el valor por defecto. `conservative` nunca produce una covarianza
indefinida, pero su umbral debe calibrarse empíricamente.

### Por qué el suavizado, y qué hace realmente

A través de una oclusión por humo la covarianza a priori crece, y como el
estadístico **divide** por $\mathbf{S}_k = \mathbf{H}\mathbf{P}_{k|k-1}\mathbf{H}^T + \mathbf{R}$,
el NIS causal en la reaquisición queda *desinflado*, no disparado: medido sobre
oclusiones de 18 frames, la covarianza a priori crece $\times 4.8$ y el NIS
causal promedia $0.68$ frente a 2 grados de libertad, violando su cota en el
$0\%$ de los ensayos. El suavizado restituye la calibración y además reduce el
RMSE de posición de $0.093$ m a $0.060$ m.

Los suavizadores `SlidingNIS` y `FadingMemoryNIS` fueron **eliminados**: suavizaban
el estadístico con una ventana y un factor de decaimiento sin interpretación
física ni umbral calibrado. Suavizar la *estimación* corrige la distribución del
estadístico en su origen.

### Ruido de proceso adaptativo (ASNC)

`adaptive_noise` ajusta $Q_{\beta\beta}$ por concordancia de covarianzas en el
dominio logarítmico, como integrador con fuga:

$$\ln q_{k+1} = \ln q_k + \eta \ln r_k - \lambda (\ln q_k - \ln q_0), \qquad r_k = \overline{\text{NIS}}_k / n_z$$

La fuga $\lambda$ (`prior_pull`) es imprescindible: un integrador puro alimentado
por la media de una ventana finita hace un paseo aleatorio en $\ln q$ y satura
contra un tope aunque el filtro sea perfectamente consistente. El desplazamiento
de régimen permanente es $(\eta/\lambda)\ln r$, es decir $q_{ss}/q_0 = r^2$ con
los valores por defecto.

### Georreferenciación dinámica por DEM (`dem`)

Con `enabled: false` (por defecto) se usa una GSD escalar constante. Con
`enabled: true` la escala pasa a depender de la posición:

$$\text{GSD}(p_x,p_y) = \frac{h_{vuelo} - \mathbf{Z}_{DEM}(p_x,p_y)}{f}\times \text{PixelSize}$$

Sin `geotiff_path` se emplea `FlatDEM`, **numéricamente idéntico** a la GSD
constante (los tests verifican igualdad bit a bit), de modo que activar la
sección sin un DEM real no altera ningún resultado. Cargar un GeoTIFF requiere
el extra opcional `rasterio`: `pip install -e ".[dem]"`.

**Limitación conocida:** el denominador es la distancia cámara-*suelo*. Un
fragmento en vuelo a altura $z_{roca}$ requiere $h_{vuelo} - z_{roca}$. El DEM
corrige la topografía del banco pero no la altura propia del fragmento, que para
una roca que sube 40 m es el término de paralaje dominante (a 173.2 m de altura
de vuelo la GSD pasa de $0.0642$ a $0.0494$ m/px, un error de escala del $23\%$). El parámetro
`object_height_m` permite inyectar esa estimación cuando exista.

---

## 5. Módulo 3: Pruebas Metamórficas y Ponderación por Dominio (`module3_mt`)

Evalúa la invarianza del tracker ante perturbaciones del video y asigna ponderaciones según la naturaleza física del problema.

```yaml
module3_mt:
  wasserstein_threshold: 0.15   # Umbral máximo de divergencia de Wasserstein W1
  n_synthetic_insertions: 3     # Inserciones sintéticas para MR10
  mr_weights:                   # Ponderaciones de importancia por dominio
    MR1_RigidRotation: 0.15     # Invarianza geométrica por rotación 180°
    MR2_HorizontalFlip: 0.15    # Invarianza por espejado horizontal
    MR3_VerticalFlip: 0.15      # Invarianza por espejado vertical
    MR6_GaussianNoise: 0.30     # Robustez ante ruido de sensor UAV (0.15 c/u para σ=0.01 y 0.03)
    MR4_Darkening: 0.10         # Tolerancia a sombras y baja luz
    MR5_Overexposure: 0.10      # Tolerancia a destellos de detonación
    MR7_Downscale: 0.05         # Peso reducido: pérdida de pequeños fragmentos es límite óptico
```

---

## 6. Composición Global de Métricas (`composer`)

Pondera los tres pilares del framework para producir el score general de calidad:

$$\text{FinalScore} = w_{\text{SQE}} \cdot \text{SQE} + w_{\text{NIS}} \cdot \text{PhysScore} + w_{\text{MT}} \cdot \text{RobScore}$$

```yaml
composer:
  weights:
    sqe: 0.40                   # Peso del Módulo 1 (Consistencia estadística/morfológica)
    nis: 0.35                   # Peso del Módulo 2 (Consistencia física balística)
    mt: 0.25                    # Peso del Módulo 3 (Robustez metamórfica)
```

---

## 7. Estimadores estadísticos no supervisados (`statistical_estimators`)

El paquete incluye Forward-Backward, clases latentes, Dawid-Skene, Royle-Link/Miller y
GM-PHD. Sus definiciones y entradas están en la
[guía de estimadores](statistical_confusion_matrix.md). Esta documentación no incluye
resultados de un video o tracker particular; cada ejecución debe conservar su propia
configuración y sus archivos de entrada.
