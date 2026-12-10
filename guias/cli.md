# Uso del CLI

Ejecuta los comandos desde la raíz del repositorio, con el entorno instalado. El CLI `blast-mot` sirve para descubrir recursos; el script `build_run.py` calcula la evaluación que consume el visor web.

## Listar los recursos

```bash
blast-mot resources videos
blast-mot resources samples --video-id demo
```

Ambos comandos usan `datos/` por defecto. Para un árbol de datos en otra ubicación:

```bash
blast-mot resources videos --data-dir ejemplos/demo/datos
blast-mot resources samples --video-id demo --data-dir ejemplos/demo/datos
```

La lista de videos muestra el ID, la ruta relativa y el origen (`raw` o `preprocessed`). Si hay un clip preprocesado compatible, el catálogo lo prefiere al original. Las muestras son archivos `.txt` MOT dentro de `blasts/<video_id>/tracks/`.

## Ejecutar una evaluación seleccionando por ID

```bash
python herramientas/audit_tool/scripts/build_run.py \
  --data-dir ejemplos/demo/datos \
  --video-id demo \
  --sample-id demo \
  --algorithm "demo sintético" \
  --frame-offset 1 \
  --min-track-length 5 \
  --seed 7 \
  --run-id demo-seed-7
```

El proceso valida el video con `ffprobe`, lee las detecciones MOT y crea `run.json` en `resultados/corridas/<run-id>/`. La salida queda fuera de Git. La semilla se registra en los metadatos y se aplica a los estimadores que usan el generador aleatorio global de NumPy; otros componentes conservan sus semillas o estados propios.

## Ejecutar con rutas explícitas

El modo por ID requiere `--video-id` y `--sample-id` juntos. Para datos fuera del catálogo, se pueden dar rutas directas:

```bash
python herramientas/audit_tool/scripts/build_run.py \
  --video /ruta/al/video.mp4 \
  --tracks /ruta/al/tracks.txt \
  --config /ruta/a/config.yaml \
  --run-id evaluacion-01
```

## Argumentos

| Argumento | Requerido | Valor predeterminado | Uso |
|---|---:|---|---|
| `--video` o `--video-id` | Sí, uno | — | Ruta de video o ID del catálogo. |
| `--tracks` o `--sample-id` | Sí, uno | — | Ruta MOT o ID de muestra del video seleccionado. En modo ID se requieren ambos IDs. |
| `--data-dir` | No | `<raíz del repositorio>/datos` | Carpeta raíz del árbol descrito en [`datos/README.md`](../datos/README.md). |
| `--config` | No | `blasts/<video_id>/config.yaml` si existe; si no, config del paquete | Archivo YAML de parámetros de cámara y evaluación. En modo de rutas directas se usa la configuración del paquete si se omite. |
| `--algorithm` | No | ID de la muestra o nombre derivado del archivo | Texto para identificar el algoritmo en la interfaz y el Excel. |
| `--run-id` | Sí | — | Nombre de la corrida y carpeta de salida. No puede ser vacío ni contener separadores de ruta. |
| `--output-dir` | No | `resultados/corridas` | Carpeta donde guardar el paquete de auditoría. |
| `--frame-offset` | No | `0` | Desfase que aplica el visor al alinear cuadros MOT con los del video. La numeración usada por la evaluación no se recalcula. |
| `--min-track-length` | No | `5` | Detecciones mínimas para conservar una trayectoria. |
| `--seed` | No | Sin fijar | Semilla de NumPy para los estimadores que usan inicialización aleatoria. |
| `--valid-threshold` | No | Regla propia del evaluador | Umbral legado opcional de `phys_score`; úsalo solo para una comparación compatible con corridas anteriores. |
| `--noise-threshold` | No | `0.50` | Umbral de ruido para la clasificación M2. |
| `--fps` | No | FPS detectado en el video | Sobrescribe la frecuencia aplicada a la evaluación. |
| `--no-estimators` | No | Ejecuta los cinco estimadores | Omite la segunda pasada usada por los estimadores no supervisados. M1 y M2 siguen ejecutándose salvo en modo ciego. |
| `--blind` | No | Desactivado | No guarda ni expone veredictos de M1/M2 en la corrida de revisión humana ciega. |
| `--proxy` | No | Sin proxy | Video de reproducción alternativo para la interfaz; las cajas siguen en coordenadas del video original. |
| `--pipeline-json` o `--pivot-frame` + `--pivot-pixel U V` | No | Sin extrapolación | Añade la extrapolación balística si están disponibles los datos del pivote. |
| `--georef`, `--tracker-3d`, `--origin-mode`, `--origin-priors` | No | Sin georreferenciación | Opciones avanzadas del flujo de extrapolación 3D. |
| `--truth-json` | No | Sin verdad sintética | Adjunta etiquetas de una fuente sintética JSON compatible; se ignora en corridas ciegas. |

`--pivot-frame` solo tiene efecto junto con `--pivot-pixel`. `--pipeline-json` proporciona ambos valores en un archivo. Las opciones de georreferenciación requieren los artefactos creados por los scripts correspondientes.

Para ver la ayuda actual del programa:

```bash
python herramientas/audit_tool/scripts/build_run.py --help
blast-mot --help
```

## Demo de extremo a extremo

Genera datos sintéticos reproducibles con la misma organización que los datos reales:

```bash
python herramientas/audit_tool/scripts/make_demo.py \
  --catalog --seed 7 --out ejemplos/demo/datos
```

Lista los recursos y crea una corrida:

```bash
blast-mot resources videos --data-dir ejemplos/demo/datos
blast-mot resources samples --data-dir ejemplos/demo/datos --video-id demo
python herramientas/audit_tool/scripts/build_run.py \
  --data-dir ejemplos/demo/datos --video-id demo --sample-id demo \
  --algorithm "demo sintético" --frame-offset 1 --seed 7 --run-id demo-seed-7
```

Inicia después la [interfaz web](interfaz_web.md) con la misma raíz de datos para revisar la corrida y descargar el Excel:

```bash
BLAST_MOT_DATA_DIR=ejemplos/demo/datos ./herramientas/audit_tool/run.sh
```

La salida sintética sirve para comprobar instalación y flujo de archivos; no es un resultado experimental ni una validación científica independiente.

## Errores de entrada

- Si un ID no existe, comprueba primero `resources videos` y luego `resources samples --video-id <id>`.
- Si un ID resuelve a varios videos compatibles, indica una ruta exacta con `--video`.
- Si el archivo no existe o no tiene una extensión admitida, se informa la ruta o los formatos aceptados.
- Si la muestra tiene columnas inválidas o no deja trayectorias tras el filtro de longitud, el mensaje identifica el problema y el valor de `--min-track-length`.
- Si `ffprobe` no puede leer el archivo, revisa el códec y la instalación de FFmpeg.
