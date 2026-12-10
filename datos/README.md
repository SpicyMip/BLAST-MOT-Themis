# `datos/` — convención

Todo el contenido está **git-ignored**; solo se versiona esta estructura
(este README). Datos reales: almacenamiento externo; en local se enlazan con `ln -s <origen> datos/<carpeta>`.

## Estructura mínima para evaluar un video

Los IDs son nombres de carpeta compartidos por el clip y sus muestras. No se guardan rutas absolutas en la configuración del proyecto.

```text
datos/
├── raw/<video_id>/
│   └── <video>.<mp4|m4v|mov|avi|mkv|webm>   [video requerido si no hay clip procesado]
└── blasts/<video_id>/
    ├── preprocessed/
    │   └── <video procesado>.<ext>           [opcional; se prefiere al raw]
    ├── config.yaml                           [opcional; parámetros de este video]
    ├── tracks/
    │   └── <sample_id>.txt                   [requerido para esa muestra]
    └── pseudo_gt/                            [opcional; anotaciones de referencia]
```

`<video_id>` debe coincidir en `raw/` y `blasts/`. El catálogo acepta un video compatible por carpeta. Si hay un clip en `blasts/<video_id>/preprocessed/`, se elige ese; de lo contrario, se elige el video de `raw/<video_id>/`. Si hay varios candidatos en la carpeta elegida, el comando informa la ambigüedad y se puede usar una ruta explícita con `--video`.

El archivo `<sample_id>.txt` usa MOTChallenge: una detección por fila y, como mínimo, seis columnas separadas por comas: `frame, track_id, bb_left, bb_top, bb_width, bb_height`. Las siguientes columnas opcionales son confianza y valores auxiliares. Los IDs de cuadro deben referirse al clip seleccionado. Las cajas están en píxeles de ese clip.

`config.yaml` es opcional. Si falta, BLAST-MOT usa su configuración calibrada incluida en el paquete. `pseudo_gt/` es opcional: contiene anotaciones de referencia para los scripts que las aceptan; no se requiere para la evaluación sin *ground truth*. `proxy_1080.mp4` puede usarse solo como video de reproducción en el visor y se pasa explícitamente con `--proxy`.

### Añadir recursos

1. Escoge un ID breve y estable para el video, por ejemplo `demo` o `video_001`.
2. Crea `raw/<video_id>/` y copia ahí el clip original compatible, salvo que solo se vaya a evaluar un clip preprocesado.
3. Crea `blasts/<video_id>/tracks/` y copia cada salida del tracker como `<sample_id>.txt` en MOTChallenge.
4. Si la salida se generó con un clip procesado, copia ese clip a `blasts/<video_id>/preprocessed/`; el catálogo lo seleccionará primero. Asegura que dimensiones, recorte y cuadros de las cajas correspondan a ese clip.
5. Agrega `config.yaml` si ese video requiere calibración propia. Mantén las rutas relativas o los valores numéricos; no guardes rutas locales del computador.
6. Coloca anotaciones de referencia en `pseudo_gt/` solo si el flujo utilizado las admite. No las mezcles con las muestras del tracker.

Lista y ejecuta los recursos seleccionados con:

```bash
blast-mot resources videos --data-dir datos
blast-mot resources samples --data-dir datos --video-id <video_id>
python herramientas/audit_tool/scripts/build_run.py \
  --data-dir datos --video-id <video_id> --sample-id <sample_id> \
  --run-id <nombre_corrida>
```

La interfaz web también permite elegir video y muestra, configurar la longitud mínima, desfase y semilla, y ejecutar la corrida. En la API programática, usa `ResourceCatalog.resolve_video`, `resolve_sample` o `load_tracks`. Consulta [CLI](../guias/cli.md), [interfaz web](../guias/interfaz_web.md) e [integración Python](../guias/integracion_python.md).

El ejemplo redistribuible está bajo `ejemplos/demo/datos/` y utiliza la misma estructura. Se generó con datos sintéticos; no representa un resultado experimental.


Los conjuntos de investigación, si se usan, deben documentar por separado su procedencia,
licencia y configuración. No se distribuyen con este repositorio.
