# BLAST-MOT

**Ballistic & Latent Analysis for Self-evaluating Trackers in Multi-Object Tracking**

BLAST-MOT evalúa trayectorias MOT de fragmentos de roca (*flyrock*) en videos de
tronaduras mineras. Recibe la salida de un tracker, la contrasta con criterios
estadísticos, físicos y metamórficos, y genera resultados por trayectoria. **No
incluye ni ejecuta un tracker**: puedes usar la salida de tu propio algoritmo.

## Objetivo y alcance

El proyecto investiga cómo evaluar seguimiento de objetos cuando crear *ground truth*
manual es costoso. BLAST-MOT ofrece tres módulos de análisis y estimadores no
supervisados; sus salidas son evidencia complementaria y no sustituyen una evaluación
supervisada cuando hay *ground truth* fiable.

El repositorio de código no incluye la memoria de título, presentaciones, videos de
investigación ni implementaciones de trackers. La demo sintética solo verifica el flujo
de software; sus resultados no son evidencia experimental.

## Características

- Carga trayectorias MOTChallenge desde archivos `.txt` o `pandas.DataFrame`.
- Selección de videos y muestras mediante IDs desde Python, la preparación de corridas
  y la interfaz web.
- Módulos M1 (SQE), M2 (NIS balístico) y M3 (pruebas metamórficas), además de
  estimadores de matrices de confusión sin *ground truth*.
- Interfaz web local para revisar trayectorias y registrar etiquetas humanas aparte
  de los veredictos automáticos.
- Exportación Excel con hojas de resultados, resumen, metadatos, leyenda y diccionario
  de datos.
- Ejemplo sintético, configuración versionada y dependencias bloqueadas.

## Arquitectura

```
BLAST-MOT-Themis/
├── src/blast_mot/            # API, modelos, módulos científicos y CLI de recursos
├── herramientas/audit_tool/  # interfaz web, API y preparación de corridas
├── guias/                    # instalación, CLI, web, integración y referencia API
├── datos/                    # convenciones para recursos locales; no contiene datos privados
├── ejemplos/demo/            # video y trayectorias sintéticas, configuración y Excel
├── scripts/                  # utilidades de análisis y auditoría del proyecto
├── tests/                    # pruebas unitarias y de integración
├── pyproject.toml            # metadatos y dependencias del paquete
└── uv.lock                   # versiones bloqueadas para instalaciones reproducibles
```

La estructura de datos, archivos obligatorios y pasos para añadir recursos están en
[`datos/README.md`](datos/README.md). Las evaluaciones usan el video y la muestra MOT
con el mismo `video_id`; las anotaciones opcionales se guardan por separado.

## Requisitos

- Python 3.10 o posterior.
- `uv` recomendado; `pip` también está documentado.
- FFmpeg/FFprobe para validar y reproducir videos en la interfaz web.
- 4 GB de RAM disponibles para la demo sintética; videos grandes y análisis 3D pueden
  requerir más.

La verificación de esta versión se realizó en Linux con Python 3.10 y 3.12. Windows y
macOS no se han verificado. El código Python del paquete no depende de una ruta local
fija; el lanzador `run.sh` está destinado a sistemas tipo Unix.

## Instalación

Desde una descarga del código fuente o un clon del repositorio:

```bash
python -m pip install uv
uv sync --locked --extra audit
source .venv/bin/activate
python -c "import blast_mot; print(blast_mot.__version__)"
```

Consulta la [guía de instalación](guias/instalacion.md) para dependencias del sistema,
instalación con `pip` y solución de problemas. Para ejecutar las pruebas, instala
además el extra `dev`.

## Inicio rápido

Lista los recursos de la demo:

```bash
blast-mot resources videos --data-dir ejemplos/demo/datos
blast-mot resources samples --data-dir ejemplos/demo/datos --video-id demo
```

Prepara una evaluación para el video y muestra `demo` y abre la interfaz:

```bash
python herramientas/audit_tool/scripts/build_run.py \
  --data-dir ejemplos/demo/datos --video-id demo --sample-id demo \
  --algorithm "demo sintético" --frame-offset 1 --seed 7 --run-id demo-seed-7
BLAST_MOT_DATA_DIR=ejemplos/demo/datos ./herramientas/audit_tool/run.sh
```

Abre <http://127.0.0.1:8000>, selecciona la corrida y exporta desde **Exportar →
Excel (.xlsx)**. También puedes crear corridas desde **Nueva evaluación**. La
[documentación del CLI](guias/cli.md) describe los argumentos y errores comunes.

Para cargar una muestra directamente desde Python:

```python
import blast_mot as bm

tracks = bm.TrajectoryParser.load(
    "datos/blasts/MI_VIDEO/tracks/MI_MUESTRA.txt",
    min_track_length=5,
)
report = bm.BLASTMOT().evaluate(tracks)
print(report.summary())
```

Tu tracker debe producir MOTChallenge: una fila por detección con
`frame, id, bb_left, bb_top, bb_width, bb_height, conf, -1, -1, -1`. También puedes
pasar un `DataFrame` compatible. BLAST-MOT no requiere modificar el tracker. La
[guía de integración Python](guias/integracion_python.md) explica el contrato, tipos,
errores y exportación programática.

## Resultados Excel

El libro exportado contiene `Trayectorias`, `Resumen`, `Metadatos`, `Leyenda` y
`Diccionario de datos`. Los colores siguen las categorías calculadas por el evaluador;
los veredictos también aparecen como texto. Los valores numéricos se conservan.
Consulta la [guía de la interfaz](guias/interfaz_web.md) para exportarlo desde el
navegador.

## Límites y datos

Los videos, muestras y anotaciones de investigación se incorporan localmente según
[`datos/README.md`](datos/README.md); no se distribuyen con esta release. La demo
sintética permite verificar instalación, selección de recursos, ejecución y Excel sin
datos privados. Los resultados dependen de los archivos de entrada y de la
configuración registrada con cada corrida.

## Documentación

- [Instalación](guias/instalacion.md)
- [CLI y selección de recursos](guias/cli.md)
- [Interfaz web](guias/interfaz_web.md)
- [Integración desde Python](guias/integracion_python.md)
- [Estructura de videos y muestras](datos/README.md)
- [Referencia API en español](guias/api_reference_es.md) · [English API reference](guias/api_reference_en.md)
- [Configuración](guias/configuration_guide.md)
- [Estimadores estadísticos](guias/statistical_confusion_matrix.md)
- [Relaciones metamórficas](guias/mr_catalog.md)
- [Scripts auxiliares](scripts/README.md)
- [CHANGELOG](CHANGELOG.md) · [notas de `v0.1.0`](RELEASE_NOTES_v0.1.0.md)

## Citación y releases

Usa la referencia incluida en [`CITATION.cff`](CITATION.cff), que identifica el
software y la versión. Este proyecto no tiene DOI ni artículo de software revisado por
pares. La release se publicará en la sección [GitHub Releases](https://github.com/SpicyMip/BLAST-MOT-Themis/releases)
del repositorio privado; para clonarla o descargarla, el revisor necesita permiso de
lectura.
