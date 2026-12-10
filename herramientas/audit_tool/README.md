# BLAST-MOT Audit Tool

Interfaz local para cargar una muestra MOT, reproducir el video, revisar trayectorias,
guardar etiquetas humanas y exportar los resultados del evaluador.

## Requisitos

- Python 3.10 o posterior.
- Dependencias del extra `audit` de `pyproject.toml`.
- FFmpeg y FFprobe para servir y validar videos.

Desde la raíz del repositorio, instala el proyecto y ejecuta la demo:

```bash
uv sync --locked --extra audit
BLAST_MOT_DATA_DIR=ejemplos/demo/datos ./herramientas/audit_tool/run.sh
```

Abre <http://127.0.0.1:8000>. Para crear una corrida antes de abrir el visor:

```bash
python herramientas/audit_tool/scripts/build_run.py \
  --data-dir ejemplos/demo/datos --video-id demo --sample-id demo \
  --algorithm "demo sintético" --frame-offset 1 --seed 7 --run-id demo-seed-7
```

Los videos y muestras deben seguir la estructura de [`datos/README.md`](../../datos/README.md).
El visor permite seleccionar recursos, ejecutar una evaluación, inspeccionar las
trayectorias y exportar un libro Excel. Consulta la [guía de la interfaz](../../guias/interfaz_web.md)
para los controles y la [guía de instalación](../../guias/instalacion.md) para la
configuración completa.
