# BLAST-MOT-Themis v0.1.2

Actualización de distribución de BLAST-MOT v0.1.1. El repositorio y la release son
públicos; no se requiere una invitación para consultar el código ni descargar los
artefactos.

## Incluye

- Código fuente, documentación, configuraciones de ejemplo y CLI, API e interfaz web.
- Demo sintética con video, trayectorias MOT y Excel de ejemplo.
- Wheel y sdist del paquete `blast-mot`; ambos incluyen la tabla NIS que M2 carga por
  defecto.
- Archivo `uv.lock` para instalaciones reproducibles y sumas SHA-256 para verificar
  los artefactos.

La release no incluye la memoria de título, presentaciones, logos, datos de investigación
ni una implementación de tracker. La salida MOTChallenge puede provenir del tracker que
el revisor elija.

## Instalación rápida

```bash
python -m pip install uv
uv sync --locked --extra audit
source .venv/bin/activate
blast-mot resources videos --data-dir ejemplos/demo/datos
```

Para ejecutar la evaluación de demostración y abrir la interfaz web, sigue el
[README](README.md) y las guías en `guias/`.

## Alcance científico

Esta versión no modifica métricas, fórmulas, umbrales ni criterios de evaluación. La demo
verifica el flujo de software y no constituye un resultado científico.
