# BLAST-MOT-Themis v0.1.1

Primera release del código del evaluador BLAST-MOT, preparada para inspección e
integración independiente.

## Incluye

- Código del paquete `blast_mot`, su API y el comando para listar recursos.
- Interfaz web local para seleccionar video/muestra, ejecutar una evaluación y exportar
  los resultados.
- Catálogo de recursos y configuración de ejemplo.
- Demo sintética con video, trayectoria MOT, pseudo ground truth y libro Excel.
- Guías de instalación, CLI, interfaz web, API e integración con un tracker externo.
- Pruebas automatizadas y dependencias fijadas en `uv.lock`.
- El wheel distribuye la tabla de calibración NIS que M2 carga por defecto.

## Integrar un tracker

La release no incluye un algoritmo de tracking. El evaluador acepta trayectorias
MOTChallenge producidas por un tracker externo, o un `DataFrame` con las mismas
columnas. El tracker puede estar escrito en cualquier lenguaje; solo necesita entregar
la salida en el formato documentado.

## Instalación rápida

```bash
python -m pip install uv
uv sync --locked --extra audit
source .venv/bin/activate
blast-mot resources videos --data-dir ejemplos/demo/datos
```

Para ejecutar la demo completa, sigue [README.md](README.md) y las guías en `guias/`.

## Distribución

El código fuente y los artefactos de la release se alojan en el repositorio privado
[BLAST-MOT-Themis](https://github.com/SpicyMip/BLAST-MOT-Themis). La persona revisora
necesita permiso de lectura para acceder. La release no contiene la memoria de título,
presentaciones, logos, videos de investigación ni código de tracker.

## Alcance científico

Esta release no modifica métricas, fórmulas, umbrales ni criterios de evaluación. La
demo verifica el flujo de software y no constituye un resultado científico.
