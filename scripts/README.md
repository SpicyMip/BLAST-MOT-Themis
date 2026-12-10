# Scripts auxiliares

El evaluador principal es el paquete `blast_mot`; los scripts de esta carpeta son
herramientas opcionales para trabajar con entradas MOT ya generadas. No ejecutan ni
incluyen un tracker.

| Script | Uso |
|---|---|
| `audit/audit_with_m2.py` | Ejecuta el análisis M2 sobre una muestra MOT. |
| `audit/audit_truncation_fn.py` | Analiza posibles falsos negativos por truncamiento con la configuración indicada. |
| `analysis/validate_against_pseudo_gt.py` | Compara trayectorias con pseudo *ground truth*. |
| `analysis/score_no_gt_verification.py` | Resume etiquetas de auditoría y calcula estadísticas de verificación. |
| `georef/build_georef.py` | Calcula la geometría georreferenciada a partir de telemetría y configuración. |

Los scripts que dependen de videos, DEM o anotaciones específicas no incluyen esos
datos. Para la instalación, selección de recursos y evaluación de demostración, sigue
el [README principal](../README.md) y las guías.
