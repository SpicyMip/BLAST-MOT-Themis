# Demo sintética

Esta carpeta contiene un video generado artificialmente, una muestra MOT, una
configuración y una tabla de referencia sintética. No contiene grabaciones de faena ni
resultados reales. La tabla `pseudo_gt/synthetic_truth.csv` es informativa; la corrida
predeterminada no la usa como entrada ni como criterio de evaluación.

La muestra se puede regenerar con Python, las dependencias del paquete y FFmpeg:

```bash
python herramientas/audit_tool/scripts/make_demo.py \
  --catalog --seed 7 --out ejemplos/demo/datos
```

La estructura generada es:

```text
datos/
├── raw/demo/demo.mp4
└── blasts/demo/
    ├── config.yaml
    ├── tracks/demo.txt
    └── pseudo_gt/synthetic_truth.csv
```

Desde la raíz del repositorio, lista y evalúa la muestra:

```bash
blast-mot resources videos --data-dir ejemplos/demo/datos
blast-mot resources samples --data-dir ejemplos/demo/datos --video-id demo
python herramientas/audit_tool/scripts/build_run.py \
  --data-dir ejemplos/demo/datos --video-id demo --sample-id demo \
  --algorithm "demo sintético" --frame-offset 1 --seed 7 --run-id demo
```

La corrida aparece en `resultados/corridas/demo/`. Abre el visor con
`BLAST_MOT_DATA_DIR=ejemplos/demo/datos ./herramientas/audit_tool/run.sh`, selecciona la corrida **demo** y usa **Exportar →
Excel (.xlsx)**. El archivo `ejemplo_auditoria.xlsx`, incluido junto a esta guía, es
una muestra del formato de exportación; no contiene etiquetas humanas.

La demo solo comprueba instalación, selección de recursos, ejecución y exportación. No
debe usarse como validación científica del evaluador.
