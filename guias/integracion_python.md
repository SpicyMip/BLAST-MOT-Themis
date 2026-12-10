# Integrar BLAST-MOT desde Python

El paquete puede integrarse en otro programa sin iniciar el CLI ni el navegador. La integración recibe trayectorias ya generadas por un tracker; BLAST-MOT no ejecuta ni sustituye al tracker.

## Instalar e importar

Desde el repositorio, instala el paquete y sus dependencias:

```bash
python -m pip install -e ".[audit]"
```

Importa la API pública:

```python
import blast_mot as bm
from blast_mot.resources import ResourceCatalog
```

## Elegir recursos y evaluar

`ResourceCatalog` busca clips y salidas MOT en el árbol de datos. Esta evaluación corta de la demo desactiva la prueba metamórfica ideal, que no necesita el video:

```python
from pathlib import Path

import blast_mot as bm
from blast_mot.resources import ResourceCatalog

catalog = ResourceCatalog(Path("ejemplos/demo/datos"))
video = catalog.resolve_video("demo")
tracks = catalog.load_tracks("demo", "demo", min_track_length=5)
config = catalog.config_path("demo")

report = bm.BLASTMOT(config=config).evaluate(tracks, run_mt_ideal=False)
print(video.path)
print(report.summary())
```

`resolve_video` devuelve `VideoResource(video_id, path, kind)`. `resolve_sample` devuelve `SampleResource(sample_id, path)`. `load_tracks` devuelve un `TrackDict` (`dict[int, list[Detection]]`) ordenado por cuadro, y filtra las trayectorias por `min_track_length`. Una muestra inválida, vacía o inexistente produce un `ValueError` o `FileNotFoundError` con el recurso señalado.

Para cargar desde una ubicación arbitraria, usa `TrajectoryParser` directamente:

```python
tracks = bm.TrajectoryParser.load("salidas/tracker.txt", min_track_length=5)
report = bm.BLASTMOT(config="config.yaml").evaluate(tracks, run_mt_ideal=False)
```

`TrajectoryParser.from_dataframe(df, min_track_length=1)` acepta las columnas MOT (`frame`, `track_id`, `bb_left`, `bb_top`, `bb_width`, `bb_height`) y devuelve el mismo tipo `TrackDict`. `BLASTMOT.evaluate` acepta ese diccionario o un DataFrame y devuelve un `BLASTReport` con `sqe_result`, `nis_result`, `mt_report`, `benchmark_report`, `mcf_score`, `summary_text` y `summary()`.

La clase `BLASTMOT` ejecuta los módulos M1, M2 y los cinco estimadores no supervisados; `run_mt_ideal=True` es el valor predeterminado para evaluar M3 sin volver a ejecutar un tracker sobre versiones transformadas del video. Para el flujo de auditoría del visor, consulta la sección siguiente.

`mcf_score` combina SQE, `phys_score` y `rob_score` mediante los pesos de `composer.weights` (0.40, 0.35 y 0.25 por defecto). Los resultados por módulo siguen disponibles por separado en el informe.

## Contrato de un tracker externo

Un tracker puede ser de cualquier lenguaje o framework. El contrato de `TrackerAdapter` pide:

1. `initialize(config: dict) -> None`: preparar el tracker con su configuración propia.
2. `run(video_path: str) -> str`: ejecutar el tracker y devolver la ruta de un archivo de salida existente.
3. Escribir una fila por detección en MOTChallenge, con al menos seis columnas numéricas separadas por comas:
   `frame, track_id, bb_left, bb_top, bb_width, bb_height, confidence, -1, -1, -1`.
4. Usar coordenadas de píxel del video evaluado y mantener consistentes el recorte, la resolución, la frecuencia y la numeración de cuadros. MOTChallenge suele numerar los cuadros desde 1; el visor permite registrar un `frame_offset` si hace falta alinear el video.

Ejemplo de adaptador para un ejecutable externo (cambia el comando y sus opciones por los de tu tracker):

```python
from pathlib import Path
import subprocess

from blast_mot import TrackerAdapter


class ExternalTracker(TrackerAdapter):
    def initialize(self, config: dict) -> None:
        self.executable = config["executable"]
        self.output_dir = Path(config.get("output_dir", "tracker_output"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self, video_path: str) -> str:
        output = self.output_dir / f"{Path(video_path).stem}.txt"
        subprocess.run(
            [self.executable, "--video", video_path, "--output", str(output)],
            check=True,
        )
        if not output.is_file():
            raise FileNotFoundError(f"El tracker no creó {output}")
        return str(output)
```

El adaptador no interpreta ni cambia la salida científica del tracker. Después de ejecutar `path = adapter.run(str(video.path))`, carga el archivo con `TrajectoryParser.load(path)` y pásalo a `BLASTMOT.evaluate`. Los errores del ejecutable se propagan como `subprocess.CalledProcessError`; un archivo ausente se reporta como `FileNotFoundError`.

## Crear una corrida de auditoría y exportar Excel

Para obtener un paquete con video, metadatos, M1/M2 y etiquetas de revisión, usa la misma función que el CLI y la interfaz:

```python
from pathlib import Path

from blast_mot.resources import ResourceCatalog
from herramientas.audit_tool.scripts.build_run import build_run

catalog = ResourceCatalog("ejemplos/demo/datos")
video = catalog.resolve_video("demo")
sample = catalog.resolve_sample("demo", "demo")
run_path = build_run(
    video_path=video.path,
    tracks_path=sample.path,
    config_path=catalog.config_path("demo"),
    run_id="demo-programatico",
    output_dir=Path("resultados/corridas"),
    frame_offset=1,
    min_track_length=5,
    video_id="demo",
    sample_id="demo",
    algorithm_name="demo sintético",
    seed=7,
    path_base=catalog.data_dir,
)
print(run_path)
```

Para exportar por código con la misma lógica que usa el servidor, agrega la carpeta del visor al import path y usa `AuditStore.export`:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("herramientas/audit_tool").resolve()))
from backend.store import AuditStore

store = AuditStore(Path("resultados/corridas"))
content, media_type, filename = store.export("demo-programatico", "xlsx")
Path(filename).write_bytes(content)
print(media_type, filename)
```

`content` son los bytes del `.xlsx`; `media_type` es el tipo MIME y `filename` el nombre recomendado. `store.export` también acepta `json` y `csv`. Instala el extra `audit` para tener openpyxl.

Las corridas seleccionadas desde el catálogo guardan las rutas relativas a su raíz de datos. Cada corrida registra en `source_hashes` las huellas SHA-256 del video, la muestra MOT y la configuración. El libro las copia a `Metadatos` para poder comprobar que dos ejecuciones usaron los mismos archivos; en una corrida ciega se ocultan en el Excel.

## Reproducibilidad y límites

- Conserva el YAML de configuración usado, el ID y el hash del video y la salida MOT junto con el resultado de investigación.
- `--seed` fija el generador global de NumPy usado por los estimadores que lo necesitan y queda registrada en el bundle. Los métodos que usan un estado aleatorio propio mantienen el estado definido por su configuración.
- El valor de `frame_offset` alinea la capa del visor; no cambia cuadros, detecciones ni el cálculo de las métricas.
- No existe una salida JSON genérica del objeto `BLASTReport` en la API pública. Para una corrida con video y libro de auditoría usa `build_run` y `AuditStore.export`.
- Las métricas y definiciones científicas están en el código de los módulos y en las guías metodológicas enlazadas desde el [README](../README.md#documentación). No cambies umbrales o fórmulas sin registrar esa decisión en el protocolo del experimento.
