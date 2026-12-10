# Instalación de BLAST-MOT

## Requisitos

- Python 3.10 o posterior. Python 3.12 es la versión usada para verificar esta guía.
- Git, si se instala desde el repositorio.
- FFmpeg, incluido `ffprobe`, para validar videos, generar la demo y usar el visor web.
- 4 GB de RAM disponibles como punto de partida para las corridas pequeñas. Los videos de alta resolución, los estimadores opcionales y los modelos 3D pueden requerir más memoria.
- Un navegador moderno para el visor web.

Esta versión se verificó en Linux. macOS y Windows no se probaron; el código Python puede instalarse allí si sus dependencias son compatibles, pero no se garantiza el lanzador `run.sh` fuera de sistemas tipo Unix.

## Instalar desde el código fuente

Clona el repositorio y entra a su raíz:

```bash
git clone https://github.com/SpicyMip/BLAST-MOT-Themis.git
cd BLAST-MOT-Themis
```

El repositorio es privado. La persona revisora necesita permiso de lectura de GitHub para clonarlo y descargar sus releases. Si no tiene permiso, el propietario debe concederlo desde GitHub; la visibilidad del repositorio no cambia con estos comandos.

### Opción reproducible con `uv`

Instala `uv` si no está disponible y crea el entorno según `uv.lock`:

```bash
python -m pip install uv
uv sync --locked --extra audit
source .venv/bin/activate       # Linux o macOS
```

Para instalar también las dependencias de desarrollo y ejecutar las pruebas:

```bash
uv sync --locked --extra audit --extra dev
```

En PowerShell, activa el entorno con:

```powershell
.venv\Scripts\Activate.ps1
```

### Opción con `pip`

```bash
python -m venv .venv
source .venv/bin/activate       # Linux o macOS
python -m pip install --upgrade pip
python -m pip install -r herramientas/audit_tool/requirements.txt
python -m pip install -e . --no-deps
```

En Windows, activa con `.venv\Scripts\Activate.ps1`. `requirements.txt` contiene las versiones transitivas fijadas para el núcleo y la interfaz de auditoría. Para ejecutar las pruebas, crea el entorno de desarrollo con `uv sync --locked --extra audit --extra dev`.

## Dependencias del sistema

FFmpeg se instala con el gestor del sistema y no forma parte de los paquetes Python:

```bash
sudo apt install ffmpeg             # Debian o Ubuntu
brew install ffmpeg                 # macOS con Homebrew
```

En Windows se debe instalar una distribución de FFmpeg y agregar `ffmpeg` y `ffprobe` al `PATH`. Comprueba ambos programas:

```bash
ffmpeg -version
ffprobe -version
```

La evaluación programática de trayectorias MOT no requiere FFmpeg. Sí lo requiere la preparación de corridas con video, el visor y el generador de la demostración.

## Verificar la instalación

Desde la raíz del repositorio y con el entorno activado:

```bash
python -c "import blast_mot; print(blast_mot.__version__)"
blast-mot resources videos
```

La segunda orden puede informar que todavía no hay videos. Comprueba que el paquete y su configuración estén instalados:

```bash
python -c "from blast_mot import DEFAULT_CONFIG_PATH; print(DEFAULT_CONFIG_PATH, DEFAULT_CONFIG_PATH.is_file())"
```

Para comprobar el recorrido completo, sigue [la guía de la demo](cli.md#demo-de-extremo-a-extremo).

## Instalar desde una release

Descarga el archivo fuente de GitHub Releases, descomprímelo y ejecuta desde la carpeta extraída los mismos pasos de instalación anteriores. El paquete de código fuente incluye documentación, código, dependencias declaradas y la demostración sintética. No incluye videos ni muestras de investigación privadas.

Si se descargó un wheel `.whl`, instala primero el wheel y las dependencias de la release dentro de un entorno virtual. La instalación del wheel no incorpora las guías, scripts del visor ni los datos de demostración; para el conjunto completo usa el archivo fuente.

## Problemas frecuentes

| Mensaje o síntoma | Solución |
|---|---|
| `blast-mot: command not found` | Activa el entorno virtual o ejecuta `python -m blast_mot`. |
| `No module named blast_mot` | Desde la raíz, instala el proyecto con `python -m pip install -e ".[audit]"`. |
| `No se encontró ffprobe` | Instala FFmpeg y comprueba que `ffprobe` esté en `PATH`. |
| `No hay videos compatibles` | Revisa la estructura descrita en [`datos/README.md`](../datos/README.md) y usa `--data-dir` si los datos están en otra carpeta. |
| `No se encontró la muestra` | Confirma que el archivo MOT esté en `blasts/<video_id>/tracks/` y termina en `.txt`. |
| `La muestra no contiene trayectorias...` | Revisa el formato y el argumento `--min-track-length`; no se eliminan filas del archivo original. |
| El video no coincide con las cajas | Comprueba que video y muestra usan el mismo recorte, resolución y coordenadas. Ajusta `--frame-offset` si solo difiere el origen de cuadros. |
| La página no abre en el puerto 8000 | Define otro puerto, por ejemplo `PORT=8010 ./herramientas/audit_tool/run.sh`. |
| La interfaz no encuentra los datos | Define `BLAST_MOT_DATA_DIR=/ruta/al/datos` antes de iniciar el servidor. |

## Componentes opcionales

- `georef` y `dem` instalan Rasterio y, en el caso de `georef`, PyProj para flujos que usan DEM y georreferenciación.
- Los trackers externos no forman parte de las dependencias de BLAST-MOT. Cada tracker puede requerir modelos, aceleradores o paquetes propios.
