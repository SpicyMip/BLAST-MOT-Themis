# Interfaz web de auditoría

La interfaz local permite elegir un video y una muestra MOT, ejecutar la evaluación, inspeccionar trayectorias cuadro a cuadro, guardar etiquetas humanas y descargar resultados.

## Iniciar

Desde la raíz del repositorio:

```bash
./herramientas/audit_tool/run.sh
```

La primera ejecución crea un entorno virtual aislado e instala BLAST-MOT y el extra `audit`. El servidor queda disponible en <http://127.0.0.1:8000> y solo escucha en la máquina local.

Opciones de entorno:

```bash
PORT=8010 ./herramientas/audit_tool/run.sh
BLAST_MOT_DATA_DIR=/ruta/a/mis-datos ./herramientas/audit_tool/run.sh
AUDIT_RUNS_DIR=/ruta/a/mis-corridas ./herramientas/audit_tool/run.sh
```

`AUDIT_RUNS_DIR` debe existir. Si no se define, las nuevas corridas y las etiquetas se guardan en `resultados/corridas/` dentro del repositorio.

Para abrir una corrida creada desde el CLI con `--data-dir`, inicia el visor con `BLAST_MOT_DATA_DIR` apuntando a esa misma raíz. Las rutas del catálogo se guardan relativas a ella para que `run.json` no dependa de una ruta local absoluta.

## Ejecutar una evaluación

1. Abre **Nueva evaluación**.
2. Elige un video. El selector muestra el ID, el origen del archivo y el nombre del clip.
3. Elige una muestra MOT del mismo ID de video.
4. Si corresponde, indica el nombre del algoritmo, el mínimo de detecciones, una semilla y el desfase entre los cuadros MOT y el video.
5. Deja activados los cinco estimadores para la corrida completa o desactívalos para omitir su segunda pasada.
6. Pulsa **Ejecutar**. El estado informa si la corrida está en cola, en curso, terminó o encontró un error.

Se usa `blasts/<video_id>/config.yaml` si está presente; en caso contrario, el YAML calibrado incluido en el paquete. El proceso corre en segundo plano y no bloquea la interfaz. Solo se ejecuta una evaluación a la vez desde este servidor.

La validación exige que el video y la muestra existan y que la muestra MOT tenga al menos el mínimo de detecciones seleccionado. Si una muestra no aparece, sigue la estructura de [`datos/README.md`](../datos/README.md). Para ejecutar el mismo flujo desde una terminal, consulta la [guía del CLI](cli.md).

## Revisar una corrida

El selector **Video y muestra** muestra las corridas compiladas con su ID de video, muestra, algoritmo y número de trayectorias. También puede usarse para abrir una corrida anterior.

- El video aparece en el panel principal y las cajas corresponden a la trayectoria seleccionada.
- La lista lateral se puede filtrar por clase M2, etiqueta humana, número de cuadro y presencia en el cuadro actual.
- La revisión guarda etiquetas, notas y etiquetas libres localmente junto a `run.json`.
- Los filtros, colores y atajos se pueden consultar en **Atajos** y **Vista**.
- Las corridas ciegas ocultan los veredictos del evaluador durante la revisión.

Si el video y las cajas no coinciden, revisa que se usó la misma resolución y el mismo recorte que generaron la salida MOT. Ajusta el desfase solo cuando cambie el origen de numeración de los cuadros; el desfase no corrige una resolución o geometría distintas.

## Exportar resultados

Pulsa **Exportar → Excel (.xlsx)** para descargar el libro de revisión. Incluye `Trayectorias`, `Resumen`, `Metadatos`, `Leyenda` y `Diccionario de datos`. Las filas mantienen el veredicto escrito además del color de relleno. Las etiquetas humanas quedan separadas de los veredictos de M1 y M2; en modo ciego se ocultan columnas del modelo.

CSV y JSON también están disponibles para análisis posterior. El Excel necesita `openpyxl`, que instala el extra `audit` y el lanzador.

## Errores frecuentes

| Mensaje | Qué revisar |
|---|---|
| No hay videos compatibles | Añade un video a `raw/<id>/` o `blasts/<id>/preprocessed/`. Las extensiones compatibles son mp4, m4v, mov, avi, mkv y webm. |
| No hay muestras MOT | Añade un `.txt` separado por comas a `blasts/<id>/tracks/`. |
| Muestra no MOT válida | Revisa que cada fila incluya `frame, id, bb_left, bb_top, bb_width, bb_height` y valores numéricos. |
| No contiene trayectorias con al menos N detecciones | Reduce el mínimo solo si ese cambio corresponde al protocolo de evaluación. |
| `ffprobe` no encontró una pista de video | Instala FFmpeg, verifica el archivo y vuelve a intentarlo. |
| Ya hay una evaluación en ejecución | Espera a que finalice antes de enviar otra. |
| 501 al exportar Excel | Reinstala el entorno del visor con `./herramientas/audit_tool/run.sh` para instalar `openpyxl`. |

Para modificar la configuración, agrega el archivo YAML a `blasts/<id>/config.yaml` antes de ejecutar. Los campos de cámara, umbrales y filtros se detallan en la [guía de configuración](configuration_guide.md).
