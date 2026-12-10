"""
export_xlsx.py
--------------
Excel export of an audited run: one row per trajectory, coloured by the verdict of
the modules, plus a summary sheet.

The module depends only on openpyxl and takes plain dictionaries, so it can be
tested without the web server.

The colour is never the only signal: every row also carries the verdict as text
(``Buena``, ``Dudosa``, ``Mala``, ``Sin evaluar``), so the sheet still reads in
greyscale and with a screen reader.
"""

from __future__ import annotations

import io
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

GOOD, DOUBT, BAD, NONE = "Buena", "Dudosa", "Mala", "Sin evaluar"
VERDICTS = (GOOD, DOUBT, BAD, NONE)

# (fill, text) per verdict. Every text colour keeps at least 4.5:1 against its fill.
PALETTE = {
    GOOD: ("C6EFCE", "006100"),
    DOUBT: ("FFEB9C", "6B4200"),
    BAD: ("FFC7CE", "9C0006"),
    NONE: ("E7E6E6", "404040"),
}
HEADER_FILL, HEADER_TEXT = "1F2937", "FFFFFF"

M2_LEVEL = {
    "valid": GOOD, "ambiguous": DOUBT, "noise": BAD, "static": BAD, "unscored": NONE,
}
M2_TEXT = {
    "valid": GOOD, "ambiguous": DOUBT, "noise": BAD, "static": "Mala (estática)",
    "unscored": NONE,
}
M1_LEVEL = {"valid": GOOD, "false_alarm": BAD, "id_switch": BAD}
M1_TEXT = {"valid": GOOD, "false_alarm": "Falsa alarma", "id_switch": "Cambio de identidad"}
HUMAN_TEXT = {"correct": "Correcta", "incorrect": "Incorrecta", "unlabeled": "Sin etiquetar"}
HUMAN_LEVEL = {"correct": GOOD, "incorrect": BAD, "unlabeled": NONE}


def combine(m1: Optional[str], m2: Optional[str]) -> str:
    """
    One verdict from M1 and M2.

    ``Buena`` when every module that judged the track calls it good, ``Mala``
    when every one calls it bad, ``Dudosa`` when they disagree or M2 is unsure,
    and ``Sin evaluar`` when no module judged it.
    """
    levels = [level for level in (m1, m2) if level is not None and level != NONE]
    if not levels:
        return NONE
    if all(level == GOOD for level in levels):
        return GOOD
    if all(level == BAD for level in levels):
        return BAD
    return DOUBT


def agreement_with_m2(human: str, m2_class: str) -> str:
    """Whether the human verdict agrees with M2; empty when M2 made no commitment."""
    if human == "unlabeled" or m2_class in ("ambiguous", "unscored"):
        return ""
    model_says_flyrock = m2_class == "valid"
    return "Acuerdo" if model_says_flyrock == (human == "correct") else "Desacuerdo"


def _fill(verdict: str) -> PatternFill:
    return PatternFill(fill_type="solid", start_color=PALETTE[verdict][0], end_color=PALETTE[verdict][0])


def _font(verdict: str, bold: bool = False) -> Font:
    return Font(color=PALETTE[verdict][1], bold=bold)


def _row(track: dict[str, Any], label: Optional[dict[str, Any]], blind: bool) -> dict[str, Any]:
    """Flatten one track and its human label into the export columns."""
    human = (label or {}).get("label", "unlabeled")
    metrics = track.get("metrics") or {}
    m1 = track.get("m1")
    m2_class = track.get("classification", "unscored")
    m2_level = None if blind else M2_LEVEL.get(m2_class, NONE)
    m1_level = M1_LEVEL.get(m1["verdict"]) if m1 else None
    verdict = HUMAN_LEVEL[human] if blind else combine(m1_level, m2_level)
    return {
        "verdict": verdict,
        "id": track["track_id"],
        "m1_text": M1_TEXT.get(m1["verdict"], m1["verdict"]) if m1 else "",
        "m1_level": m1_level,
        "m2_text": "" if blind else M2_TEXT.get(m2_class, m2_class),
        "m2_level": m2_level,
        "phys_score": track.get("phys_score"),
        "violation_rate": metrics.get("violation_rate"),
        "mean_nis": metrics.get("mean_nis"),
        "beta": metrics.get("estimated_beta"),
        "speed": metrics.get("initial_speed_m_s"),
        "sigma": m1["sigma"] if m1 else None,
        "delta_mu": m1["delta_mu"] if m1 else None,
        "n_frames": track["n_frames"],
        "first": track["first_frame"],
        "last": track["last_frame"],
        "human": HUMAN_TEXT.get(human, human),
        "agreement": "" if blind else agreement_with_m2(human, m2_class),
        "tags": "; ".join((label or {}).get("tags", [])),
        "notes": (label or {}).get("notes", ""),
        "m2_detail": metrics.get("detail", ""),
        "m1_detail": m1["detail"] if m1 else "",
    }


# (header, key, width, number format)
_FULL_COLUMNS = [
    ("Trayectoria", "id", 12, "0"),
    ("Veredicto de los módulos", "verdict", 20, None),
    ("M2 (física)", "m2_text", 16, None),
    ("M1 (estadístico)", "m1_text", 20, None),
    ("Puntaje físico M2", "phys_score", 14, "0.000"),
    ("Tasa de violaciones M2", "violation_rate", 14, "0.000"),
    ("NIS suavizado medio", "mean_nis", 14, "0.00"),
    ("β estimado (1/m)", "beta", 14, "0.00000"),
    ("Velocidad inicial (m/s)", "speed", 14, "0.0"),
    ("σ de M1", "sigma", 10, "0.000"),
    ("Δμ de M1", "delta_mu", 10, "0.000"),
    ("Cuadros", "n_frames", 10, "0"),
    ("Primer cuadro", "first", 10, "0"),
    ("Último cuadro", "last", 10, "0"),
    ("Tu etiqueta", "human", 15, None),
    ("Acuerdo con M2", "agreement", 15, None),
    ("Etiquetas", "tags", 24, None),
    ("Notas", "notes", 32, None),
    ("Detalle de M2", "m2_detail", 44, None),
    ("Detalle de M1", "m1_detail", 44, None),
]
_BLIND_KEYS = ("id", "n_frames", "first", "last", "human", "tags", "notes")


def _trajectory_sheet(ws, rows: list[dict[str, Any]], blind: bool, has_m1: bool) -> None:
    columns = [c for c in _FULL_COLUMNS if (not blind or c[1] in _BLIND_KEYS)]
    if not has_m1:
        columns = [c for c in columns if c[1] not in ("m1_text", "sigma", "delta_mu", "m1_detail")]

    header_fill = PatternFill(fill_type="solid", start_color=HEADER_FILL, end_color=HEADER_FILL)
    for index, (header, _key, width, _fmt) in enumerate(columns, start=1):
        cell = ws.cell(row=1, column=index, value=header)
        cell.fill = header_fill
        cell.font = Font(color=HEADER_TEXT, bold=True)
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(index)].width = width
    ws.row_dimensions[1].height = 32

    for r, row in enumerate(rows, start=2):
        fill = _fill(row["verdict"])
        for c, (_header, key, _width, fmt) in enumerate(columns, start=1):
            value = row[key]
            cell = ws.cell(row=r, column=c, value=value if value != "" else None)
            cell.fill = fill
            cell.font = _font(row["verdict"], bold=key in ("id", "verdict"))
            if fmt and value is not None:
                cell.number_format = fmt
        for key, level in (("m1_text", row["m1_level"]), ("m2_text", row["m2_level"])):
            position = next((i for i, c in enumerate(columns, start=1) if c[1] == key), None)
            if position and level:
                cell = ws.cell(row=r, column=position)
                cell.fill, cell.font = _fill(level), _font(level, bold=True)

    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{max(len(rows) + 1, 2)}"


def _summary_sheet(ws, bundle, rows, progress, confusion, exported_at, blind) -> None:
    ws.column_dimensions["A"].width = 44
    for letter in "BCDEFGH":
        ws.column_dimensions[letter].width = 13
    cursor = [1]

    def put(values: list[Any], bold: bool = False, verdict: Optional[str] = None,
            fmt: Optional[dict[int, str]] = None) -> None:
        for column, value in enumerate(values, start=1):
            cell = ws.cell(row=cursor[0], column=column, value=value)
            cell.font = Font(bold=bold)
            if bold:
                cell.fill = PatternFill(fill_type="solid", start_color=HEADER_FILL,
                                        end_color=HEADER_FILL)
                cell.font = Font(color=HEADER_TEXT, bold=True)
            if fmt and column in fmt and value is not None:
                cell.number_format = fmt[column]
        if verdict:
            cell = ws.cell(row=cursor[0], column=1)
            cell.fill, cell.font = _fill(verdict), _font(verdict, bold=True)
        cursor[0] += 1

    def gap() -> None:
        cursor[0] += 1

    video = bundle.get("video", {})
    put([f"Auditoría de trayectorias: {bundle['run_id']}"], bold=True)
    ws.cell(row=1, column=1).font = Font(bold=True, size=14)
    put([f"Exportado el {exported_at}. Video: {Path(str(video.get('path', ''))).name}, "
         f"{video.get('n_frames', '?')} cuadros a {video.get('fps', '?')} cuadros por segundo."])
    gap()

    counts = Counter(row["verdict"] for row in rows)
    put(["Tu etiqueta" if blind else "Veredicto de los módulos", "Trayectorias", "Porcentaje"], bold=True)
    for verdict in VERDICTS:
        if blind and verdict == DOUBT:
            continue
        share = counts[verdict] / len(rows) if rows else None
        name = {GOOD: "Correcta", BAD: "Incorrecta", NONE: "Sin etiquetar"}[verdict] if blind else verdict
        put([name, counts[verdict], share], verdict=verdict, fmt={3: "0.0%"})
    put(["Total", len(rows)], bold=True)
    gap()

    if not blind:
        put(["Cómo se decide el veredicto"], bold=True)
        put(["Buena: todos los módulos que emitieron veredicto la clasifican como buena."])
        put(["Mala: todos los módulos que emitieron veredicto la clasifican como mala."])
        put(["Dudosa: los módulos discrepan o M2 la clasifica como ambigua."])
        put(["Sin evaluar: ningún módulo emitió un veredicto."])
        gap()

    put(["Revisión humana"], bold=True)
    put(["Revisadas", progress["n_labeled"]])
    put(["Correctas", progress["n_correct"]])
    put(["Incorrectas", progress["n_incorrect"]])
    put(["Sin revisar", progress["n_tracks"] - progress["n_labeled"]])
    if not blind and progress["n_labeled"]:
        gap()
        put(["Tu etiqueta frente a M2", "Trayectorias"], bold=True)
        put(["M2 válida y tú la das por correcta", confusion["true_positive"]])
        put(["M2 válida y tú la das por incorrecta", confusion["false_positive"]])
        put(["M2 ruido y tú la das por incorrecta", confusion["true_negative"]])
        put(["M2 ruido y tú la das por correcta", confusion["false_negative"]])
        put(["M2 ambigua", confusion["ambiguous_correct"] + confusion["ambiguous_incorrect"]])
    gap()

    modules = None if blind else bundle.get("modules")
    if modules:
        m1 = modules["m1"]
        put(["M1 (estadístico y morfológico)"], bold=True)
        put(["Puntaje SQE", m1["sqe_score"]], fmt={2: "0.000"})
        put(["Trayectorias válidas", m1["n_valid"]])
        put(["Falsas alarmas", m1["n_false_alarms"]])
        put(["Cambios de identidad", m1["n_id_switches"]])
        gap()
        if modules.get("estimators"):
            put(["Estimadores de la matriz de confusión (sobre toda la corrida, no por trayectoria)"],
                bold=True)
            put(["Estimador", "TP", "FP", "FN", "Precisión", "Recall", "F1", "MCC"], bold=True)
            for e in modules["estimators"]:
                put([e["name"], e["tp"], e["fp"], e["fn"], e["precision"], e["recall"], e["f1"], e["mcc"]],
                    fmt={2: "0.0", 3: "0.0", 4: "0.0", 5: "0.0%", 6: "0.0%", 7: "0.000", 8: "0.000"})


def _metadata_sheet(ws, bundle: dict[str, Any], exported_at: str) -> None:
    source = bundle.get("source") or {}
    hashes = bundle.get("source_hashes") or {}
    video = bundle.get("video") or {}
    evaluation = bundle.get("evaluation") or {}
    m1 = evaluation.get("module1_sqe") or {}
    classification = bundle.get("classification") or {}
    modules = bundle.get("modules") or {}
    blind = bool(bundle.get("blind"))

    rows = [
        ("Versión del evaluador", bundle.get("evaluator_version", "No disponible")),
        ("Versión del formato de corrida", bundle.get("schema_version", "No disponible")),
        ("ID de corrida", bundle.get("run_id", "No disponible")),
        ("Fecha de ejecución (UTC)", bundle.get("created_at", "No disponible")),
        ("Fecha de exportación (UTC)", exported_at),
        ("Video", Path(str(video.get("path", ""))).name or "No disponible"),
        ("ID del video", source.get("video_id") or "No indicado"),
        ("Dimensiones del video (px)", _dimensions(video)),
        ("Frecuencia del video (cuadros/s)", video.get("fps", "No disponible")),
        ("Cantidad de cuadros del video", video.get("n_frames", "No disponible")),
        ("Muestra MOT", "Oculta en modo ciego" if blind else Path(
            str(source.get("tracker_output", ""))
        ).name or "No disponible"),
        ("SHA-256 del video", _hidden_value(hashes.get("video_sha256"), blind)),
        ("SHA-256 de la muestra MOT", _hidden_value(hashes.get("sample_sha256"), blind)),
        ("SHA-256 de la configuración", _hidden_value(hashes.get("config_sha256"), blind)),
        ("ID de muestra", "Oculto en modo ciego" if blind else source.get("sample_id") or "No indicado"),
        ("Algoritmo evaluado", "Oculto en modo ciego" if blind else source.get("algorithm") or "No indicado"),
        ("Configuración", "Oculta en modo ciego" if blind else Path(
            str(source.get("config", ""))
        ).name or "No disponible"),
        ("FPS aplicado", bundle.get("playback", {}).get("effective_fps", "No disponible")),
        ("Desfase entre cuadros MOT y video", bundle.get("playback", {}).get("frame_offset", "No disponible")),
        ("Mínimo de detecciones por trayectoria", source.get("min_track_length", "No disponible")),
        ("Umbral de M2 válida", _threshold(classification.get("valid_threshold"))),
        ("Umbral de M2 ruido", classification.get("noise_threshold", "No disponible")),
        ("Filtro de M2", _hidden_value(evaluation.get("filter_type"), blind)),
        ("Modo de covarianza residual", _hidden_value(evaluation.get("residual_covariance_mode"), blind)),
        ("Umbral chi-cuadrado", _hidden_value(evaluation.get("chi2_threshold"), blind)),
        ("GSD (m/px)", _hidden_value(evaluation.get("gsd_m_per_px"), blind)),
        ("Prior de beta (1/m)", _hidden_value(evaluation.get("beta_prior"), blind)),
        ("Velocidad inicial máxima (m/s)", _hidden_value(evaluation.get("max_initial_velocity_ms"), blind)),
        ("Umbral σ de M1", _hidden_value(m1.get("sigma_threshold"), blind)),
        ("Umbral Δμ de M1", _hidden_value(m1.get("delta_mu_threshold"), blind)),
        ("Estado aleatorio de M1", _hidden_value(m1.get("random_state"), blind)),
        ("Estimadores no supervisados", "No" if blind else ("Sí" if modules.get("estimators") else "No")),
        ("Semilla de la corrida", source.get("seed", "No especificada")),
        ("Modo ciego", "Sí" if blind else "No"),
    ]

    ws.append(["Campo", "Valor"])
    for row in rows:
        ws.append(row)
    _style_table(ws, widths={"A": 38, "B": 72}, freeze="A2", filter_rows=False)


def _dimensions(video: dict[str, Any]) -> str:
    width, height = video.get("width"), video.get("height")
    return f"{width} × {height}" if width is not None and height is not None else "No disponible"


def _threshold(value: Any) -> Any:
    return "Regla de clasificación del evaluador" if value is None else value


def _hidden_value(value: Any, blind: bool) -> Any:
    if blind:
        return "Oculto en modo ciego"
    return value if value is not None else "No disponible"


def _legend_sheet(ws) -> None:
    ws.append(["Color", "Categoría o estado", "Significado", "Condición", "Prioridad de aplicación"])
    legend = [
        (GOOD, "Buena", "La evidencia disponible clasifica la trayectoria como válida.",
         "M1 válida y/o M2 válida, sin contradicción de otro módulo que haya emitido un veredicto.",
         "Veredicto agregado: solo si todos los módulos que juzgaron coinciden en buena."),
        (DOUBT, "Dudosa", "Los módulos discrepan o M2 no resuelve la trayectoria.",
         "Hay una combinación de veredictos distintos o M2 la clasifica como ambigua.",
         "Veredicto agregado: se aplica después de descartar los casos totalmente buenos o malos."),
        (BAD, "Mala", "La evidencia disponible clasifica la trayectoria como no válida.",
         "M1 falsa alarma/cambio de identidad y/o M2 ruido/estática.",
         "Veredicto agregado: solo si todos los módulos que juzgaron coinciden en mala."),
        (NONE, "Sin evaluar", "Ningún módulo pudo emitir un veredicto.",
         "M1 no está disponible y M2 no está puntuada, o la corrida es ciega y no hay etiqueta humana.",
         "Veredicto agregado: se aplica cuando no hay evidencia evaluable."),
    ]
    for verdict, name, meaning, condition, priority in legend:
        ws.append([f"#{PALETTE[verdict][0]}", name, meaning, condition, priority])
        cell = ws.cell(row=ws.max_row, column=1)
        cell.fill, cell.font = _fill(verdict), _font(verdict, bold=True)

    ws.append([])
    ws.append(["Modo", "Color de la fila", "Condición"])
    ws.append(["Normal", "Veredicto de los módulos", "La columna también conserva el veredicto como texto."])
    ws.append(["Ciego", "Etiqueta humana", "Correcta = verde; incorrecta = rojo; sin etiquetar = gris. No se muestran veredictos de M1/M2."])
    _style_table(ws, widths={"A": 24, "B": 28, "C": 48, "D": 62, "E": 70},
                 freeze="A2", filter_rows=False)
    for cell in ws[7]:
        cell.fill = PatternFill(fill_type="solid", start_color=HEADER_FILL, end_color=HEADER_FILL)
        cell.font = Font(color=HEADER_TEXT, bold=True)
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[7].height = 32


_DICTIONARY_ROWS = [
    ("Resumen", "Veredicto de los módulos", "Categoría usada para contar las trayectorias en la corrida normal.", "Categoría", "No aplica", "Buena, Dudosa, Mala, Sin evaluar", "Las mismas condiciones descritas para la columna Veredicto de los módulos en Trayectorias.", "Con cero trayectorias, los conteos son 0 y los porcentajes quedan vacíos.", "No aplica.", "Buena"),
    ("Resumen", "Tu etiqueta", "Categoría usada para contar etiquetas humanas en una corrida ciega.", "Categoría", "No aplica", "Correcta, Incorrecta, Sin etiquetar", "En modo ciego sustituye la distribución por veredicto de los módulos.", "Con cero trayectorias, los conteos son 0 y los porcentajes quedan vacíos.", "No aplica.", "Correcta"),
    ("Trayectorias", "Trayectoria", "Identificador asignado por el tracker.", "Entero", "No aplica", "ID del objeto", "Se conserva tal como viene en MOTChallenge.", "Nunca nulo en una fila de trayectoria.", "No aplica", "42"),
    ("Trayectorias", "Veredicto de los módulos", "Resultado agregado de M1 y M2; en modo ciego se muestra la etiqueta humana.", "Categoría", "No aplica", "Buena, Dudosa, Mala, Sin evaluar", "Buena si los módulos disponibles coinciden en válido; Mala si coinciden en no válido; Dudosa ante discrepancia o ambigüedad; Sin evaluar si ninguno juzga.", "No nulo.", "No aplica", "Dudosa"),
    ("Trayectorias", "M2 (física)", "Clase física emitida por el módulo M2.", "Categoría", "No aplica", "Buena, Dudosa, Mala, Mala (estática), Sin evaluar", "Corresponde a valid, ambiguous, noise, static o unscored.", "Vacío en corrida ciega o si no hay clasificación.", "No aplica", "Buena"),
    ("Trayectorias", "M1 (estadístico)", "Clase de consistencia morfológica emitida por M1.", "Categoría", "No aplica", "Buena, Falsa alarma, Cambio de identidad", "GMM sobre el vector intra-distance de rasgos espaciotemporales.", "Vacío si M1 no se ejecutó.", "No aplica", "Falsa alarma"),
    ("Trayectorias", "Puntaje físico M2", "Puntaje de plausibilidad física de la trayectoria.", "Número real", "Adimensional", "[0, 1]", "1 − tasa de violaciones; vale 0 si la velocidad inicial excede el límite configurado.", "Vacío si M2 no entrega métricas o la corrida es ciega.", "Mayor suele indicar más plausibilidad física; no reemplaza el veredicto.", "0,900"),
    ("Trayectorias", "Tasa de violaciones M2", "Fracción de cuadros cuyo NIS suavizado supera el umbral chi-cuadrado.", "Número real", "Fracción", "[0, 1]", "Promedio de la máscara de violación del NIS suavizado.", "Vacío si no hay métricas M2 o la corrida es ciega.", "Menor indica menos violaciones; interpretar junto con el puntaje y el veredicto.", "0,100"),
    ("Trayectorias", "NIS suavizado medio", "Promedio del estadístico NIS suavizado.", "Número real", "Adimensional", "No negativo", "Media del NIS suavizado por cuadro; para una medición 2D consistente se espera alrededor de 2.", "Vacío si no hay métricas M2 o la corrida es ciega.", "No es monótono: se interpreta respecto de los grados de libertad y el umbral.", "2,00"),
    ("Trayectorias", "β estimado (1/m)", "Mediana del coeficiente balístico estimado por el suavizador.", "Número real", "1/m", "No negativo", "Mediana de los valores beta del estado suavizado.", "Vacío si no hay métricas M2 o la corrida es ciega.", "No hay un mejor valor universal.", "0,00500"),
    ("Trayectorias", "Velocidad inicial (m/s)", "Magnitud de la velocidad inicial robusta estimada.", "Número real", "m/s", "No negativo", "Norma de la estimación de velocidad inicial del módulo físico.", "Vacío si no hay métricas M2 o la corrida es ciega.", "Se compara con el límite configurado, no se minimiza por sí sola.", "40,0"),
    ("Trayectorias", "σ de M1", "Desviación estándar del vector intra-distance de rasgos.", "Número real", "Escala propia del vector de rasgos", "No negativo", "M1 marca falsa alarma si supera sigma_threshold.", "Vacío si M1 no está disponible.", "Un valor menor evita ese criterio de dispersión; no es calidad global por sí solo.", "0,500"),
    ("Trayectorias", "Δμ de M1", "Diferencia absoluta entre las medias de los dos componentes del GMM.", "Número real", "Escala propia del vector de rasgos", "No negativo", "M1 marca cambio de identidad si supera delta_mu_threshold.", "Vacío si M1 no está disponible.", "Un valor menor evita ese criterio de bimodalidad; no es calidad global por sí solo.", "1,000"),
    ("Trayectorias", "Cuadros", "Cantidad de detecciones de la trayectoria.", "Entero", "Cuadros", "Entero ≥ 1", "Número de filas de la trayectoria MOT después del filtro de longitud.", "No nulo.", "No aplica.", "20"),
    ("Trayectorias", "Primer cuadro", "Primer identificador de cuadro de la trayectoria.", "Entero", "Índice MOT", "Según el archivo de entrada", "Valor frame de la primera detección MOT; el desfase aplicado se guarda en Metadatos.", "No nulo.", "No aplica.", "10"),
    ("Trayectorias", "Último cuadro", "Último identificador de cuadro de la trayectoria.", "Entero", "Índice MOT", "Según el archivo de entrada", "Valor frame de la última detección MOT; el desfase aplicado se guarda en Metadatos.", "No nulo.", "No aplica.", "30"),
    ("Trayectorias", "Tu etiqueta", "Etiqueta asignada por quien revisa la trayectoria.", "Categoría", "No aplica", "Correcta, Incorrecta, Sin etiquetar", "Correcta significa que la trayectoria corresponde a un fragmento; Incorrecta, que no corresponde.", "Sin etiquetar si no se guardó una etiqueta.", "No aplica.", "Correcta"),
    ("Trayectorias", "Acuerdo con M2", "Coincidencia entre la etiqueta humana y la clase válida/no válida de M2.", "Categoría", "No aplica", "Acuerdo, Desacuerdo, vacío", "Se deja vacío si la persona no etiquetó o M2 fue ambigua/no puntuada.", "Vacío cuando no hay comparación válida.", "No aplica.", "Acuerdo"),
    ("Trayectorias", "Etiquetas", "Etiquetas libres añadidas durante la revisión.", "Texto", "No aplica", "Lista separada por punto y coma", "Se conservan las etiquetas guardadas por la herramienta.", "Vacío si no se añadieron etiquetas.", "No aplica.", "oclusida; polvo"),
    ("Trayectorias", "Notas", "Nota libre de quien revisa.", "Texto", "No aplica", "Texto", "Se conserva el texto guardado por la herramienta.", "Vacío si no se escribieron notas.", "No aplica.", "Revisar cuadro 25"),
    ("Trayectorias", "Detalle de M2", "Explicación textual del resultado físico.", "Texto", "No aplica", "Texto", "Mensaje producido por el evaluador M2.", "Vacío si M2 no está disponible.", "No aplica.", "trayectoria compatible con balística"),
    ("Trayectorias", "Detalle de M1", "Explicación textual de la clasificación estadística.", "Texto", "No aplica", "Texto", "Mensaje producido por el evaluador M1.", "Vacío si M1 no se ejecutó.", "No aplica.", ""),
    ("Resumen", "Trayectorias", "Cantidad de filas exportadas en la categoría de esa fila.", "Entero", "Trayectorias", "[0, n_tracks]", "Cuenta las filas de Trayectorias por Buena, Dudosa, Mala o Sin evaluar; en modo ciego cuenta etiquetas humanas.", "Cero cuando no hay filas de esa categoría.", "No aplica.", "Buena = 4"),
    ("Resumen", "Porcentaje", "Proporción de trayectorias en el veredicto de esa fila.", "Número real", "%", "[0, 1]", "Conteo de la categoría dividido por el total de filas exportadas.", "Vacío si no hay filas.", "No aplica.", "40,0 %"),
    ("Resumen", "Total", "Cantidad de trayectorias exportadas.", "Entero", "Trayectorias", "[0, n_tracks]", "Número de filas en la hoja Trayectorias.", "Cero si no hay filas.", "No aplica.", "21"),
    ("Resumen", "Puntaje SQE", "Coeficiente agregado del módulo M1.", "Número real", "Adimensional", "Según la fórmula implementada", "2·N_valid·L̄ / ((N_valid + L̄)·(1 + N_errors)); N_valid y L̄ corresponden a las trayectorias válidas y su longitud media; N_errors cuenta falsas alarmas y cambios de identidad.", "No disponible si M1 no se ejecutó.", "Mayor representa un SQE mayor según esta fórmula.", "0,500"),
    ("Resumen", "Trayectorias válidas", "Cantidad de trayectorias válidas según M1.", "Entero", "Trayectorias", "[0, n_tracks]", "Conteo de resultados M1 con clase válida.", "No disponible si M1 no se ejecutó.", "No aplica.", "2"),
    ("Resumen", "Falsas alarmas", "Cantidad de falsas alarmas según M1.", "Entero", "Trayectorias", "[0, n_tracks]", "Conteo de resultados M1 con clase falsa alarma.", "No disponible si M1 no se ejecutó.", "No aplica.", "1"),
    ("Resumen", "Cambios de identidad", "Cantidad de cambios de identidad según M1.", "Entero", "Trayectorias", "[0, n_tracks]", "Conteo de resultados M1 con clase cambio de identidad.", "No disponible si M1 no se ejecutó.", "No aplica.", "1"),
    ("Resumen", "TP", "Verdaderos positivos estimados por el método no supervisado de esa fila.", "Número real", "Trayectorias estimadas", "No necesariamente entero", "Valor reportado por el estimador; no es un conteo medido contra ground truth.", "No disponible si se omitieron los estimadores.", "No aplica por separado.", "3,0"),
    ("Resumen", "FP", "Falsos positivos estimados por el método no supervisado de esa fila.", "Número real", "Trayectorias estimadas", "No necesariamente entero", "Valor reportado por el estimador; no es un conteo medido contra ground truth.", "No disponible si se omitieron los estimadores.", "No aplica por separado.", "1,0"),
    ("Resumen", "FN", "Falsos negativos estimados por el método no supervisado de esa fila.", "Número real", "Trayectorias estimadas", "No necesariamente entero", "Valor reportado por el estimador; no es un conteo medido contra ground truth.", "No disponible si se omitieron los estimadores.", "No aplica por separado.", "2,0"),
    ("Resumen", "Precisión", "Precisión de la matriz estimada por el método indicado.", "Número real", "%", "Según el estimador", "Valor reportado por el estimador; se muestra como porcentaje.", "No disponible si se omitieron los estimadores.", "Mayor indica un valor mayor bajo los supuestos del método.", "75,0 %"),
    ("Resumen", "Recall", "Recall de la matriz estimada por el método indicado.", "Número real", "%", "Según el estimador", "Valor reportado por el estimador; se muestra como porcentaje.", "No disponible si se omitieron los estimadores.", "Mayor indica un valor mayor bajo los supuestos del método.", "75,0 %"),
    ("Resumen", "F1", "F1 de la matriz estimada por el método indicado.", "Número real", "Adimensional", "Según el estimador", "Valor reportado por el estimador.", "No disponible si se omitieron los estimadores.", "Mayor indica un valor mayor bajo los supuestos del método.", "0,750"),
    ("Resumen", "MCC", "Coeficiente de correlación de Matthews de la matriz estimada.", "Número real", "Adimensional", "[-1, 1]", "Valor reportado por el estimador.", "No disponible si se omitieron los estimadores.", "Mayor indica mayor acuerdo estimado; interpretar bajo los supuestos del método.", "0,500"),
    ("Resumen", "Revisadas", "Cantidad de trayectorias con una etiqueta humana distinta de Sin etiquetar.", "Entero", "Trayectorias", "[0, n_tracks]", "Suma de etiquetas Correcta e Incorrecta.", "Cero si no hay etiquetas.", "No aplica.", "2"),
    ("Resumen", "Correctas", "Cantidad de trayectorias etiquetadas como Correcta.", "Entero", "Trayectorias", "[0, n_tracks]", "Conteo de etiquetas humanas correctas.", "Cero si no hay etiquetas correctas.", "No aplica.", "1"),
    ("Resumen", "Incorrectas", "Cantidad de trayectorias etiquetadas como Incorrecta.", "Entero", "Trayectorias", "[0, n_tracks]", "Conteo de etiquetas humanas incorrectas.", "Cero si no hay etiquetas incorrectas.", "No aplica.", "1"),
    ("Resumen", "Sin revisar", "Cantidad de trayectorias sin una etiqueta humana final.", "Entero", "Trayectorias", "[0, n_tracks]", "Total de trayectorias menos las revisadas.", "Cero si no quedan trayectorias sin revisar.", "No aplica.", "19"),
    ("Resumen", "M2 válida y tú la das por correcta", "Verdaderos positivos frente al veredicto M2.", "Entero", "Trayectorias", "[0, n_tracks]", "M2 válida y etiqueta humana Correcta.", "Cero si no hay coincidencias de esta clase.", "No aplica.", "1"),
    ("Resumen", "M2 válida y tú la das por incorrecta", "Falsos positivos frente al veredicto M2.", "Entero", "Trayectorias", "[0, n_tracks]", "M2 válida y etiqueta humana Incorrecta.", "Cero si no hay coincidencias de esta clase.", "No aplica.", "0"),
    ("Resumen", "M2 ruido y tú la das por incorrecta", "Verdaderos negativos frente al veredicto M2.", "Entero", "Trayectorias", "[0, n_tracks]", "M2 ruido/estática y etiqueta humana Incorrecta.", "Cero si no hay coincidencias de esta clase.", "No aplica.", "1"),
    ("Resumen", "M2 ruido y tú la das por correcta", "Falsos negativos frente al veredicto M2.", "Entero", "Trayectorias", "[0, n_tracks]", "M2 ruido/estática y etiqueta humana Correcta.", "Cero si no hay coincidencias de esta clase.", "No aplica.", "0"),
    ("Resumen", "M2 ambigua", "Cantidad de trayectorias revisadas cuya clase M2 es ambigua.", "Entero", "Trayectorias", "[0, n_tracks]", "Suma de etiquetas Correcta e Incorrecta para clase ambiguous.", "Cero si no hay trayectorias revisadas de esta clase.", "No aplica.", "1"),
    ("Resumen", "Estimador", "Nombre del método no supervisado que produjo la fila.", "Texto", "No aplica", "Nombre del método", "Identifica la metodología que estima los conteos e indicadores de la fila.", "No disponible si se omitieron los estimadores.", "No aplica.", "Clases latentes"),
    ("Metadatos", "Versión del evaluador", "Versión del paquete BLAST-MOT.", "Texto", "No aplica", "Versión semántica", "Valor de `blast_mot.__version__` registrado al compilar la corrida.", "No disponible en corridas antiguas.", "No aplica.", "0.1.2"),
    ("Metadatos", "Versión del formato de corrida", "Versión del esquema del paquete JSON de auditoría.", "Texto", "No aplica", "Versión de esquema", "Controla la estructura del archivo run.json.", "No disponible en corridas antiguas.", "No aplica.", "1.5"),
    ("Metadatos", "ID de corrida", "Identificador elegido para la corrida compilada.", "Texto", "No aplica", "Nombre de carpeta", "Corresponde a la carpeta que contiene run.json y audit.json.", "No disponible en corridas antiguas.", "No aplica.", "demo"),
    ("Metadatos", "Fecha de ejecución (UTC)", "Momento en que se compiló la corrida.", "Texto ISO-8601", "UTC", "Marca temporal con zona horaria", "Fecha creada por build_run.py.", "No disponible en corridas antiguas.", "No aplica.", "2026-12-10T16:32:07+00:00"),
    ("Metadatos", "Fecha de exportación (UTC)", "Momento en que se generó el archivo Excel.", "Texto ISO-8601", "UTC", "Marca temporal con zona horaria", "Fecha recibida por el exportador.", "No nulo.", "No aplica.", "2026-12-10T16:32:12+00:00"),
    ("Metadatos", "Video", "Nombre del archivo de video evaluado.", "Texto", "No aplica", "Nombre base del archivo", "Se usa solo el nombre base; se omite la ruta local.", "No disponible si la corrida antigua no guardó video.", "No aplica.", "demo.mp4"),
    ("Metadatos", "ID del video", "ID de catálogo asociado al video.", "Texto", "No aplica", "ID de carpeta", "Coincide con raw/<video_id> y blasts/<video_id>.", "No indicado si se compiló por ruta.", "No aplica.", "demo"),
    ("Metadatos", "Dimensiones del video (px)", "Ancho y alto informados por ffprobe.", "Texto", "px", "Ancho × alto", "Se detecta desde la primera pista de video.", "No disponible si falta el dato.", "No aplica.", "1280 × 720"),
    ("Metadatos", "Frecuencia del video (cuadros/s)", "Frecuencia detectada en el archivo de video.", "Número real", "cuadros/s", "Mayor que cero", "Frecuencia de la primera pista de video informada por ffprobe.", "No disponible si falta el dato.", "No aplica.", "30"),
    ("Metadatos", "Cantidad de cuadros del video", "Número de cuadros informado por ffprobe.", "Entero", "cuadros", "No negativo", "Conteo de cuadros de la primera pista de video.", "No disponible si falta el dato.", "No aplica.", "240"),
    ("Metadatos", "Muestra MOT", "Nombre del archivo de trayectorias evaluado.", "Texto", "No aplica", "Nombre base del archivo", "Se usa solo el nombre base; se omite la ruta local.", "Oculta en modo ciego o no disponible en corridas antiguas.", "No aplica.", "demo.txt"),
    ("Metadatos", "SHA-256 del video", "Huella del archivo de video utilizado.", "Texto hexadecimal", "No aplica", "64 caracteres hexadecimales", "SHA-256 calculado por bloques sobre los bytes del video.", "No disponible en corridas anteriores al esquema 1.5.", "No aplica.", "Oculto en modo ciego"),
    ("Metadatos", "SHA-256 de la muestra MOT", "Huella del archivo de trayectorias utilizado.", "Texto hexadecimal", "No aplica", "64 caracteres hexadecimales", "SHA-256 calculado por bloques sobre los bytes de la muestra.", "No disponible en corridas anteriores al esquema 1.5.", "No aplica.", "Oculto en modo ciego"),
    ("Metadatos", "SHA-256 de la configuración", "Huella del YAML aplicado a la evaluación.", "Texto hexadecimal", "No aplica", "64 caracteres hexadecimales", "SHA-256 calculado por bloques sobre los bytes del archivo YAML.", "No disponible en corridas anteriores al esquema 1.5.", "No aplica.", "Oculto en modo ciego"),
    ("Metadatos", "ID de muestra", "ID de catálogo de la muestra MOT.", "Texto", "No aplica", "ID de archivo sin extensión", "Coincide con el nombre base de blasts/<video_id>/tracks/<sample_id>.txt.", "Oculto en modo ciego o no indicado en corridas por ruta.", "No aplica.", "demo"),
    ("Metadatos", "Algoritmo evaluado", "Nombre legible del tracker asociado a la muestra.", "Texto", "No aplica", "Texto libre", "Valor proporcionado con --algorithm o derivado del ID de muestra.", "Oculto en modo ciego o no indicado.", "No aplica.", "tracker_v2"),
    ("Metadatos", "Configuración", "Nombre del archivo YAML aplicado.", "Texto", "No aplica", "Nombre base del archivo", "Se usa solo el nombre base; el contenido se identifica con SHA-256.", "Oculta en modo ciego o no disponible en corridas antiguas.", "No aplica.", "config.yaml"),
    ("Metadatos", "FPS aplicado", "Frecuencia usada por la evaluación.", "Número real", "cuadros/s", "Mayor que cero", "Es --fps si se especificó; en otro caso, la frecuencia detectada del video.", "No disponible en corridas antiguas.", "No aplica.", "30"),
    ("Metadatos", "Desfase entre cuadros MOT y video", "Desfase aplicado al mostrar detecciones sobre el video.", "Entero", "cuadros", "Entero", "El índice de video mostrado se calcula como frame MOT menos este valor; el NIS conserva los índices MOT originales.", "No disponible en corridas antiguas.", "No aplica.", "1"),
    ("Metadatos", "Mínimo de detecciones por trayectoria", "Filtro de longitud aplicado al cargar la muestra.", "Entero", "detecciones", "Entero ≥ 1", "Trayectorias con menos detecciones se excluyen antes de M1/M2.", "No disponible en corridas antiguas.", "No aplica.", "5"),
    ("Metadatos", "Umbral de M2 válida", "Umbral legado opcional de phys_score.", "Número real o texto", "Adimensional", "[0, 1] o regla del evaluador", "Si es null, se usa el veredicto propio de M2; si es numérico, aplica el corte legado.", "Regla del evaluador cuando vale null.", "No aplica.", "Regla de clasificación del evaluador"),
    ("Metadatos", "Umbral de M2 ruido", "Punto de corte para la clase de ruido de M2.", "Número real", "Adimensional", "[0, 1]", "Valor noise_threshold aplicado al clasificador de corrida.", "No disponible en corridas antiguas.", "No aplica.", "0,50"),
    ("Metadatos", "Filtro de M2", "Nombre del filtro usado por M2.", "Texto", "No aplica", "Nombre de configuración", "Valor informado por NISEvaluator.", "Oculto en modo ciego o no disponible.", "No aplica.", "ukf"),
    ("Metadatos", "Modo de covarianza residual", "Método de covarianza aplicado a residuos de M2.", "Texto", "No aplica", "Nombre de configuración", "Valor informado por NISEvaluator.", "Oculto en modo ciego o no disponible.", "No aplica.", "exact"),
    ("Metadatos", "Umbral chi-cuadrado", "Umbral de decisión del NIS suavizado.", "Número real", "Adimensional", "Según grados de libertad y configuración", "Valor informado por NISEvaluator.", "Oculto en modo ciego o no disponible.", "No aplica.", "5,9915"),
    ("Metadatos", "GSD (m/px)", "Distancia de muestreo del terreno configurada por píxel.", "Número real", "m/px", "Mayor que cero", "Valor GSD empleado por el modelo de medición.", "Oculto en modo ciego o no disponible.", "No aplica.", "0,136364"),
    ("Metadatos", "Prior de beta (1/m)", "Prior del coeficiente balístico beta.", "Número real", "1/m", "Según la configuración", "Valor de beta_prior empleado por M2.", "Oculto en modo ciego o no disponible.", "No aplica.", "0,0058"),
    ("Metadatos", "Velocidad inicial máxima (m/s)", "Límite configurado de velocidad inicial.", "Número real", "m/s", "Mayor que cero", "Valor max_initial_velocity_ms aplicado por M2.", "Oculto en modo ciego o no disponible.", "No aplica.", "150"),
    ("Metadatos", "Umbral σ de M1", "Umbral de dispersión del vector de rasgos usado por M1.", "Número real", "Escala propia de rasgos", "Según configuración", "Valor sigma_threshold de M1.", "Oculto en modo ciego o no disponible.", "No aplica.", "2,5"),
    ("Metadatos", "Umbral Δμ de M1", "Umbral de diferencia de medias del GMM usado por M1.", "Número real", "Escala propia de rasgos", "Según configuración", "Valor delta_mu_threshold de M1.", "Oculto en modo ciego o no disponible.", "No aplica.", "2,0"),
    ("Metadatos", "Estado aleatorio de M1", "Estado del generador aleatorio interno de M1.", "Entero o texto", "No aplica", "Entero o no disponible", "Valor random_state del analizador GMM de M1.", "Oculto en modo ciego o no disponible.", "No aplica.", "42"),
    ("Metadatos", "Estimadores no supervisados", "Indica si la corrida calculó la tabla de cinco estimadores.", "Categoría", "No aplica", "Sí / No", "Sí si el bundle contiene resultados de los estimadores.", "No en corridas ciegas o compiladas con --no-estimators.", "No aplica.", "Sí"),
    ("Metadatos", "Semilla de la corrida", "Semilla opcional aplicada a los estimadores que usan NumPy global.", "Entero o texto", "No aplica", "Entero o no especificada", "Se pasa con --seed y se registra para permitir repetir la inicialización aleatoria correspondiente.", "No especificada si se ejecutó sin --seed.", "No aplica.", "7"),
    ("Metadatos", "Modo ciego", "Indica si el bundle omite veredictos automáticos para revisión ciega.", "Categoría", "No aplica", "Sí / No", "Sí cuando se compiló con --blind.", "No en corridas antiguas si falta el campo.", "No aplica.", "No"),
]


def _dictionary_sheet(ws) -> None:
    headers = ["Hoja", "Campo", "Descripción", "Tipo", "Unidad", "Rango o valores",
               "Interpretación o cálculo", "Significado de nulo", "Mayor/menor es mejor", "Ejemplo"]
    ws.append(headers)
    for row in _DICTIONARY_ROWS:
        ws.append(row)
    _style_table(ws, widths={"A": 18, "B": 30, "C": 48, "D": 18, "E": 28,
                            "F": 28, "G": 76, "H": 48, "I": 58, "J": 36},
                 freeze="A2", filter_rows=True)


def _style_table(ws, widths: dict[str, int], freeze: str, filter_rows: bool) -> None:
    header_fill = PatternFill(fill_type="solid", start_color=HEADER_FILL, end_color=HEADER_FILL)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = Font(color=HEADER_TEXT, bold=True)
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 32
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    ws.freeze_panes = freeze
    if filter_rows:
        ws.auto_filter.ref = ws.dimensions


def build_workbook(
    bundle: dict[str, Any],
    labels: dict[int, dict[str, Any]],
    progress: dict[str, int],
    confusion: dict[str, int],
    exported_at: str,
) -> bytes:
    """
    Build the workbook of an audited run.

    Parameters
    ----------
    bundle : dict
        Parsed ``run.json``.
    labels : dict
        Human labels by track id (``label``, ``tags``, ``notes`` per entry).
    progress, confusion : dict
        Counters of the audit and of model-versus-human agreement.
    exported_at : str
        Timestamp written in the summary.

    Returns
    -------
    bytes
        The ``.xlsx`` file.
    """
    blind = bool(bundle.get("blind"))
    rows = [_row(track, labels.get(track["track_id"]), blind) for track in bundle["tracks"]]
    has_m1 = any(track.get("m1") for track in bundle["tracks"])

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Trayectorias"
    _trajectory_sheet(sheet, rows, blind, has_m1)
    _summary_sheet(workbook.create_sheet("Resumen"), bundle, rows, progress, confusion,
                   exported_at, blind)
    _metadata_sheet(workbook.create_sheet("Metadatos"), bundle, exported_at)
    _legend_sheet(workbook.create_sheet("Leyenda"))
    _dictionary_sheet(workbook.create_sheet("Diccionario de datos"))
    workbook.properties.creator = "BLAST-MOT"
    workbook.properties.title = f"Auditoría BLAST-MOT: {bundle.get('run_id', 'corrida')}"

    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()
