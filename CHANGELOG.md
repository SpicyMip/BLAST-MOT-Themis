# Registro de cambios

## 0.1.2 — distribución pública (2026-12-10)

- Se aclara que el repositorio y la release están disponibles públicamente.
- No cambia el comportamiento del evaluador ni sus criterios científicos.

## 0.1.1 — primera release (2026-12-10)

- Se publica BLAST-MOT como evaluador independiente de algoritmos MOT.
- Catálogo de videos y muestras seleccionables desde la preparación de corridas, la web
  y la API Python.
- La interfaz web permite ejecutar evaluaciones, revisar trayectorias y exportar un
  libro Excel con resultados, resumen, metadatos, leyenda y diccionario de datos.
- La demo sintética permite comprobar la instalación y el flujo completo sin datos de
  investigación.
- Dependencias fijadas con `uv.lock`; se añaden guías de instalación, CLI, web e
  integración.
- El wheel incluye la tabla de calibración NIS necesaria para M2.

No se cambiaron las métricas, fórmulas, umbrales ni criterios científicos de M1, M2 o
M3. El esquema del paquete de auditoría es `1.5` para conservar los nuevos metadatos de
origen y configuración.
