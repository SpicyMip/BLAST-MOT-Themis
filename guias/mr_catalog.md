# Catálogo de Relaciones Metamórficas (Módulo 3 — MT)

El **Módulo 3: Pruebas Metamórficas** evalúa la robustez e invariancia de los algoritmos de Multi-Object Tracking (MOT) ante transformaciones que preservan la física o la semántica del vuelo de rocas eyectadas (*flyrocks*) — **sin requerir Ground Truth**.

Un tracker robusto debe mantener consistencia independientemente de la orientación de la cámara, condiciones de iluminación o niveles moderados de ruido en el sensor del dron.

---

## 1. Relaciones Metamórficas Implementadas

| ID | Relación Metamórfica | Perturbación Aplicada | Propiedad Esperada | Métrica de Verificación |
| :--- | :--- | :--- | :--- | :--- |
| **MR1** | **Rotación Isomórfica 180°** | $V' = \text{rot}_{180}(V)$ (giro en el plano rectangular) | $T'_i = \text{rot}_{180}(T_i)$ | Emparejamiento Húngaro: Error medio $\le 25.0\text{ px}$, Match Ratio $\ge 0.70$ |
| **MR2** | **Espejado Horizontal** | $V' = \text{flip}_H(V)$ (inversión de eje $X$) | $T'_i = \text{flip}_H(T_i)$ | Emparejamiento Húngaro: Error medio $\le 20.0\text{ px}$, Match Ratio $\ge 0.75$ |
| **MR3** | **Espejado Vertical** | $V' = \text{flip}_V(V)$ (inversión de eje $Y$) | $T'_i = \text{flip}_V(T_i)$ | Emparejamiento Húngaro: Error medio $\le 20.0\text{ px}$, Match Ratio $\ge 0.75$ |
| **MR4** | **Oscurecimiento** | $V' = \text{clip}(V \cdot 0.75)$ (sombra / baja luz) | $T' \approx T$ (invarianza fotométrica) | Divergencia normalizada de Wasserstein $\mathcal{W}_1 \le 0.15$ |
| **MR5** | **Sobreexposición** | $V' = \text{clip}(V \cdot 1.25)$ (destellos / alta luz) | $T' \approx T$ (invarianza fotométrica) | Divergencia normalizada de Wasserstein $\mathcal{W}_1 \le 0.15$ |
| **MR6** | **Ruido Gaussiano de Sensor** | $V' = \text{clip}(V + \mathcal{N}(0, \sigma^2))$ ($\sigma \in \{0.01, 0.03\}$) | $T' \approx T$ (inmunidad al sensor) | Divergencia normalizada de Wasserstein $\mathcal{W}_1 \le 0.15$ |
| **MR7** | **Submuestreo Espacial** | $V' = \text{downscale}(V, 0.75)$ (tolerancia a resolución) | $T' \approx T$ (degradación controlada) | Divergencia normalizada de Wasserstein $\mathcal{W}_1 \le 0.15$ (peso reducido) |
| **MR10** | **Inserción Sintética** | Insertar fragmento con trayectoria balística $T_{syn}$ | $T' = T \cup \{T_{syn}\}$ | $IoU(T'_{detected}, T_{syn}) \ge 0.5$, Preservación de $T$ |

> [!NOTE]
> **Consideración geométrica de sensores no cuadrados:**
> En cámaras cenitales 4K ($3840 \times 2160$, relación $16:9$), una rotación ortogonal de $90^\circ$ invierte las dimensiones a $2160 \times 3840$ ($9:16$). Salvo que se trabaje sobre un lienzo cuadrado padding, las pruebas geométricas válidas son las que preservan la relación de aspecto del sensor (**MR1 180°**, **MR2 Espejado H** y **MR3 Espejado V**).

---

## 2. Métricas de Verificación y Evaluación Continua (Soft-Scoring)

Para evitar el *cliff-edge effect* (donde una desviación marginal de $0.6\%$ se castigaría como fallo total del $100\%$), el framework implementa funciones de cumplimiento continuo $\text{Score}_i \in [0, 1]$:

### 2.1 Emparejamiento Bipartito Óptimo (Algoritmo Húngaro para MR1, MR2, MR3)
Se mapea analíticamente cada trayectoria original a su posición esperada $T_{exp}$ y se resuelve la asignación óptima:

$$\text{Score}_{\text{geom}} = \text{Match Ratio} \times \max\left(0, 1 - \frac{\max(0, \text{Error} - \text{Tol})}{\text{Margen}}\right)$$

* Si el error está dentro de la tolerancia, el score es igual a la tasa de trayectorias emparejadas ($\approx 0.98$).
* Si excede ligeramente la tolerancia (e.g. $23.3\text{ px}$ vs $20.0\text{ px}$ en un sensor 4K de $3840\text{ px}$), decae suavemente sin anular el resultado.

### 2.2 Distancia de Wasserstein (Earth Mover's Distance para MR4, MR5, MR6, MR7)
Evalúa la divergencia global entre la distribución espacial de centroides y el conteo de fragmentos:

$$\mathcal{D} = 0.7 \cdot \left(\frac{\mathcal{W}_1(\text{Pos}_{orig}, \text{Pos}_{trans})}{\text{Diagonal}_{imagen}}\right) + 0.3 \cdot \left(\frac{|N_{orig} - N_{trans}|}{\max(N_{orig}, N_{trans})}\right)$$

$$\text{Score}_{\text{photo}} = \begin{cases} 1.0 - 0.15 \left(\frac{\mathcal{D}}{\tau}\right) & \text{si } \mathcal{D} \le \tau \\ \max\left(0, 0.85 \left(1 - \frac{\mathcal{D} - \tau}{\mathcal{D}_{\max} - \tau}\right)\right) & \text{si } \mathcal{D} > \tau \end{cases}$$

---

## 3. Puntuación de Robustez Ponderada por Dominio (`RobScore`)

En el monitoreo UAV de tronaduras mineras, los fragmentos eyectados a $120\text{ m}$ de altura ocupan áreas muy reducidas ($3-10\text{ px}^2$). Al submuestrear la resolución (MR7), la pérdida de detección es una **consecuencia física de la difracción y el límite de Nyquist**, no una falla algorítmica.

Por ello, el framework incorpora **pesos de importancia por dominio ($w_i$)**:

$$\text{RobScore}_{\text{weighted}} = \sum_{i=1}^N w_i \cdot \text{Score}_i$$

| Dimensión de Robustez | Relaciones Metamórficas | Peso ($w_i$) | Fundamentación Física |
| :--- | :--- | :---: | :--- |
| **Invarianza Geométrica** | MR1 (Rot 180°), MR2 (Flip H), MR3 (Flip V) | **45%** (15% c/u) | La balística del vuelo es invariante al ángulo cenital de observación. |
| **Inmunidad a Ruido de Sensor** | MR6 (Ruido $\sigma=0.01$ y $\sigma=0.03$) | **30%** (15% c/u) | Los sensores UAV en mina experimentan vibración y grano térmico continuo. |
| **Invarianza Fotométrica** | MR4 (Oscurecimiento) y MR5 (Sobreexposición) | **20%** (10% c/u) | Variaciones por polvo, sombras de talud y destellos de detonación. |
| **Tolerancia a Resolución** | MR7 (Submuestreo $0.75\times$) | **5%** | Límite óptico sub-pixel natural para fragmentos pequeños. |

---

