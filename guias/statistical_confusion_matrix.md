# Metodologías Estadísticas y Físico-Matemáticas para la Generación de Matrices de Confusión No Supervisadas en MOT

Este documento sintetiza e implementa formalmente los **cinco marcos metodológicos del estado del arte** para resolver el *Problema del Oráculo* y generar **Matrices de Confusión No Supervisadas ($\mathbf{C}$)** en el seguimiento de *flyrock* desde drones cenitales:

$$\mathbf{C} = \begin{bmatrix} \widehat{\text{TP}} & \widehat{\text{FN}} \\ \widehat{\text{FP}} & \widehat{\text{TN}} \end{bmatrix}$$

---

## 1. Fundamentos del Problema del Oráculo en Rastreo Balístico

En voladuras a cielo abierto, las velocidades de eyección ($>100\text{ m/s}$), la alta densidad de micro-partículas subpíxel y las oclusiones dinámicas por humo y polvo hacen inviable la anotación manual de una Verdad Terreno (*Ground Truth*).

Para certificar el rendimiento de algoritmos MOT de forma analítica y desacoplada, el framework integra una suite de cinco estimadores independientes:

```
                      SUITE DE ESTIMADORES NO SUPERVISADOS
                                       │
 ┌─────────────────────────────────────┴─────────────────────────────────────┐
 │                                                                           │
 ▼ (Análisis por Trayectoria)                               ▼ (Análisis Espaciotemporal / Poblacional)
 ───────────────────────────                               ──────────────────────────────────────────
 1. Consistencia Cíclica Forward-Backward (d_FB)            4. Ocupación Jerárquica (Royle-Link / Miller)
 2. Análisis de Clases Latentes (LCA / SQE)                 5. Conjuntos Finitos Aleatorios (GM-PHD Clutter)
 3. Consenso Multimodelo (Dawid-Skene EM)
```

---

## 2. Los Cinco Marcos Metodológicos Implementados

### 2.1 Consistencia Cíclica Bidireccional (*Forward-Backward Tracking Error*)
* **Módulo:** [`src/blast_mot/statistical_estimators/forward_backward.py`](../src/blast_mot/statistical_estimators/forward_backward.py)
* **Principio:** La mecánica newtoniana es estrictamente reversible bajo inversión temporal. Se ejecuta el tracker en sentido directo $t \in [1, T]$ produciendo $\mathcal{T}_f$, y luego en reversa $t \in [T, 1]$ produciendo $\mathcal{T}_b$.
* **Métrica ($d_{FB}$):**
  $$d_{FB}(\mathcal{T}) = \frac{1}{T} \sum_{t=1}^T \|\mathbf{p}_t^f - \mathbf{p}_t^b\|_2$$
* **Regla de Decisión:**
  - $d_{FB} \le \delta_{\text{drift}} \implies \widehat{\text{TP}}$ (invarianza física y temporal).
  - $d_{FB} > \delta_{\text{drift}} \implies \widehat{\text{FP}}$ (absorción espuria por estructuras de fondo/polvo).
  - Pistas detectadas únicamente en reversa $\implies \widehat{\text{FN}}$ (asimetría en la etapa de nacimiento de pistas).

---

### 2.2 Análisis de Clases Latentes Multicriterio (LCA / SQE Extendido)
* **Módulo:** [`src/blast_mot/statistical_estimators/latent_class_analysis.py`](../src/blast_mot/statistical_estimators/latent_class_analysis.py)
* **Principio:** Integra un vector de diagnóstico multivariante $\mathbf{U}_i = [u_{i1}, u_{i2}, u_{i3}, u_{i4}]^T$:
  1. $u_{i1}$: Consistencia balística NIS del EKF ($\chi^2 \le 5.991$).
  2. $u_{i2}$: Unimodalidad morfológica del SQE (GMM sobre $w/h$).
  3. $u_{i3}$: Suavidad angular sin quiebres bruscos ($\Delta\theta \le 1.35\text{ rad}$).
  4. $u_{i4}$: Velocidad cinemáticamente admisible ($v \le 150\text{ m/s}$).
* **Modelo Latente:** Postula tres clases ocultas $C_i \in \{1: \text{Genuina}, 2: \text{Clutter / Polvo}, 3: \text{ID Switch}\}$.
* **Inferencia EM:** Resuelve $P(\mathbf{U}_i \mid C_i = c) = \prod_{m=1}^4 P(u_{im} \mid C_i = c)$ y deriva la probabilidad posterior individual $P(C_i = 1 \mid \mathbf{U}_i)$, permitiendo una integración continua de $\widehat{\text{TP}}$ y $\widehat{\text{FP}}$.

---

### 2.3 Inferencia de Consenso Multimodelo (Algoritmo de Dawid-Skene)
* **Módulo:** [`src/blast_mot/statistical_estimators/dawid_skene.py`](../src/blast_mot/statistical_estimators/dawid_skene.py)
* **Principio:** Confronte probabilísticamente $K$ decisiones de rastreo $\hat{\mathbf{c}}_i \in \{0, 1\}^K$ provenientes de diferentes configuraciones o detectores.
* **Modelo Estocástico:** Modela cada tracker mediante su matriz de transición de error latente $\mathbf{M}^{(k)} \in \mathbb{R}^{2 \times 2}$.
* **Ecuaciones EM:**
  - **Paso E:** $T_{i, c} = P(y_i = c \mid \hat{\mathbf{c}}_i, \mathbf{M}, \boldsymbol{\pi})$.
  - **Paso M:** $\pi_c = \frac{1}{N} \sum_{i=1}^N T_{i, c}, \quad M_{c, c'}^{(k)} = \frac{\sum T_{i,c} \mathbb{I}(\hat{c}_{k,i} = c')}{\sum T_{i, c}}$.
* **Resultado:** Estima la Sensibilidad ($M_{1,1}^{(k)} \to \text{TPR}$) y Especificidad ($M_{0,0}^{(k)} \to \text{TNR}$) sin etiquetas de *ground truth*.

---

### 2.4 Modelos de Ocupación Jerárquica con Falsos Positivos (Royle-Link y Miller)
* **Módulo:** [`src/blast_mot/statistical_estimators/royle_link_miller.py`](../src/blast_mot/statistical_estimators/royle_link_miller.py)
* **Principio:** Particiona el volumen del video en una malla 3D de $I$ vóxeles espaciotemporales $(x, y, t)$ con estado latente de presencia $Z_i \sim \text{Bernoulli}(\psi)$.
* **Probabilidades Condicionales:**
  - $p_{11} = P(Y_{it} = 1 \mid Z_i = 1)$: Sensibilidad del detector.
  - $p_{10} = P(Y_{it} = 1 \mid Z_i = 0)$: Tasa de falsas alarmas en clutter.
* **Verosimilitud de Mezclas Finitas:**
  $$\mathcal{L}(\psi, p_{11}, p_{10} \mid \mathbf{Y}) = \prod_{i=1}^I \left[ \psi \prod_{t=1}^T p_{11}^{Y_{it}} (1 - p_{11})^{1 - Y_{it}} + (1 - \psi) \prod_{t=1}^T p_{10}^{Y_{it}} (1 - p_{10})^{1 - Y_{it}} \right]$$
* **Derivación Analítica Global:**
  $$\widehat{\text{TP}} = I \hat{\psi} \hat{p}_{11}, \quad \widehat{\text{FN}} = I \hat{\psi} (1 - \hat{p}_{11}), \quad \widehat{\text{FP}} = I (1 - \hat{\psi}) \hat{p}_{10}, \quad \widehat{\text{TN}} = I (1 - \hat{\psi}) (1 - \hat{p}_{10})$$

---

### 2.5 Filtrado GM-PHD con Clutter Adaptativo (Random Finite Sets - RFS)
* **Módulo:** [`src/blast_mot/statistical_estimators/gm_phd_clutter.py`](../src/blast_mot/statistical_estimators/gm_phd_clutter.py)
* **Principio:** Modela la nube multiobjetivo y el ruido ambiental como procesos puntuales espaciales de Poisson mediante mezclas gaussianas de primer momento $v_k(\mathbf{x})$.
* **Cotas Analíticas de Clutter:**
  $$\mathbb{E}[\text{FP}] = \int_{\mathcal{Z}} \lambda_c(\mathbf{z}) d\mathbf{z}, \qquad \mathbb{E}[\text{FN}] = \hat{N}_k \cdot (1 - \bar{p}_D)$$

---

## 3. Coeficiente de Correlación de Matthews ($\widehat{\text{MCC}}$)

Debido al desbalance extremo entre el fondo inerte del video y los fragmentos balísticos discretos, el $\widehat{F_1}\text{-Score}$ puede inducir optimismo espurio al omitir los verdaderos negativos. El framework reporta como métrica reina el **Coeficiente de Correlación de Matthews ($\widehat{\text{MCC}}$)**:

$$\widehat{\text{MCC}} = \frac{\widehat{\text{TP}} \times \widehat{\text{TN}} - \widehat{\text{FP}} \times \widehat{\text{FN}}}{\sqrt{(\widehat{\text{TP}} + \widehat{\text{FP}})(\widehat{\text{TP}} + \widehat{\text{FN}})(\widehat{\text{TN}} + \widehat{\text{FP}})(\widehat{\text{TN}} + \widehat{\text{FN}})}}$$

* $\widehat{\text{MCC}} \in [-1, 1]$

---


Este documento describe los métodos implementados, no presenta resultados de referencia.
Para interpretar una corrida concreta, conserva sus entradas, configuración y libro Excel.
