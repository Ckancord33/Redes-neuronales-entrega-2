# CLAUDE.md — Redes Neuronales para Datos Secuenciales (Univalle 2026-2)

Contexto para retomar el proyecto y repasar el curso. Docente: Deisy Chaves.
Las diapositivas originales están en `docs/`. El estado del proyecto está en `README.md`.

## Contexto del proyecto

- **Entrega 2 (20%)**: entrenar y evaluar **dos modelos** sobre el mismo dataset:
  una **RNN sin memoria** (SimpleRNN) y una **RNN con memoria (LSTM o GRU) o un Transformer**.
- **Dataset**: Twitter US Airline Sentiment (14 640 tweets, 3 clases: negative / neutral / positive).
- **Entregables**: código (Keras/TensorFlow o PyTorch), reporte técnico (resumen, introducción,
  contenido, conclusiones, bibliografía) y presentación de máximo 10 min con **demo ejecutable**.
- **Rúbrica**: presentación 1.2 · respuestas 1.2 · escritura 1.2 · pruebas, análisis y código funcional 1.2 · extras 0.2.
- **Responsabilidad de Nicolás**: el modelo **SimpleRNN** (RNN sin memoria).
- **Notebook principal**: `Entrega2_proyecto_RN.ipynb` (se ejecutó en Google Colab).

### Reglas de trabajo para Claude en este repo

- No escribir código en el notebook salvo que el usuario lo pida explícitamente.
- Mantener la partición, las semillas y las variables existentes: el test set debe ser
  idéntico al de la Entrega 1 para poder comparar.
- Documentación en español neutro.

---

## Resumen por clase

### Clase 1 — Introducción (`clase_1-1.pdf`)

- **IA ⊃ Machine Learning ⊃ Redes neuronales ⊃ Deep Learning.**
- Tipos de aprendizaje: **supervisado** (datos etiquetados), **no supervisado** (clustering),
  **por refuerzo** (maximizar recompensa acumulada).
- **Pipeline de ML**: definir el problema → recolectar datos → preparar (limpieza, faltantes,
  normalización, desbalance) → elegir modelo → entrenar → evaluar → ajustar.
- **Evaluación**: holdout (train/test, p. ej. 70/30), train/val/test (validación para elegir
  hiperparámetros) y **validación cruzada k-fold** (5 o 10) cuando hay pocos datos.
- **Matriz de confusión** (TP, TN, FP, FN) y métricas:
  - Accuracy = (TP+TN)/(TP+TN+FP+FN)
  - Precision = TP/(TP+FP) — de lo que predije positivo, cuánto era positivo.
  - Recall = TP/(TP+FN) — de los positivos reales, cuántos encontré.
  - F1 = 2·P·R/(P+R)
- **Neurona artificial**: entradas `x`, pesos `w`, bias `b`, suma ponderada `z = Σ wᵢxᵢ + b`,
  salida `ŷ = σ(z)`.
- **Funciones de activación**: identidad (regresión), escalón (clasificación binaria dura),
  sigmoide (0..1, probabilidad), tanh (-1..1, centrada en cero), ReLU `max(0, z)` (eficiente).
  Sin activación no lineal, la red solo aprende fronteras lineales sin importar cuántas capas tenga.
- **Ética en IA** (5 pilares): equidad, robustez, explicabilidad, transparencia, privacidad.

### Clase 2 — Perceptrón y redes de una y varias capas (`clase_2_...pdf`)

- **Perceptrón** (Rosenblatt, 1957): la red más simple; con activación escalón.
- Ejemplos con parámetros que implementan AND y OR.
- **Regla de aprendizaje del perceptrón**: `Δwᵢ = η (t − ŷ) xᵢ`, `wᵢ ← wᵢ + Δwᵢ`.
  Solo cambia pesos si hay error. Una pasada completa por los datos es una **época**.
- Método de corrección de errores: si predice 0 y debía ser 1, suma la entrada a los pesos;
  si predice 1 y debía ser 0, la resta. Ejemplo resuelto paso a paso para OR.
- **Descenso de gradiente** con error cuadrático: `Δwᵢ = η (y − g(in)) g'(in) xᵢ`
  (para sigmoide `g' = g(1−g)`). Versión estocástica: ejemplos aleatorios.
- Efecto de la tasa de aprendizaje `η` (pequeña = lenta; grande = oscila).
- **Limitación** (Minsky y Papert, 1969): el perceptrón solo representa funciones
  **linealmente separables**; XOR no lo es.
- **MLP**: añadir capas ocultas permite representar funciones no lineales. Red totalmente conectada.

### Clase 3 — Backpropagation (`clase_3_backpropagation-1.pdf`)

- Dos fases: **paso hacia adelante** (calcular salida y pérdida) y **paso hacia atrás**
  (calcular gradientes con la regla de la cadena y actualizar).
- **Loss** = error de una muestra; **cost** = promedio de las pérdidas en el dataset.
- Gradiente = dirección de máximo ascenso; se avanza en sentido contrario:
  `w ← w − η ∂L/∂w`. Importan la tasa de aprendizaje y la inicialización (mínimos locales).
- Ejemplos numéricos resueltos: una neurona (x=0.5, y=1.5, w=0.3, b=0.1, η=0.1, sigmoide)
  y dos neuronas en cadena.
- **Limitaciones**: calidad de datos, tiempo de entrenamiento, costo matricial,
  **gradiente que se desvanece** (vanishing) y **gradiente que explota** (exploding).

### Clase 4 — Estrategias de implementación y evaluación del MLP (`clase4-1.pdf`)

- **Activaciones**: sigmoide (salida binaria; satura y desvanece gradiente), softmax
  (salida multiclase, suma 1), tanh (capas ocultas), ReLU (rápida; neuronas "muertas"),
  Leaky ReLU (pendiente pequeña en negativos).
- **Pérdidas**:
  - Regresión: MSE (penaliza errores grandes, sensible a atípicos), MAE, Huber, Quantile.
  - Clasificación: binary cross-entropy, categorical cross-entropy (multiclase con softmax).
- **Regularización**: L1/L2 sobre pesos, **dropout** (0.2–0.5), **early stopping**
  (paciencia típica de 5 a 10 épocas).
- **Optimizadores**: GD, SGD, mini-batch SGD, momentum, AdaGrad (datos dispersos / NLP),
  RMSProp (recomendado para RNN), **Adam** (tasa adaptativa por parámetro; elección por defecto).
- **Lectura de curvas de pérdida**: oscilaciones → tasa alta o datos malos; pérdida que explota
  → tasa alta, atípicos o NaN; train baja y val sube → **sobreajuste**.
- **Pérdida vs métrica**: la pérdida guía el entrenamiento; la métrica solo lo evalúa.
- **Representación de texto I**: tokenización (cuidado con URLs, hashtags, contracciones),
  preprocesamiento, **multi-hot**, **bolsa de palabras (BoW)**, **TF-IDF**.
  Limitación común: ignoran el orden ("not good" = "good, not") y generan vectores grandes y dispersos.
- Ejemplo: clasificación de reseñas IMDB con MLP (10 000 palabras más frecuentes, multi-hot).

### Clase 5 — RNN y Backpropagation Through Time (`clase5_...pdf`)

- **Datos secuenciales**: cada elemento depende de los anteriores (texto, series de tiempo, audio).
  El MLP no tiene memoria del orden.
- **RNN**: un ciclo que conserva un **estado oculto** entre pasos de tiempo.
  - `hₜ = tanh(W_xh·xₜ + W_hh·hₜ₋₁ + b_h)`
  - `yₜ = φ(W_hy·hₜ + b_y)`
  - **Los mismos pesos** se comparten en todos los pasos de tiempo (red "desenrollada").
- Ejercicio: X=[2,3,5], h₀=0, Wx=0.5, Wh=0.3, b=0.2, tanh → h₁=0.833, h₂=0.960, h₃=0.995.
- **Tipos**: one-to-one, one-to-many (subtitulado de imágenes),
  **many-to-one (clasificación de sentimiento: nuestro caso)**, many-to-many (traducción, pronóstico).
- **BPTT**: el gradiente se acumula sumando las contribuciones de todos los pasos de tiempo;
  contiene productos repetidos de `W_hh` y derivadas de tanh.
- **Problemas**: vanishing gradient (no aprende dependencias largas), exploding gradient (NaN, divergencia),
  alto costo de memoria y mínimos locales.
- **Soluciones**: **gradient clipping** (solo para exploding) y **truncated BPTT**.

### Clase 6 — Implementación y evaluación de RNN (`clase6_clean-1.pdf`)

- Ciclo de entrenamiento: épocas → lotes → forward → pérdida → BPTT → actualización.
- **Activaciones en RNN**: tanh (estado oculto por defecto); ReLU (riesgo de explosión);
  sigmoide (derivada máxima de 0.25, desvanece rápido); softmax en la salida multiclase;
  lineal en la salida de regresión.
- **Regularización en RNN**:
  - Dropout estándar en las conexiones recurrentes rompe la memoria.
  - **Recurrent dropout**: misma máscara en todos los pasos de una secuencia.
  - Tasas típicas de 0.1 a 0.5: empezar con 0.1–0.2 y subir si hay sobreajuste.
  - L1/L2 y `EarlyStopping(monitor="val_loss", patience=...)`.
- **Optimización**: Adam/RMSProp; inicialización **Glorot/Xavier** (tanh/sigmoide) o **He** (ReLU);
  **gradient clipping** con umbral típico de 1.0 a 5.0; **Layer Normalization** mejor que
  Batch Normalization en RNN.
- **Representación de texto II**: **word embeddings** densos (50–300 dim): Word2Vec, **GloVe**
  (coocurrencias globales), fastText (n-gramas de caracteres).
- **Métricas para clasificación de secuencias**: accuracy, precision, recall, F1; en multiclase,
  **macro-average** (cada clase pesa igual, clave con desbalance) vs weighted/micro.
  Para pronóstico: MAE, MSE, RMSE, MAPE.
- **SimpleRNN en Keras**: `units`, `activation`, `return_sequences`. Entrada 3D
  `(batch_size, time_steps, features)`. Arquitectura típica: **Embedding → SimpleRNN → Dense**.
  Compilar (optimizador, pérdida, métricas), entrenar con `fit` y graficar curvas de pérdida.
- Ejercicio 4: comparar MLP y SimpleRNN en una serie de tiempo de temperatura.

### Clase 7 — LSTM (`clase7_LSTM_clean-1.pdf`)

- Motivación: la RNN simple olvida dependencias lejanas
  ("The clouds in the city are … because the early rain").
- **LSTM** (Hochreiter y Schmidhuber, 1997): **estado de celda `Cₜ`** (memoria a largo plazo con
  interacciones casi lineales) y **compuertas** sigmoides que regulan el flujo:
  - Olvido: `fₜ = σ(W_f[hₜ₋₁, xₜ] + b_f)`
  - Entrada: `iₜ = σ(W_i[hₜ₋₁, xₜ] + b_i)`; candidato `C̃ₜ = tanh(W_C[hₜ₋₁, xₜ] + b_C)`
  - Celda: `Cₜ = fₜ * Cₜ₋₁ + iₜ * C̃ₜ`
  - Salida: `oₜ = σ(W_o[hₜ₋₁, xₜ] + b_o)`; `hₜ = oₜ * tanh(Cₜ)`
- Ejercicio numérico de una celda LSTM de 2 unidades.
- Keras: `LSTM(units, activation='tanh', recurrent_activation='sigmoid')`.

### Clase GRU — GRU, RNN apiladas y bidireccionales (`claseGRU_clean-1.pdf`)

- **GRU** (Cho et al., 2014): sin estado de celda separado y con solo dos compuertas:
  - Actualización: `zₜ = σ(W_z xₜ + U_z hₜ₋₁ + b_z)`
  - Reinicio: `rₜ = σ(W_r xₜ + U_r hₜ₋₁ + b_r)`
  - Candidato: `h̃ₜ = tanh(W_h xₜ + U_h (rₜ ⊙ hₜ₋₁) + b_h)`
  - Nuevo estado: `hₜ = (1 − zₜ) ⊙ h̃ₜ + zₜ ⊙ hₜ₋₁`
- **LSTM vs GRU**: GRU tiene menos parámetros, es más rápida y usa menos memoria; el desempeño
  suele ser equivalente. GRU conviene con pocos datos o si importa la velocidad; LSTM, en tareas muy complejas.
- **RNN apiladas**: `return_sequences=True` en todas las capas recurrentes menos la última.
  Aportan representación jerárquica, pero aumentan costo y sobreajuste; normalmente bastan 2 o 3 capas.
- **Bidireccionales**: `Bidirectional(layer)` procesa la secuencia hacia adelante y hacia atrás
  y concatena los resultados (`merge_mode='concat'`). Aprovecha el contexto futuro.

### Clase Atención y Transformers (`claseAttentionTransformer_clean-1.pdf`)

- Limitación de seq2seq encoder-decoder: todo se comprime en un único vector de contexto `c`.
- **Atención** (Bahdanau, 2014): el decoder pondera todos los estados del encoder con
  puntajes de atención que aprende.
- **Self-attention**: cada token se re-representa como suma ponderada de los demás → vectores contextuales.
- **Query / Key / Value** (analogía con un buscador). **Scaled dot-product**:
  `Attention(Q,K,V) = softmax(QKᵀ/√d_k)·V`.
- **Multi-head attention**: varias atenciones en subespacios independientes, concatenadas.
- **Transformer** ("Attention Is All You Need"): atención + feed-forward por posición
  + codificación posicional; procesa la secuencia en paralelo (sin recurrencia).
- **BERT**: encoder Transformer bidireccional preentrenado y ajustable a tareas como sentimiento.
- **Transfer learning** (congelar capas, reemplazar la salida, entrenar la cabeza) vs
  **fine-tuning** (reentrenar gran parte de la red con una tasa baja).

### Parcial 1 — Temas evaluados

Parámetros aprendibles (pesos y bias), ML clásico vs deep learning con pocos datos tabulares,
MLP sin activación = transformación lineal, cálculo manual de un perceptrón, activación de salida
según la tarea (escalón/AND, sigmoide/binaria, identidad/regresión, softmax/multiclase),
backpropagation como regla de la cadena, efecto de la tasa de aprendizaje, momentum, Adam,
sobreajuste (99% train vs 65% val), explicabilidad y diseño completo de un MLP
(capas, activaciones, pérdida, número de parámetros).
