# Entrega 2 — Clasificación de sentimiento en tweets con RNN

Proyecto del curso **Redes Neuronales para Datos Secuenciales** (Universidad del Valle, 2026-2).
Docente: Deisy Chaves Sánchez.

**Integrantes**: Juan Manuel Ampudia · Samuel Arenas Valencia · Nicolás David Córdoba

> **Objetivo de la entrega (20%)**: entrenar y evaluar **dos modelos** sobre el dataset elegido:
> una **RNN sin memoria** (SimpleRNN) y una **RNN con memoria (LSTM o GRU) o un Transformer**,
> y compararlos con el MLP de la Entrega 1.

---

## Índice

1. [Entregables y rúbrica](#1-entregables-y-rúbrica)
2. [Dataset](#2-dataset)
3. [Estado actual del notebook](#3-estado-actual-del-notebook)
4. [Variables listas para los modelos](#4-variables-listas-para-los-modelos)
5. [Pendientes del equipo](#5-pendientes-del-equipo)
6. [Guía para implementar la SimpleRNN](#6-guía-para-implementar-la-simplernn)
7. [Cómo ejecutar](#7-cómo-ejecutar)
8. [Estructura del repositorio](#8-estructura-del-repositorio)

---

## 1. Entregables y rúbrica

| Entregable | Contenido |
|---|---|
| Código | Keras / TensorFlow o PyTorch |
| Reporte técnico | Resumen, introducción, contenido (dataset, arquitectura, ajuste de parámetros, análisis de resultados), conclusiones, bibliografía |
| Presentación (máx. 10 min) | Introducción, condiciones de entrenamiento, evaluación, conclusiones, bibliografía y **demo ejecutable** |

| Presentación | Respuestas | Escritura | Pruebas, análisis y código funcional | Extras |
|:-:|:-:|:-:|:-:|:-:|
| 1.2 | 1.2 | 1.2 | 1.2 | 0.2 |

## 2. Dataset

**Twitter US Airline Sentiment** ([Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)):
14 640 tweets de febrero de 2015 sobre aerolíneas de EE. UU., etiquetados como
`negative`, `neutral` y `positive`. Es un problema **multiclase, many-to-one**: una secuencia
de palabras produce una sola etiqueta.

## 3. Estado actual del notebook

`Entrega2_proyecto_RN.ipynb` tiene completo el **pipeline de datos**. Todavía no tiene modelos.

| # | Sección | Estado | Qué hace |
|---|---|:-:|---|
| 1 | Recopilación de datos | ✅ | Descarga `Tweets.csv` con `kagglehub` → 14 640 × 15 |
| 2 | Análisis y limpieza | ✅ | Conserva `airline_sentiment`, `airline_sentiment_confidence` y `text`; elimina 99 duplicados y filas con confianza < 0.5 → **14 305 filas** |
| 2.5 | Balance de clases | ✅ | negative 9 051 · neutral 2 986 · positive 2 268 (**desbalanceado**, ~63% negativo) |
| 3 | Tokenización | ✅ | `TweetTokenizer` de NLTK (minúsculas, sin `@menciones`, reduce letras repetidas) |
| 4 | Preprocesamiento | ✅ | HTML, emojis → texto, contracciones, solo letras, stopwords **sin quitar negaciones ni intensificadores**, lematización. Genera `processed_text` (para GloVe/RNN) y `text_transformer` (limpieza mínima para BERT) |
| 5 | Partición | ✅ | Estratificada **70/15/15** con `random_state=42` → 10 013 / 2 146 / 2 146. Pesos por clase y por confianza |
| 6.1 | Secuencias y padding | ✅ | `TextVectorization` ajustado **solo con train**; `MAX_LEN = 17` (percentil 99); vocabulario de 7 818 tokens |
| 6.2 | Embeddings GloVe | ✅ | `glove.twitter.27B.100d`; cobertura del 80.3% del vocabulario; `crear_capa_embedding()` reutilizable |
| 6.3 | t-SNE | ✅ | Visualiza grupos semánticos (positivo, negativo, aerolínea) |
| 7 | Comparación | ⬜ | Solo existe el título |

### Observaciones del estado actual

- **Se ejecutó en Google Colab** (las salidas muestran `/root/nltk_data` y la caché de Colab).
  El `.venv` local no tiene `pip` ni TensorFlow, así que no sirve todavía para correr el notebook.
- **La salida de la celda de preprocesamiento está desactualizada**: el código imprime un texto
  distinto al que aparece en la salida. Hay que re-ejecutar el notebook completo antes de entregar.
- **La celda de texto de la sección 6 tiene LaTeX roto** (números duplicados, como "100 100").
  Hay que corregirla antes de entregar.
- **El MLP de la Entrega 1 no está en este notebook.** Para la comparación hay que traerlo
  o, al menos, sus métricas sobre el mismo test set.

## 4. Variables listas para los modelos

Todo lo necesario para entrenar ya existe en memoria después de la sección 6.2:

| Variable | Forma / valor | Uso |
|---|---|---|
| `X_train_seq`, `X_val_seq`, `X_test_seq` | `(N, 17)` enteros, padding con `0` al final | Entrada de SimpleRNN/LSTM/GRU |
| `y_train`, `y_val`, `y_test` | `(N, 3)` one-hot | Con `categorical_crossentropy` |
| `y_*_labels` | `(N,)` enteros 0/1/2 | Métricas de sklearn |
| `etiquetas_clases` | `['negative', 'neutral', 'positive']` | Reportes y matriz de confusión |
| `class_weights_dict` | `{0: 0.53, 1: 1.60, 2: 2.10}` | Compensar el desbalance |
| `pesos_finales_train` | `(10013,)` | Peso por clase **×** confianza de la anotación |
| `crear_capa_embedding(trainable)` | capa `Embedding` GloVe 100d, `mask_zero=True` | Primera capa de cualquier modelo |
| `VOCAB_SIZE`, `EMBEDDING_DIM`, `MAX_LEN` | 7 818 · 100 · 17 | Dimensiones |
| `orig_test` | tweets originales | Análisis de errores y demo |
| `raw_train/val/test` | texto con limpieza mínima | Solo para el Transformer |

## 5. Pendientes del equipo

- [ ] **Modelo 1 — SimpleRNN (RNN sin memoria)** → Nicolás. Ver la [guía](#6-guía-para-implementar-la-simplernn).
- [ ] **Modelo 2 — LSTM o GRU, o Transformer** (por ejemplo, DistilBERT con `raw_*`).
- [ ] **Sección 7 — Comparación**: MLP (E1) vs SimpleRNN vs modelo con memoria, sobre el **mismo test set**.
- [ ] Re-ejecutar el notebook completo de principio a fin y corregir el markdown de la sección 6.
- [ ] Reporte técnico con todas las secciones exigidas.
- [ ] Presentación de 10 min con demo (predecir el sentimiento de un tweet escrito en vivo).

---

## 6. Guía para implementar la SimpleRNN

> Esta guía explica **qué** construir y **por qué**. El código va en el notebook cuando decidas implementarlo.

### 6.1 Qué es y dónde encaja

La SimpleRNN es una RNN **many-to-one** (clase 5): recorre los 17 pasos de tiempo del tweet,
actualiza `hₜ = tanh(W_xh·xₜ + W_hh·hₜ₋₁ + b)` y usa el **último estado oculto** como resumen
de todo el tweet. Ese vector pasa a una capa `Dense` con softmax de 3 neuronas.

```
tokens (17) → Embedding GloVe (17×100) → SimpleRNN(units) → [Dropout] → Dense(3, softmax)
```

### 6.2 Decisiones de diseño y su justificación

| Decisión | Recomendación | Por qué (clase) |
|---|---|---|
| Capa de entrada | `crear_capa_embedding(trainable=False)` | Reutiliza GloVe. Con 10k tweets, entrenar los embeddings desde el inicio sobreajusta (clase 6, transfer learning) |
| Máscara | Mantener `mask_zero=True` | El padding está **al final**. Sin máscara, la RNN procesa varios ceros después del tweet y el último estado se "lava" |
| Unidades | Probar 32, 64 y 128 | Capacidad vs sobreajuste |
| Activación | `tanh` (por defecto) | Centrada en cero; ReLU en RNN arriesga gradientes que explotan (clase 6) |
| Salida | `Dense(3, activation='softmax')` | Multiclase (clase 4) |
| Pérdida | `categorical_crossentropy` | Las etiquetas están en one-hot |
| Optimizador | `Adam(learning_rate=1e-3, clipnorm=1.0)` | Adam es el estándar en RNN; **gradient clipping** controla el gradiente que explota (clases 5 y 6) |
| Regularización | `dropout` / `recurrent_dropout` de 0.1–0.3 y `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)` | Recurrent dropout no rompe la memoria (clase 6) |
| Desbalance | `sample_weight=pesos_finales_train` | Ya incluye el peso por clase y la confianza |
| Métrica principal | **F1 macro** (además de accuracy) | Con 63% de negativos, la accuracy engaña: predecir siempre "negative" ya da ~63% |

> ⚠️ **No pases `class_weight` y `sample_weight` al mismo tiempo**: Keras los multiplica y
> el peso por clase se aplicaría dos veces. `pesos_finales_train` ya lo contiene.

### 6.3 Experimentos sugeridos (para la sección "ajuste de parámetros")

La rúbrica premia el **análisis**, no solo el número final. Cambia **una variable a la vez**
y registra los resultados en una tabla:

1. **Línea base**: SimpleRNN(64), embeddings congelados, sin dropout.
2. **Unidades**: 32 / 64 / 128.
3. **Regularización**: `dropout` y `recurrent_dropout` en 0.1 / 0.2 / 0.3.
4. **Embeddings**: congelados vs `trainable=True` (o dos fases: entrenar congelado y luego
   ajustar con una tasa baja, 1e-4).
5. **Extras (suman en la rúbrica)**: SimpleRNN **bidireccional** y/o **apilada**
   (`return_sequences=True` en la primera capa) — clase GRU.

Tabla sugerida para el reporte:

| Exp | Unidades | Dropout | Embeddings | Épocas (early stop) | Val loss | Val F1 macro | Test F1 macro | Parámetros | Tiempo |
|---|---|---|---|---|---|---|---|---|---|

### 6.4 Evaluación (lo que debe aparecer en el reporte)

- **Curvas de entrenamiento**: loss y accuracy de train vs val por época (clase 4: lectura de curvas).
- **`classification_report`** de sklearn sobre `X_test_seq` con `etiquetas_clases`.
- **Matriz de confusión** normalizada. Lo esperable: confusión entre `neutral` y las otras dos clases.
- **Análisis de errores**: mostrar algunos tweets de `orig_test` mal clasificados y explicar
  por qué (sarcasmo, negaciones, palabras fuera de GloVe como `flightled`).
- **Número de parámetros** (`model.summary()`), separando los entrenables de los congelados.

### 6.5 Qué esperar y cómo explicarlo

- Los tweets son **cortos** (promedio de 9 palabras y máximo de 17 tras el padding). El gradiente
  que se desvanece pesa menos que en secuencias largas, así que la SimpleRNN puede quedar **cerca**
  de la LSTM/GRU. Si pasa, **no es un error**: es un hallazgo que se explica con la teoría (clase 7).
- Frente al MLP de la Entrega 1, la RNN **conserva el orden** ("not good" ≠ "good, not"):
  ese es el argumento central de la comparación (clase 4 vs clase 5).
- Si la curva de validación oscila mucho, baja la tasa de aprendizaje. Si la pérdida explota o
  aparece NaN, revisa el clipping (clase 4: casos de curvas de pérdida).

### 6.6 Reproducibilidad

- Llama a `set_global_determinism(42)` antes de construir cada modelo.
- No vuelvas a partir los datos ni a ajustar el `vectorizer`: usa las variables existentes.
- Guarda el mejor modelo (`model.save('simplernn_best.keras')`) para la demo.

## 7. Cómo ejecutar

**Recomendado: Google Colab** (como se ejecutó hasta ahora; GPU opcional).

1. Subir `Entrega2_proyecto_RN.ipynb` a Colab.
2. Ejecutar la celda de instalación (`kagglehub`, `contractions`, `emoji`).
3. Ejecutar todo en orden. La sección 6.2 descarga GloVe Twitter (~1.5 GB comprimido) la primera vez.

**Local** (opcional): el `.venv` actual no tiene `pip` ni TensorFlow. Habría que recrearlo e instalar
`tensorflow`, `pandas`, `numpy`, `scikit-learn`, `nltk`, `matplotlib`, `seaborn`, `kagglehub`,
`contractions` y `emoji`.

## 8. Estructura del repositorio

```
entrega_2/
├── Entrega2_proyecto_RN.ipynb   # Notebook principal
├── README.md                    # Este archivo: estado y plan
├── CLAUDE.md                    # Resumen de cada clase del curso
└── docs/
    ├── EnunciadoProyectoRedesNeuronales2026-2.pdf
    ├── clase_1 … clase7, claseGRU, claseAttentionTransformer (.pdf)
    └── Parcial 1 (.pdf)
```
