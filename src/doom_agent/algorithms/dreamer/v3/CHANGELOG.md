# DreamerV3 Technical Changelog

Este documento detalla todas las mejoras y correcciones realizadas en la implementación de DreamerV3 para VizDoom.

## 1. Correcciones de Arquitectura y Carga

### [Fix] Mapeo de `num_actions`
*   **Cambio**: Se añadió explícitamente `num_actions` a la configuración del agente en `train.py` y `visualize.py`.
*   **Por qué**: La biblioteca interna `nm512_dreamer` utiliza la clave `num_actions` para definir la dimensión de salida del actor y el modelo de mundo. Sin esto, el script fallaba con un `KeyError`.
*   **Código**:
    ```python
    agent_config = {
        'action_dim': len(actions),
        'num_actions': len(actions), # Requerido por el WorldModel interno
        # ...
    }
    ```

### [Fix] Carga Robusta de Checkpoints (Namespaces de `torch.compile`)
*   **Cambio**: Implementación de mapeo recursivo de llaves en `agent.py:load()`.
*   **Por qué**: Al entrenar con `torch.compile`, PyTorch añade el prefijo `_orig_mod.` a todas las capas. Si intentamos cargar ese archivo en un agente no compilado (o viceversa), ocurre un error de "Missing/Unexpected keys". El nuevo cargador limpia los nombres y los empareja dinámicamente.
*   **Código**:
    ```python
    model_keys = self.agent.state_dict().keys()
    clean_to_model = {k.replace("_orig_mod.", ""): k for k in model_keys}
    
    final_state_dict = {}
    for k, v in checkpoint_state_dict.items():
        clean_name = k.replace("_orig_mod.", "")
        if clean_name in clean_to_model:
            final_state_dict[clean_to_model[clean_name]] = v
    ```

---

## 2. Optimización del Comportamiento (Reward Shaping)

### [Improvement] Penalización por Desperdicio de Munición
*   **Cambio**: Aumento drástico de `ammo_penalty` (de 0.03 a 0.20 en Expert).
*   **Por qué**: El agente se quedaba "disparando a la pared". Al disparar sin criterio, encontraba recompensas de forma aleatoria. Con una penalización alta, el agente aprende que cada bala fallada es un error costoso, forzándolo a buscar enemigos antes de apretar el gatillo.

### [Improvement] Penalización por Daño Recibido
*   **Cambio**: Aumento de `health_penalty` a 0.50 en etapas avanzadas.
*   **Por qué**: Incentiva al agente a usar movimientos laterales (strafing) y cobertura. Si el coste de ser golpeado es alto, la supervivencia se convierte en la prioridad #1.

---

## 3. Estrategia de Exploración Activa

### [Feature] Integración de `Plan2Explore`
*   **Cambio**: Cambio de `expl_behavior` de 'greedy' a 'plan2explore' y configuración de `expl_until: 500k`.
*   **Por qué**: El agente tendía a volverse "conservador" muy rápido. `Plan2Explore` genera una curiosidad intrínseca basada en el desacuerdo del modelo (disagreement). El agente busca activamente situaciones que su modelo de mundo aún no sabe predecir bien.
*   **Código**:
    ```python
    'expl_behavior': 'plan2explore',
    'expl_until': 500_000, # Fase de descubrimiento puro
    ```

---

## 4. Rendimiento y Hardware

### [Optimization] Incremento del Training Ratio
*   **Cambio**: Ajuste de `train_ratio` a 1024 (o `train_every: 64`).
*   **Por qué**: Aprovecha el gran VRAM de GPUs como la RTX 6000 Ada. Al entrenar con más frecuencia y mayor intensidad, el agente procesa más "imaginación" por cada paso real, acelerando la convergencia.

### [Optimization] Estabilización de ETA (EMA)
*   **Cambio**: Implementación de Media Móvil Exponencial (EMA) para el cálculo de FPS.
*   **Por qué**: El FPS de Dreamer fluctúa mucho entre las fases de recolección y entrenamiento. El EMA suaviza estas variaciones para dar una estimación de tiempo de finalización realista y estable.
*   **Código**:
    ```python
    alpha = 0.3
    self.ema_fps = alpha * current_fps + (1 - alpha) * self.ema_fps
    ```

---

## 5. Herramientas de Visualización

### [New] Script `visualize.py`
*   **Cambio**: Creación de un entorno de inferencia en tiempo real optimizado.
*   **Por qué**: Permite depurar el comportamiento del agente "en vivo", detectar errores tácticos (como disparar a paredes) y verificar que el cargador de checkpoints funciona correctamente.
*   **Feature**: Auto-detección del último checkpoint experto disponible.

---

## 6. Mejoras Visuales y de Datos (High-Fidelity)

### [Fix] Estabilización de Video (PIL.Image Crash)
*   **Cambio**: Implementación de `robust_transpose` en `doom_envs.py`.
*   **Por qué**: El sistema a veces intentaba procesar imágenes con dimensiones intercambiadas (320x3x240 en lugar de 320x240x3), lo que causaba un error fatal en Pillow. El nuevo helper asegura que el formato siempre sea `(H, W, C)` antes de guardarlo.

### [Feature] Aumento por Simetría (Mirror Learning)
*   **Cambio**: Integración de `horizontal_flip` en el `ReplayBuffer` y re-mapeo de acciones en `train.py`.
*   **Por qué**: Duplica la eficiencia de los datos al permitir que el agente aprenda simultáneamente de situaciones "reales" y sus versiones espejo. Se ajustan automáticamente los giros (izquierda <-> derecha) para que la lógica de combate sea consistente.

### [Feature] Videos de "Sueños" (Imagination Logging)
*   **Cambio**: Nueva callback `ImaginationVideoCallback`.
*   **Por qué**: Permite visualizar la arquitectura de "sueño" de DreamerV3 en TensorBoard. Muestra la secuencia real, la predicción del modelo de mundo y el mapa de error, permitiendo diagnosticar si el agente está "alucinando" o si entiende bien su entorno.

### [Feature] Analítica de Gameplay Detallada
*   **Cambio**: Registro de `frags`, `health` y `ammo` por episodio.
*   **Por qué**: En lugar de ver solo una curva de recompensa genérica, ahora podemos ver curvas de precisión (frags), supervivencia (salud restante) y eficiencia (munición consumida), facilitando el tuneo de recompensas.

---

## 7. Refactorización del Directorio de Algoritmos

### [Refactor] Reorganización Jerárquica
*   **Cambio**: Agrupación de todas las versiones de algoritmos en familias (`ppo/`, `a2c/`, `dqn/`, `dreamer/`).
*   **Por qué**: Mejora la navegabilidad del proyecto. DreamerV3 ahora reside en `src/doom_agent/algorithms/dreamer/v3/`.
*   **Compatibilidad**: Se actualizaron todas las importaciones internas y la lógica de rutas en los tests (`parents[5]`) para asegurar que el sistema siga siendo funcional tras el cambio de profundidad de directorios.

---

## 7. Análisis de Resultados y Versionado (W&B)

### [Feature] Exportador de Métricas (`export_results.py`)
*   **Cambio**: Herramienta para descargar historial (CSV) y resúmenes (JSON) de W&B.
*   **Por qué**: Permite versionar los logros del agente directamente en el repositorio, creando un historial de "Récords" en **`RESULTS.md`**.
*   **Mejora**: Implementación de **Muestreo (Sampling)** para evitar bloqueos en el hilo principal con carreras de millones de pasos.

### [Feature] Descarga Forzada de Modelos
*   **Cambio**: `download_model.py` ahora elimina versiones locales previas antes de bajar la nueva.
*   **Por qué**: Garantiza que el usuario siempre visualice el modelo más reciente (fresco de la nube) sin riesgo de cargar un checkpoint antiguo por error.

---

## 8. Optimización del Comportamiento (Anti-Camping & Anti-Stuck)

### [Feature] Sistema de Hambre (Hunger)
*   **Cambio**: Configuración de `living_reward` negativo progresivo en `curriculum.py`.
*   **Por qué**: Elimina la pasividad. El agente ahora "muere de hambre" (pierde puntos) si no combate, forzándolo a buscar enemigos activamente en zonas de peligro.

### [Feature] Recompensa por Desplazamiento Neto y Penalización por Estancamiento
*   **Cambio**: Implementación de un buffer de 20 pasos de posición en `DoomDreamerEnv`.
*   **Detección de Atascos**: Si la posición neta no cambia significativamente en 20 pasos (choque con pared), se aplica una penalización.
*   **Premio Real**: Se recompensa el alejamiento real del punto de origen, no la vibración o movimientos micro-oscilatorios.

### [Fix] Auto-Detección de Arquitectura en Visualizador
*   **Cambio**: `visualize.py` ahora escanea el `state_dict` para detectar automáticamente el tamaño del RSSM (`dyn_deter`).
*   **Por qué**: Permite visualizar modelos escalados (1024 unidades) y modelos estándar (512 unidades) con el mismo script sin cambiar parámetros manuales.

---

## 9. Auditoría Integral de Correctitud, BC y Benchmarking

### [Fix] `ReplayBuffer` Multi-Entorno Sin Interleaving
*   **Cambio**: Reescritura de `replay_buffer.py` con buffers circulares separados por entorno `(n_envs, capacity_per_env, ...)` y `add(..., env_idx=i)`.
*   **Por qué**: Con `n_envs > 1`, insertar pasos intercalados en un buffer lineal provocaba que cada secuencia mezclara frames de distintos entornos y cruzara el puntero circular al llenarse, degradando el RSSM.

### [Fix] Actor Discreto Nativo (`onehot` + `reinforce`) y Aislamiento de `eval_state`
*   **Cambio**: Configuración explícita de `actor: {dist: onehot, std: none}` e `imag_gradient: reinforce` en `agent.py`, `dreamer_v3.yaml` y `h200.yaml`; separación de `train_state` y `eval_state`.
*   **Por qué**: NM512 hereda por defecto la configuración continua de DMC (`normal` + `dynamics`). Además, `EvalCallback` y `VideoRecorderCallback` sobrescribían el estado RNN de entrenamiento durante la evaluación.

### [Fix] Pipeline Real de *Behavior Cloning* y Acciones Canónicas
*   **Cambio**: Creación de `doom_agent/common/actions.py`, mapeo vectorial de los 7 botones de Arnold a las 12 acciones universales, derivación completa de `is_first` desde `dones` en `OfflineDoomDataset`, y método supervisado `DreamerV3Agent.train_bc_step`.
*   **Por qué**: `np.argmax` desalineaba las acciones de Arnold respecto a `universal_actions()`, ignoraba fronteras de episodio internas y `train_step` no optimizaba una pérdida supervisada de BC.

### [Fix] Bucle de Entrenamiento, Callbacks, Configs y Adaptadores SOTA
*   **Cambio**: Salida correcta del `while` en transición dinámica de currículo; triggers por umbral para checkpoints y videos; `seed_everything` y `obs_shape` propagados; `GameVariable` por nombre y `ammo_consumed` real en `DoomDreamerEnv`; `ImaginationVideoCallback` conectado a `predict_imagination_video`; `MetricsCallback` independiente de W&B y con batching; `# @package _global_` en `rtx5090.yaml`; parche versionado `patches/nm512_dreamer.patch` en `setup_cloud.sh`; `DreamerV3Adapter` real y `SampleFactoryAdapter` corregido a 6 ramas + LSTM `2 * rnn_size`; `pyproject.toml` añadido.
