# 🏛️ Arquitectura del Sistema: doom-agent

Este documento detalla la arquitectura de software, los patrones de diseño y el flujo de datos del ecosistema [doom-agent](../README.md).

---

## 1. Visión General y Filosofía de Diseño

El sistema está diseñado bajo principios **SOLID** y una arquitectura en capas desacopladas, lo que permite intercambiar motores de aprendizaje (model-free vs. model-based), escenarios de simulación y baselines de benchmarking sin modificar el bucle de ejecución central.

```mermaid
graph TD
    subgraph "Simulación (ViZDoom)"
        A["ViZDoom Engine (.cfg / .wad)"] --> B["DoomDreamerEnv / Gym Wrappers"]
    end

    subgraph "Preprocesamiento y Espacios"
        B --> C["Preprocesamiento de Frames (RGB/Gray 64x64)"]
        B --> D["Mapeo de Acciones (Universal / Discretas)"]
        B --> E["Reward Shaping Engine"]
    end

    subgraph "Agente y Modelos"
        C & D & E --> F["DreamerV3Agent (Adapter)"]
        F --> G["RSSM (World Model)"]
        G --> H["Actor-Critic (Imagination Rollouts)"]
        F --> I["Replay Buffer / Offline Data"]
    end

    subgraph "Control y Métricas"
        J["Curriculum Manager (Stages 1-5)"] --> B
        F --> K["Callbacks (Video, Checkpoints, WandB, Eval)"]
    end
```

---

## 2. Componentes Principales

### 2.1. Capa de Simulación y Entorno

- **[DoomDreamerEnv](../src/doom_agent/algorithms/dreamer/v3/doom_envs.py)**:
  Envuelve la API de bajo nivel `vizdoom.DoomGame` para satisfacer los requerimientos de DreamerV3.
  - **Preprocesamiento**: Convierte frames de ViZDoom a la resolución configurada en `cfg.agent.obs_shape` ($64 \times 64 \times 3$ o $64 \times 64 \times 1$) utilizando OpenCV con transposición de canales robusta (`robust_transpose`).
  - **Variables de Juego Dinámicas**: Resuelve `KILLCOUNT`/`FRAGCOUNT`, `AMMO2`, `HEALTH`, `POSITION_X` y `POSITION_Y` mediante `get_available_game_variables()`, sin asumir índices posicionales fijos entre distintos `.cfg`, y contabiliza `ammo_consumed` acumulado por episodio.
  - **Frame Skipping**: Soporta saltos configurables (típicamente 4 frames) acumulando la recompensa del simulador.
  - **Reward Shaping**: Modula la recompensa bruta con penalizaciones por pérdida de salud (`health_penalty`), gasto de munición (`ammo_penalty`), bonos por eliminación (`frag_bonus`) e incentivos de desplazamiento neto (`movement_reward`).
- **Espacio de Acciones Canónico y Simetría ([common/actions.py](../src/doom_agent/common/actions.py))**:
  Define `UNIVERSAL_ACTION_VECTORS` (12 acciones discretas sobre 7 botones) como fuente única de verdad compartida entre el entorno, el dataset offline y los adaptadores. La función `build_horizontal_flip_map` deriva automáticamente la permutación de espejo horizontal para cualquier tabla de acciones (*universal*, *deadly corridor*, *defend the center*), duplicando la eficiencia de muestras mediante *Mirror Learning*.
- **`ReplayBuffer` Multi-Entorno ([replay_buffer.py](../src/doom_agent/algorithms/dreamer/v3/replay_buffer.py))**:
  Almacena las transiciones en buffers circulares independientes por entorno `(n_envs, capacity_per_env, ...)`. El muestreo vectorial garantiza que toda secuencia pertenezca a un único entorno en orden cronológico estricto sin cruzar el puntero de escritura `write_pos`.

---

### 2.2. Capa de Modelado y Aprendizaje (DreamerV3)

El agente está encapsulado en [DreamerV3Agent](../src/doom_agent/algorithms/dreamer/v3/agent.py) adaptando `nm512_dreamer` con defaults discretos para ViZDoom (`actor.dist = "onehot"`, `actor.std = "none"`, `imag_gradient = "reinforce"`):

- **RSSM (Recurrent State-Space Model)**:
  Mantiene un estado determinista $h_t$ (mediante un GRU) y un estado estocástico $z_t$ (32 distribuciones categóricas de 32 clases).
- **Aislamiento de Estado Latente**:
  Mantiene `train_state` y `eval_state` independientes para que las evaluaciones periódicas y grabaciones de video no reinicien los estados recurrentes de los entornos paralelos de entrenamiento.
- **Escalado SymLog y Entrenamiento en Imaginación**:
  Transforma señales dispares mediante $\text{symlog}(x) = \text{sign}(x) \ln(|x| + 1)$ y optimiza Actor-Crítico sobre trayectorias latentes imaginadas de horizonte configurable ($\approx 15\text{–}25$ pasos).
- **Behavior Cloning Supervisado (`train_bc_step`)**:
  Entrena simultáneamente el World Model sobre demostraciones expertas y el Actor mediante máxima verosimilitud negativa (`-actor_dist.log_prob(target_actions)`) sobre rasgos latentes desacoplados.

---

### 2.3. Sistema de Currículo Progresivo

Definido en [curriculum.py](../src/doom_agent/algorithms/dreamer/v3/curriculum.py):

- **[Stage](../src/doom_agent/algorithms/dreamer/v3/curriculum.py)**: Modela una etapa pedagógica con dificultad `doom_skill` (1-5), configuración de timesteps, penalizaciones de salud/munición y un umbral opcional `target_reward`.
- **[Curriculum](../src/doom_agent/algorithms/dreamer/v3/curriculum.py)**: Orquesta la progresión a través de etapas (por ejemplo, `DEATHMATCH_CURRICULUM`):
  1. `skill2_warmup`: Dificultad baja, exploración libre y fijación del World Model.
  2. `skill3_intermediate`: Penalización de hambre leve y mayor agresividad de bots.
  3. `skill4_advanced`: Penalizaciones severas por consumo ineficiente de recursos.
  4. `skill5_expert`: Velocidad máxima, esquiva y combate a muerte contra bots expertos.

---

### 2.4. Flujo de Imitación y Behavior Cloning (Offline RL)

Para resolver el problema del inicio en frío (*cold start*) en escenarios abiertos:

```mermaid
sequenceDiagram
    autonumber
    participant Exp as Agente Experto (Arnold / Humano)
    participant Data as OfflineDoomDataset (.npz)
    participant Agent as DreamerV3Agent
    participant Env as ViZDoom Game

    Note over Exp,Data: Fase 1: Recolección Offline
    Exp->>Env: Ejecución de acciones expertas
    Env-->>Exp: Observaciones, rewards, terminales
    Exp->>Data: Almacenamiento en archivos .npz comprimidos

    Note over Data,Agent: Fase 2: Pre-entrenamiento (Behavior Cloning)
    loop N Pasos Offline
        Data->>Agent: Batch de secuencias (Obs, Acción Experta)
        Agent->>Agent: Maximización de verosimilitud de la política (Loss BC)
    end

    Note over Agent,Env: Fase 3: Reinforcement Learning Online
    loop Bucle de Interacción Online
        Agent->>Env: Acción inferida (o imaginada)
        Env-->>Agent: Siguiente observación y recompensa moldeada
        Agent->>Agent: Actualización del World Model y Actor-Critic
    end
```

El módulo [OfflineDoomDataset](../src/doom_agent/data/dataset.py) proporciona un `IterableDataset` de PyTorch que lee chunks `.npz` desde disco, traduce vectores multi-botón de 7 bits al índice discreto exacto/más cercano de `UNIVERSAL_ACTION_VECTORS` y deriva los marcadores `is_first` a partir de todas las fronteras `dones`.

---

## 3. Patrones de Diseño de Software Aplicados

1. **Adapter & Protocol Pattern ([BaseAgent](../src/doom_agent/core/interfaces.py))**:
   - [DreamerV3Agent](../src/doom_agent/algorithms/dreamer/v3/agent.py) adapta `nm512_dreamer` al estándar del proyecto.
   - [DreamerV3Adapter](../src/doom_agent/baselines/dreamer.py), [ArnoldAdapter](../src/doom_agent/baselines/arnold.py), [DFPAdapter](../src/doom_agent/baselines/dfp.py), [SampleFactoryAdapter](../src/doom_agent/baselines/sample_factory.py) y [RandomAdapter](../src/doom_agent/baselines/random_agent.py) implementan el protocolo `BaseAgent` (`select_action(obs, health, ammo, frags) -> universal_7_buttons` y `reset()`).
2. **Single Responsibility (Pipeline de Entrenamiento)**:
   - [train.py](../src/doom_agent/algorithms/dreamer/v3/train.py) actúa como entrypoint ligero de Hydra (`configs/`), delegando la lógica a [CheckpointManager](../src/doom_agent/algorithms/dreamer/v3/checkpoint_manager.py) (rotación automática `keep_last_k`), [BehaviorCloningPretrainer](../src/doom_agent/algorithms/dreamer/v3/pretrainer.py) y [DreamerV3Trainer](../src/doom_agent/algorithms/dreamer/v3/trainer.py).
3. **Strategy Pattern**:
   - Los conjuntos de botones y sus permutaciones de simetría se seleccionan dinámicamente según el escenario activo (*deadly corridor*, *defend the center*, *deathmatch*).
4. **Observer / Callback Pattern**:
   - Los callbacks desacoplados en [callbacks/](../src/doom_agent/algorithms/dreamer/v3/callbacks) gestionan checkpoints, evaluación periódica con estado aislado, métricas locales/TensorBoard/W&B y videos reales e imaginados por el World Model.
