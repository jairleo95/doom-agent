# 🗺️ Arquitectura y Roadmap To-Be: Siguiente Generación de Algoritmos RL en `doom-agent`

Este documento define el diseño **To-Be** para expandir [doom-agent](../README.md) más allá de DreamerV3 (2023) hacia los algoritmos más recientes de **Aprendizaje por Refuerzo visual con acciones discretas (2024–2026)**, manteniendo compatibilidad total con la arquitectura SOLID actual (`BaseAgent`, Hydra `configs/`, `ReplayBuffer` multi-entorno y `ScientificBenchmark`).

---

## 1. Visión y Objetivo Científico (As-Is → To-Be)

- **Estado Actual (*As-Is*)**: Plataforma estable y reproducible centrada en **DreamerV3** (actor `onehot`+`reinforce`, *Behavior Cloning* supervisado, currículo dinámico y buffer multi-entorno) evaluada frente a baselines históricos (*Intel DFP 2016*, *Arnold 2017*, *Sample Factory 2022*).
- **Estado Objetivo (*To-Be*)**: Benchmark multi-paradigma de última generación en **ViZDoom 3D** que responda con rigor estadístico a dos preguntas:
  1. **Techo de combate**: ¿qué familia alcanza mayor K/D y Frags en *Deathmatch* a igualdad de observaciones y presupuesto de cómputo?
  2. **Eficiencia de muestra (*Sample Efficiency*)**: ¿cuántas interacciones de simulador ($100\text{k} \to 5\text{M}$) requiere cada paradigma (World Models con RNN vs SSM vs Transformer vs Difusión vs Model-Free paralelo) para dominar el combate 3D?

```mermaid
flowchart TD
    subgraph "Capa Común (Ya implementada)"
        ENV["DoomDreamerEnv + Vector Obs (Health, Ammo, Armor)"]
        ACT["core/actions.py (Universal 12+ acciones & Mirror Flip)"]
        DATA["data/dataset.py (Offline Expert Replays: Arnold + SF)"]
        CFG["configs/ (Hydra: agent/, scenario/, hardware/)"]
    end

    subgraph "Motores de Aprendizaje (To-Be)"
        D3["Fase 1: DreamerV3.1\n(Multimodal MLP + Soft BC→RL)"]
        PQN["Fase 2: PQN + V-SimBa (2024–2025)\n(Model-Free Q-Learning paralelo sin buffer)"]
        WM["Fase 3: R2I (SSM/Mamba) & TWISTER (Transformer + AC-CPC)"]
        GEN["Fase 4: IQL Discreto, DIAMOND (Difusión) & Dreamer 4"]
    end

    subgraph "Evaluación Unificada"
        PROTO["core/interfaces.py (BaseAgent Protocol)"]
        BENCH["ScientificBenchmark\n(Multi-seed, Multi-map, Sample Efficiency Curves)"]
    end

    ENV & ACT & CFG --> D3 & PQN & WM & GEN
    DATA --> D3 & WM & GEN
    D3 & PQN & WM & GEN --> PROTO --> BENCH
```

---

## 2. Extensiones de Estructura de Carpetas (To-Be)

Sin romper el diseño actual, cada nuevo algoritmo se agrega como módulo autocontenido (principio **Open/Closed**):

```text
configs/
├── agent/
│   ├── dreamer_v3.yaml          # Existente (extender con encoder.mlp_keys y bc_decay)
│   ├── pqn.yaml                 # Nuevo (Fase 2)
│   ├── r2i.yaml                 # Nuevo (Fase 3)
│   ├── twister.yaml             # Nuevo (Fase 3)
│   ├── iql_discrete.yaml        # Nuevo (Fase 4)
│   └── diamond.yaml             # Nuevo (Fase 4)
└── experiment/
    ├── sample_efficiency.yaml   # Evaluaciones en 100k, 250k, 500k, 1M, 2M, 5M
    └── multimodal_deathmatch.yaml

src/doom_agent/
├── algorithms/
│   ├── dreamer/v3/              # Existente (Fase 1: multimodal + BC→RL decay)
│   ├── pqn/                     # Nuevo (Fase 2: Parallelized Q-Network + V-SimBa)
│   ├── r2i/                     # Nuevo (Fase 3: SSM/Mamba World Model)
│   ├── twister/                 # Nuevo (Fase 3: Stochastic Transformer + AC-CPC)
│   └── offline/                 # Nuevo (Fase 4: IQL / Cal-QL discreto)
└── baselines/
    └── ...                      # Cada algoritmo nuevo expone un adaptador BaseAgent
```

---

## 3. Plan de Implementación por Fases

### Fase 1 — DreamerV3.1: Consolidación Multimodal y Transición BC→RL
*Prioridad: Inmediata · Hardware: RTX 3060 / 5090 / 6000 Ada*

Antes de incorporar nuevos algoritmos, cerrar las dos brechas principales de DreamerV3 frente a Arnold y Sample Factory en FPS:

1. **Observaciones Multimodales (`image` + `vector`)**:
   - Exponer en `DoomDreamerEnv` un vector normalizado `[health/100, ammo/100, armor/100, weapon_id/7, frag_delta]`.
   - Almacenar `vec_obs` en `ReplayBuffer` y `OfflineDoomDataset`.
   - Activar `encoder.mlp_keys: "vector"` y `decoder.mlp_keys: "vector"` en `configs/agent/dreamer_v3.yaml` para que el RSSM modele explícitamente supervivencia y munición.
2. **Transición Suave Offline → Online (Anti *Catastrophic Forgetting*)**:
   - Añadir un periodo de *critic warmup* (congelar el actor durante los primeros $N$ pasos online tras `BehaviorCloningPretrainer`) o un término auxiliar de regularización BC con decaimiento lineal $\lambda_{\text{BC}}(t) \to 0$.
3. **Mejora de Percepción y Combate**:
   - Evaluar resolución `96×96` / `128×128` en perfiles `rtx6000ada` y `h200` para mejorar detección de enemigos lejanos.
   - Añadir variante de acciones de combate con `STRAFE_LEFT+ATTACK` y `STRAFE_RIGHT+ATTACK`.

**Criterio de aceptación (DoD)**:
- DreamerV3.1 supera claramente a Intel DFP (2016) y se aproxima o supera a Arnold (2017) en `deathmatch.cfg` en un benchmark real con `DreamerV3Adapter` ($\ge 30$ episodios).

---

### Fase 2 — PQN + V-SimBa (Model-Free SOTA 2024–2025)
*Prioridad: Alta · Esfuerzo: Bajo–Medio (~300 líneas PyTorch) · Hardware: RTX 3060 / 5090*

**Por qué**: [PQN (*Parallelized Q-Network*, 2024)](https://arxiv.org/abs/2407.04811) elimina tanto el *replay buffer* como la *target network* mediante `LayerNorm` + muestreo online masivamente paralelo, logrando entrenamientos órdenes de magnitud más rápidos que DQN/Rainbow y constituyendo un baseline moderno model-free directo frente a DreamerV3.

**Diseño Técnico**:
- **Backbone visual**: Encoder CNN (IMPALA ResNet) + bloques residuales **V-SimBa** (*running observation normalization* + residuales con *simplicity bias* + `LayerNorm` previo a la cabeza $Q$) + GRU opcional para observabilidad parcial 3D.
- **Actualización TD($\lambda$)**: Recolección síncrona de trayectorias cortas de longitud $T$ sobre $N$ entornos paralelos (`Parallel`, $N \in [16, 64]$) con retornos $Q(\lambda)$ computados en GPU y minibatches sobre el rollout actual.
- **Integración**:
  - `src/doom_agent/algorithms/pqn/{network.py, agent.py, trainer.py, train.py}`
  - `configs/agent/pqn.yaml`
  - Adaptador `PQNAdapter` implementando `BaseAgent` para evaluación directa en `run_scientific_benchmark.py`.

**Criterio de aceptación (DoD)**:
- Tests unitarios para `V-SimBa` + cálculo de $Q(\lambda)$ + conformidad con `BaseAgent`.
- Throughput $\ge 5\times$ superior a DreamerV3 en el mismo hardware y curva comparativa en `deathmatch.cfg`.

---

### Fase 3 — World Models de Nueva Generación: R2I (2024) y TWISTER (2025)
*Prioridad: Alta (núcleo científico) · Esfuerzo: Medio–Alto · Hardware: RTX 5090 / 6000 Ada / H200*

Ambos atacan las dos limitaciones estructurales del RSSM basado en GRU de DreamerV3 en entornos 3D: **cuello de botella secuencial en entrenamiento** y **memoria espacial limitada**.

#### 3.1. R2I (*Recall to Imagine*, ICLR 2024 Oral)
- **Cambio arquitectónico**: Reemplazar el núcleo determinista GRU del RSSM por bloques **State Space Model (S4 / Mamba)** con escaneo paralelo a lo largo del horizonte temporal `batch_length` (64–256 pasos).
- **Ventaja específica en ViZDoom**:
  - Aceleración notable en tiempo de reloj al paralelizar la secuencia completa del World Model.
  - Memoria de largo alcance para recordar ubicaciones de armas, botiquines y puntos de aparición en *Deathmatch* y laberintos (*My Way Home*).
- **Reutilización**: Comparte 100% de `DoomDreamerEnv`, `ReplayBuffer` multi-entorno, `OfflineDoomDataset`, `CheckpointManager` y `MetricsCallback`.

#### 3.2. TWISTER (*Transformer World Model with Contrastive Representations*, ICLR 2025)
- **Cambio arquitectónico**: Sustituir la recurrencia por un **Transformer causal estocástico** (evolución de STORM) entrenado con **Action-Conditioned Contrastive Predictive Coding (AC-CPC)** a horizonte multi-paso ($k \approx 10$).
- **Ventaja específica en ViZDoom**:
  - Evita que el World Model desperdicie capacidad reconstruyendo texturas estáticas de paredes/techos; el objetivo contrastivo prioriza entidades dinámicas relevantes para la acción (enemigos, proyectiles, miras).

**Criterio de aceptación (DoD)**:
- Comparativa directa DreamerV3 vs R2I vs TWISTER sobre las mismas semillas y presupuestos de pasos (`500k`, `1M`, `2M`, `5M`), reportando tanto *Frags* como *wall-clock time* por millón de pasos.

---

### Fase 4 — Offline RL Avanzado y World Models Generativos de Alta Fidelidad (2024–2026)
*Prioridad: Exploratoria / Cloud GPU · Hardware: RTX 6000 Ada / NVIDIA H200*

1. **IQL / Cal-QL Discreto + Dataset Multi-Experto**:
   - Ampliar `scripts/collect_expert_dataset.py` para recolectar replays combinados de **Arnold + Sample Factory** (ahora que `SampleFactoryAdapter` decodifica las 6 ramas reales).
   - Implementar **IQL discreto** (`src/doom_agent/algorithms/offline/iql.py`) para aprender $V(s)$ y $Q(s, a)$ sin *overestimation* antes del fine-tuning online.
2. **DIAMOND (NeurIPS 2024 — Diffusion World Model)**:
   - Evaluar un World Model de difusión en píxeles (sin compresión latente borrosa) en `deathmatch.cfg` para medir si la nitidez visual en enemigos pequeños a distancia compensa el coste extra de inferencia.
3. **Dreamer 4 (2025 — Block-Causal Transformer + Shortcut Forcing)**:
   - Implementar o integrar un prototipo de entrenamiento *pure-offline* a partir de videos/replays sin interacción inicial, siguiendo el paradigma demostrado en Minecraft con inferencia en tiempo real en 1 GPU.

---

## 4. Protocolo de Evaluación Científica To-Be

Para que las comparativas sean reproducibles y de calidad publicable:

| Dimensión | Especificación To-Be |
|---|---|
| **Agentes comparados** | Random · Intel DFP (2016) · Arnold (2017) · Sample Factory (2022) · DreamerV3.1 (2023) · PQN+V-SimBa (2024) · R2I (2024) · TWISTER (2025) · DIAMOND/Dreamer 4 (opcional) |
| **Escenarios** | `deathmatch.cfg` (combate abierto), `deadly_corridor.cfg` (navegación + combate), `defend_the_center.cfg` (puntería), `my_way_home.cfg` (memoria espacial larga) |
| **Presupuestos de muestra** | Checkpoints evaluados a `100k`, `250k`, `500k`, `1M`, `2M` y `5M` env steps (*Sample Efficiency Curves*) |
| **Significancia estadística** | 3 semillas por algoritmo × 30 episodios por evaluación; media ± IC 95% + Welch's t-test y Mann-Whitney U |
| **Métricas** | Frags, K/D Ratio, Survival Steps, Health Loss, Ammo Efficiency (Frags / 100 balas), Distance Traveled, Train Wall-Clock Time y Eval FPS |

---

## 5. Requisitos de Hardware y Riesgos Técnicos

| Fase | GPU Mínima | GPU Recomendada | Riesgos Principales y Mitigación |
|---|---|---|---|
| **Fase 1 (DreamerV3.1)** | RTX 3060 (12 GB) | RTX 5090 / 6000 Ada | *Overfitting* del vector MLP o cambio de escala → normalización acotada + `symlog` y validación con `test_bc.py`. |
| **Fase 2 (PQN + V-SimBa)** | RTX 3060 (12 GB) | RTX 5090 (32 GB) | Inestabilidad en observabilidad parcial sin memoria → añadir GRU ligero sobre `n_envs` + `LayerNorm` en todas las capas. |
| **Fase 3 (R2I / TWISTER)** | RTX 5090 (32 GB) | RTX 6000 Ada / H200 | Dependencias CUDA específicas (`mamba-ssm` / `causal-conv1d`) → mantener fallback puro en PyTorch para tests en CPU y CI. |
| **Fase 4 (DIAMOND / Dreamer 4)** | RTX 6000 Ada (48 GB) | NVIDIA H200 (141 GB) | Coste de inferencia en difusión → limitar pasos de muestreo (EDM / *shortcut forcing* de 1–4 pasos) y usar `bf16` + `torch.compile`. |

---

## 6. Infraestructura y MLOps Transversal (To-Be)

- **CI/CD con GitHub Actions**: ejecutar `unittest`/`pytest` (`tests/unit/`) y `ruff` automáticamente en cada commit/PR.
- **Registro de Experimentos**: añadir etiqueta de algoritmo (`agent.name`) y presupuesto de pasos al manifiesto `experiments_manifest.csv` y a `RESULTS.md` para generar automáticamente tablas comparativas multi-algoritmo.
- **Entorno unificado**: consolidar `DoomEnv` (soporte `obs_dict` multimodal) como único wrapper compartido por DreamerV3, PQN, R2I y TWISTER.

