# 🗺️ Arquitectura y Roadmap To-Be: Top 4 Algoritmos SOTA para ViZDoom

Este documento define la arquitectura **To-Be** de [doom-agent](../README.md) enfocada en el **Top 4 de algoritmos de vanguardia (2024–2026) que mejor encajan con la física de ViZDoom** (observabilidad parcial 3D, baja latencia por frame, enemigos pequeños en píxeles y simulador de alto throughput).

El objetivo es comparar bajo un mismo protocolo (`BaseAgent`, `DoomDreamerEnv`, `configs/` y `ScientificBenchmark`) los **3 grandes paradigmas del RL moderno**:
1. **Model-Free de alto rendimiento y memoria moderna** (*Mamba-PPO / PQN + V-SimBa + Self-Play*)
2. **World Models sin búsqueda** (*DreamerV3.1 multimodal → R2I / TWISTER*)
3. **World Models con planificación en árbol MCTS** (*EfficientZero V2*)

---

## 1. Visión y Diagrama To-Be (As-Is → To-Be)

- **Estado Actual (*As-Is*)**: Plataforma estable y modular centrada en **DreamerV3** (`onehot` + `reinforce`, *Behavior Cloning* supervisado, currículo dinámico y `ReplayBuffer` multi-entorno) frente a baselines históricos (*Intel DFP 2016*, *Arnold 2017*, *Sample Factory 2022*).
- **Estado Objetivo (*To-Be*)**: Comparativa científica multi-paradigma que mida simultáneamente:
  1. **Techo de combate**: Frags, K/D Ratio y eficiencia de munición en *Deathmatch*.
  2. **Eficiencia de muestra (*Sample Efficiency*)**: Frags en función de los pasos reales del simulador (`100k` → `5M`).
  3. **Latencia y throughput**: FPS de inferencia y tiempo real (*wall-clock*) de entrenamiento.

```mermaid
flowchart TD
    subgraph "Infraestructura Común (Ya implementada)"
        ENV["DoomDreamerEnv\n(RGB + Vector: Health, Ammo, Armor, Weapon)"]
        ACT["common/actions.py\n(Universal Actions & Mirror Flip)"]
        DATA["data/dataset.py\n(Offline Replays: Arnold + Sample Factory)"]
        CFG["configs/ (Hydra: agent/, scenario/, hardware/)"]
    end

    subgraph "Top 4 Algoritmos To-Be"
        F1["1. DreamerV3.1\n(Multimodal MLP + Soft BC→RL)"]
        F2["2. Mamba-PPO / PQN + V-SimBa\n(Model-Free rápido + Memoria 3D + Self-Play)"]
        F3["3. R2I (SSM/Mamba) & TWISTER (Transformer + AC-CPC)\n(World Models de nueva generación)"]
        F4["4. EfficientZero V2\n(World Model + Planificación MCTS en latente)"]
    end

    subgraph "Evaluación Científica Unificada"
        PROTO["core/interfaces.py (BaseAgent Protocol)"]
        BENCH["ScientificBenchmark\n(Multi-seed, Multi-map, Sample Efficiency Curves)"]
    end

    ENV & ACT & CFG --> F1 & F2 & F3 & F4
    DATA --> F1 & F3
    F1 & F2 & F3 & F4 --> PROTO --> BENCH
```

---

## 2. Extensiones de Estructura de Carpetas (To-Be)

Cada algoritmo del Top 4 se añade como módulo autocontenido siguiendo el principio **Open/Closed**:

```text
configs/
├── agent/
│   ├── dreamer_v3.yaml          # Top 1: DreamerV3.1 (multimodal + BC→RL decay)
│   ├── mamba_ppo.yaml           # Top 2: Mamba-PPO + V-SimBa (+ Self-Play opcional)
│   ├── pqn.yaml                 # Top 2 (alternativa off-policy sin buffer): PQN + V-SimBa
│   ├── r2i.yaml                 # Top 3a: R2I (SSM/Mamba World Model)
│   ├── twister.yaml             # Top 3b: TWISTER (Stochastic Transformer + AC-CPC)
│   └── efficientzero_v2.yaml    # Top 4: EfficientZero V2 (Latent MCTS)
└── experiment/
    ├── sample_efficiency.yaml   # Evaluaciones en 100k, 250k, 500k, 1M, 2M, 5M
    └── deathmatch_selfplay.yaml # Entrenamiento competitivo multi-agente / PBT

src/doom_agent/
├── algorithms/
│   ├── dreamer/v3/              # Top 1 (existente + mejoras multimodales)
│   ├── mamba_ppo/               # Top 2 (PPO + Mamba/GRU + V-SimBa + Self-Play)
│   ├── pqn/                     # Top 2 alternativa (Parallelized Q-Network + V-SimBa)
│   ├── r2i/                     # Top 3a (Recall to Imagine)
│   ├── twister/                 # Top 3b (Transformer World Model + AC-CPC)
│   └── efficientzero_v2/        # Top 4 (World Model + MCTS)
└── baselines/
    └── ...                      # Adaptador BaseAgent por cada algoritmo para el benchmark
```

---

## 3. Especificación Técnica del Top 4

### Top 1 (Fase 1) — DreamerV3.1: Multimodalidad y Transición Suave BC→RL
*Paradigma: World Model (RSSM) · Prioridad: Inmediata · Hardware: RTX 3060 / 5090 / 6000 Ada*

Lleva la base actual de DreamerV3 a su rendimiento real en combate FPS cerrando dos brechas clave frente a Arnold y Sample Factory:

1. **Observaciones Multimodales (`image` + `vector`)**:
   - Exponer en `DoomDreamerEnv` un vector normalizado `[health/100, ammo/100, armor/100, weapon_id/7, frag_delta]`.
   - Almacenar `vec_obs` en `ReplayBuffer` y `OfflineDoomDataset`.
   - Activar `encoder.mlp_keys: "vector"` y `decoder.mlp_keys: "vector"` en `configs/agent/dreamer_v3.yaml` para que el RSSM prediga explícitamente vida y munición en imaginación.
2. **Transición Suave Offline → Online (Anti *Catastrophic Forgetting*)**:
   - Evitar que un crítico frío destruya la política aprendida de Arnold tras `BehaviorCloningPretrainer`: congelar el actor durante un *critic warmup* inicial o aplicar regularización BC auxiliar con decaimiento lineal $\lambda_{\text{BC}}(t) \to 0$.
3. **Percepción y Combate**:
   - Evaluar resolución `96×96` / `128×128` en GPUs de 32–141 GB (`rtx5090`, `rtx6000ada`, `h200`) para detectar enemigos lejanos de pocos píxeles.
   - Enriquecer el set de acciones con `STRAFE_LEFT+ATTACK` y `STRAFE_RIGHT+ATTACK`.

**Criterio de aceptación (DoD)**:
- DreamerV3.1 supera a Intel DFP (2016) y compite con Arnold (2017) en `deathmatch.cfg` bajo `DreamerV3Adapter` ($\ge 30$ episodios).

---

### Top 2 (Fase 2) — Mamba-PPO / PQN + V-SimBa (+ Self-Play)
*Paradigma: Model-Free Moderno · Prioridad: Alta · Hardware: RTX 3060 / 5090*

Aprovecha la mayor ventaja práctica de ViZDoom —su altísimo throughput en CPU— para buscar el **máximo techo de Frags y K/D** con latencia mínima de inferencia:

- **Opción principal — Mamba-PPO + V-SimBa**:
  - Encoder CNN (IMPALA ResNet) + bloques residuales **V-SimBa** (*running obs norm* + residuales con *simplicity bias* + `LayerNorm`) para escalar sin sobreajuste.
  - Sustituye el LSTM clásico de Sample Factory/PPO por bloques **Mamba (SSM)** (con fallback a GRU en CPU/CI), reteniendo contexto espacial de largo alcance en mapas 3D.
  - **Self-Play / PBT opcional** en *Deathmatch*: entrenar frente a un pool de checkpoints históricos propios además de los bots de Doom.
- **Alternativa ultraligera — PQN (*Parallelized Q-Network*, 2024) + V-SimBa**:
  - Q-learning paralelo online con retornos $Q(\lambda)$, `LayerNorm` y entornos vectorizados (`Parallel`), **sin replay buffer ni target network** (~300 líneas en PyTorch). Ideal como baseline model-free off-policy ultrarrápido en RTX 3060.

**Criterio de aceptación (DoD)**:
- Tests unitarios para bloques `V-SimBa`, núcleo recurrente/SSM, pérdida PPO / $Q(\lambda)$ y conformidad con `BaseAgent`.
- Throughput $\ge 5\times$ superior a DreamerV3 en el mismo hardware y curva comparativa directa en `deathmatch.cfg`.

---

### Top 3 (Fase 3) — R2I (2024) y TWISTER (2025)
*Paradigma: World Models de Nueva Generación (sin búsqueda) · Prioridad: Alta · Hardware: RTX 5090 / 6000 Ada / H200*

Evolución directa de DreamerV3 que resuelve sus dos cuellos de botella en 3D: la lentitud secuencial del GRU y el gasto de capacidad reconstruyendo texturas estáticas de paredes.

1. **R2I (*Recall to Imagine*, ICLR 2024 Oral)**:
   - Reemplaza el GRU del RSSM por bloques **State Space Models (S4 / Mamba)** con escaneo paralelo a lo largo de `batch_length` (64–256 pasos).
   - Brilla en **memoria espacial larga** (recordar armas, botiquines y spawns en *Deathmatch* y laberintos como *My Way Home*) con fuerte aceleración en *wall-clock time*.
2. **TWISTER (*Transformer World Model with Contrastive Representations*, ICLR 2025)**:
   - Sustituye la recurrencia por un **Transformer causal estocástico** entrenado con **Action-Conditioned Contrastive Predictive Coding (AC-CPC)** a horizonte multi-paso ($k \approx 10$).
   - Al combinar representación contrastiva condicionada por acción, enfoca el espacio latente en entidades relevantes para el combate (enemigos, proyectiles, miras) en lugar de detalles irrelevantes del fondo.

Reutilizan íntegramente `DoomDreamerEnv`, `ReplayBuffer` multi-entorno, `OfflineDoomDataset`, `CheckpointManager` y `MetricsCallback`.

**Criterio de aceptación (DoD)**:
- Comparativa controlada DreamerV3.1 vs R2I vs TWISTER con las mismas semillas y presupuestos (`500k`, `1M`, `2M`, `5M`), reportando *Frags*, *K/D* y *wall-clock time* por millón de pasos.

---

### Top 4 (Fase 4) — EfficientZero V2 (ICML 2024)
*Paradigma: World Model + Planificación en Árbol (MCTS) · Prioridad: Estratégica · Hardware: RTX 6000 Ada / H200*

Completa el triángulo científico al añadir **planificación deliberativa en tiempo de decisión** sobre el espacio latente:

- **Qué aporta**: MCTS guiado por modelo de valor/dinámica con consistencia temporal y soporte tanto para acciones discretas como híbridas (p. ej. giro continuo `TURN_LEFT_RIGHT_DELTA` + botones discretos de disparo/movimiento).
- **Por qué en ViZDoom**: permite medir empíricamente cuánto aporta la búsqueda táctica de corto horizonte (esquivar proyectiles, anticipar cobertura) en *sample efficiency* (`100k`–`1M` pasos) frente a políticas reactivas (Mamba-PPO/PQN) e imaginación pura (DreamerV3/R2I/TWISTER).
- **Compromiso controlado**: mantener un presupuesto bajo de simulaciones MCTS por tick (p. ej. 16–32 simulaciones en GPU) para preservar FPS utilizables en combate en tiempo real.

**Criterio de aceptación (DoD)**:
- Adaptador `EfficientZeroV2Adapter` conforme a `BaseAgent`, reporte explícito del trade-off *Sample Efficiency vs Inference FPS* en `SCIENTIFIC_BENCHMARK.md`.

---

## 4. ¿Por Qué Otros Enfoques Quedan Fuera del Top 4 (y Cuándo Considerarlos)?

| Algoritmo / Paradigma | Decisión en ViZDoom | Cuándo tendría sentido incorporarlo |
|---|---|---|
| **VLAs puros (tipo SIMA 2 / VLM por frame)** | Descartado como política de bajo nivel por latencia excesiva en combate reactivo a 35 ticks/s. | Solo como planificador táctico de alto nivel (1–2 Hz) dirigiendo sub-políticas RL rápidas. |
| **DIAMOND (Difusión en píxeles, 2024)** | Coste de VRAM e inferencia elevado frente a encoders contrastivos (TWISTER) en GPUs locales. | Si el objetivo pasa a generar un "motor neuronal" jugable de Doom en `h200`. |
| **TD-MPC2 (ICLR 2024)** | Diseñado para control continuo puro; encaje secundario con botones discretos. | Si se migra el espacio de control a ratón/movimiento totalmente continuo. |
| **Dreamer 4 / IQL Discreto** | Enfoque orientado a *pure-offline scaling*. | Si se recolecta un dataset masivo multi-experto (decenas de GB de Arnold + Sample Factory + humanos). |

---

## 5. Protocolo de Evaluación Científica To-Be

| Dimensión | Especificación |
|---|---|
| **Baselines históricos** | Random · Intel DFP (2016) · Arnold (2017) · Sample Factory (2022) |
| **Top 4 propuesto** | DreamerV3.1 (2023+) · Mamba-PPO / PQN + V-SimBa (2024–2025) · R2I (2024) / TWISTER (2025) · EfficientZero V2 (2024) |
| **Escenarios** | `deathmatch.cfg` (combate abierto), `deadly_corridor.cfg` (navegación + combate), `defend_the_center.cfg` (puntería), `my_way_home.cfg` (memoria espacial larga) |
| **Curvas de *Sample Efficiency*** | Checkpoints evaluados a `100k`, `250k`, `500k`, `1M`, `2M` y `5M` env steps |
| **Significancia estadística** | 3 semillas por algoritmo × 30 episodios por evaluación; media ± IC 95% + Welch's t-test y Mann-Whitney U |
| **Métricas** | Frags, K/D Ratio, Survival Steps, Health Loss, Ammo Efficiency (Frags / 100 balas), Distance Traveled, Train Wall-Clock Time y Eval FPS |

---

## 6. Requisitos de Hardware y Riesgos Técnicos

| Fase | GPU Mínima | GPU Recomendada | Riesgos Principales y Mitigación |
|---|---|---|---|
| **Top 1 (DreamerV3.1)** | RTX 3060 (12 GB) | RTX 5090 / 6000 Ada | Desbalance entre pérdida visual y vector MLP → normalización acotada + `symlog` y pruebas en `tests/unit/test_behavior_cloning.py`. |
| **Top 2 (Mamba-PPO / PQN)** | RTX 3060 (12 GB) | RTX 5090 (32 GB) | Pérdida de estabilidad en POMDPs sin memoria o colapso en Self-Play → bloques `V-SimBa` + `LayerNorm` + pool de oponentes históricos. |
| **Top 3 (R2I / TWISTER)** | RTX 5090 (32 GB) | RTX 6000 Ada / H200 | Dependencias CUDA (`mamba-ssm` / `causal-conv1d`) → mantener implementación fallback en PyTorch puro para CPU/CI. |
| **Top 4 (EfficientZero V2)** | RTX 6000 Ada (48 GB) | NVIDIA H200 (141 GB) | Cuello de botella de latencia en MCTS → limitar simulaciones por paso (16–32) y paralelizar búsqueda en batch. |

---

## 7. MLOps y Calidad Transversal (To-Be)

- **CI/CD con GitHub Actions**: ejecutar `tests/unit/` y `ruff` en cada push/PR.
- **Trazabilidad multi-algoritmo**: añadir `agent.name` y presupuesto de pasos a `experiments_manifest.csv` y `RESULTS.md` para generar comparativas automáticas de los 3 paradigmas.
- **Entorno multimodal unificado**: compartir `DoomDreamerEnv` (con `image` + `vector`) entre DreamerV3.1, Mamba-PPO/PQN, R2I/TWISTER y EfficientZero V2.
