# 🎮 doom-agent

Plataforma integral de experimentación y benchmarking de **Aprendizaje por Refuerzo Profundo (DRL)** sobre el simulador [ViZDoom](src/doom_agent/scenarios). El proyecto abarca desde métodos clásicos libres de modelo (DQN, A2C, A3C, DDPG, PPO) hasta **Model-Based RL** con **DreamerV3** (RSSM discreto, imaginación latente, aumentación simétrica y pre-entrenamiento supervisado por *Behavior Cloning*).

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)
[![ViZDoom](https://img.shields.io/badge/ViZDoom-FPS%20Sim-red.svg)](https://vizdoom.farama.org/)
[![Hydra](https://img.shields.io/badge/Config-Hydra-green.svg)](https://hydra.cc/)
[![WandB](https://img.shields.io/badge/Tracking-WandB-yellow.svg)](https://wandb.ai/)

---

## 📑 Índice de Documentación

- 🏛️ **[Arquitectura de Software y Principios SOLID](docs/ARCHITECTURE.md)**: Capas desacopladas, `ReplayBuffer` multi-entorno, mapeo canónico de acciones, *Behavior Cloning* supervisado y callbacks.
- 🗺️ **[Roadmap y Arquitectura To-Be (Top 4 SOTA)](docs/ROADMAP_TO_BE.md)**: Plan técnico centrado en el Top 4 para ViZDoom: DreamerV3.1 multimodal, Mamba-PPO / PQN + V-SimBa, R2I / TWISTER y EfficientZero V2 (MCTS).
- 🔬 **[Benchmarking Científico y Baselines SOTA](docs/BENCHMARKS.md)**: Comparativas reproducibles frente a referentes históricos (*Arnold 2017*, *Intel DFP 2016*, *Sample Factory 2022*) y suite de ablaciones.
- ⚡ **[Guía de Entrenamiento y Perfiles de Hardware](docs/HARDWARE_AND_TRAINING.md)**: Configuración con Hydra, perfiles GPU (`rtx3060`, `rtx5090`, `rtx6000ada`, `rtx6000_peak`, `h200`) y despliegue reproducible en la nube.
- 🧠 **[DreamerV3 Explicado Visualmente](docs/DREAMER_V3_EXPLAINED.md)**: Guía concisa e ilustrada del ciclo World Model (RSSM) + aprendizaje en imaginación.
- 📐 **[Fundamentos Teóricos y Matemáticos](src/doom_agent/algorithms/dreamer/v3/THEORY.md)**: Derivación del RSSM, escalado SymLog e *Imitation Learning*.
- 📝 **[Changelog Técnico de DreamerV3](src/doom_agent/algorithms/dreamer/v3/CHANGELOG.md)**: Registro detallado de mejoras, correcciones y decisiones de diseño.
- 📊 **[Resultados Experimentales](RESULTS.md)**: Historial de ejecuciones y métricas exportadas.

---

## ✨ Características Clave de DreamerV3

- **Actor Discreto Nativo (`onehot` + `reinforce`)**: Adaptación de `nm512_dreamer` configurada para el espacio de 12 acciones discretas de ViZDoom (con compatibilidad automática al cargar checkpoints legacy).
- **`ReplayBuffer` Multi-Entorno Sin Interleaving**: Buffers circulares independientes por entorno (`n_envs`) que garantizan secuencias cronológicas coherentes para el RSSM sin cruzar fronteras de entorno ni el borde circular.
- **Pre-entrenamiento Supervisado (*Behavior Cloning*)**: [OfflineDoomDataset](src/doom_agent/data/dataset.py) mapea vectores multi-botón de demostraciones expertas (Arnold) al espacio canónico de 12 acciones ([common/actions.py](src/doom_agent/common/actions.py)), deriva `is_first` a partir de todos los `dones` y entrena el World Model + Actor con `train_bc_step`.
- **Aislamiento de Estado Latente y Currículo Dinámico**: `train_state` y `eval_state` separados para que evaluaciones y grabaciones GIF no reinicien los estados recurrentes de entrenamiento, con transición anticipada de etapa por `target_reward`.
- **Reproducibilidad en Cloud**: Los parches sobre `nm512_dreamer` (PyTorch 2.x `torch.amp`, *random crop* y soporte `spawn`) están versionados en [nm512_dreamer.patch](src/doom_agent/algorithms/dreamer/v3/patches/nm512_dreamer.patch) y aplicados automáticamente por [scripts/setup/cloud.sh](scripts/setup/cloud.sh).
- **Arquitectura Modular (SOLID)**: Entrenamiento desacoplado en `CheckpointManager` (con rotación automática `keep_last_k`), `BehaviorCloningPretrainer` y `DreamerV3Trainer`; adaptadores SOTA unificados bajo el protocolo `BaseAgent` en [src/doom_agent/baselines](src/doom_agent/baselines).

---

## 🚀 Inicio Rápido (Quickstart)

### 1. Instalación

```bash
python -m venv venv
source venv/bin/activate

# Instalación editable del paquete (recomendado; evita configurar PYTHONPATH manualmente)
pip install -e ".[dev]"

# Alternativa para entornos cloud con versiones fijadas
pip install -r requirements_cloud.txt
```

> En instancias cloud Linux limpias (RunPod / Lambda / Vast.ai), ejecuta `bash scripts/setup/cloud.sh` para instalar dependencias de sistema de ViZDoom, clonar `nm512_dreamer` y aplicar `nm512_dreamer.patch`.

### 2. Entrenar DreamerV3

```bash
# Entrenamiento local en GPU RTX 3060 (currículo Deathmatch)
python src/doom_agent/algorithms/dreamer/v3/train.py \
  scenario=deathmatch_curriculum \
  hardware=rtx3060 \
  wandb.enabled=false \
  device=cuda

# Entrenamiento con pre-entrenamiento supervisado (Behavior Cloning) sobre replays de Arnold
python src/doom_agent/algorithms/dreamer/v3/train.py \
  scenario=deathmatch_curriculum \
  hardware=rtx3060 \
  agent.pretrain_bc=true \
  agent.pretrain_bc_path=data/expert_replays \
  agent.pretrain_steps=10000 \
  wandb.enabled=false
```

También hay lanzadores preparados por perfil de hardware en `scripts/launch/`: [rtx3060.sh](scripts/launch/rtx3060.sh), [rtx5090.sh](scripts/launch/rtx5090.sh), [rtx6000ada.sh](scripts/launch/rtx6000ada.sh), [rtx6000_peak.sh](scripts/launch/rtx6000_peak.sh) y [h200.sh](scripts/launch/h200.sh). Con `pip install -e .` quedan disponibles los entrypoints CLI `doom-train`, `doom-train-mamba-ppo`, `doom-train-pqn`, `doom-train-r2i`, `doom-train-twister`, `doom-train-ezv2` y `doom-watch`:

```bash
# DreamerV3.1 multimodal (image + 5D telemetry + 14 acciones + critic warmup)
python src/doom_agent/algorithms/dreamer/v3/train.py +experiment=multimodal_deathmatch hardware=rtx3060

# Mamba-PPO / PQN / R2I / TWISTER / EfficientZero V2
python src/doom_agent/algorithms/mamba_ppo/train.py agent=mamba_ppo scenario=deathmatch_curriculum
python src/doom_agent/algorithms/pqn/train.py agent=pqn scenario=deathmatch_curriculum
python src/doom_agent/algorithms/r2i/train.py agent=r2i scenario=deathmatch_curriculum
python src/doom_agent/algorithms/twister/train.py agent=twister scenario=deathmatch_curriculum
python src/doom_agent/algorithms/efficientzero_v2/train.py agent=efficientzero_v2 scenario=deathmatch_curriculum
```

### 3. Validar Recompensas y Visualizar Agentes

```bash
# Modo manual interactivo (W/A/S/D + Q/E + Espacio)
python scripts/test_reward_shaping.py --manual

# Modo espectador con un checkpoint entrenado de DreamerV3
python scripts/test_reward_shaping.py --agent_run <RUTA_AL_CHECKPOINT.pt>

# Visualizador dedicado de DreamerV3 (autodetección de arquitectura y canales)
python src/doom_agent/algorithms/dreamer/v3/visualize.py --path <RUTA_CHECKPOINT_O_RUN>
```

### 4. Ejecutar Pruebas Automatizadas

```bash
pytest
# o con unittest directamente:
PYTHONPATH="$(pwd)/src:$(pwd)" python -m unittest discover -s tests/unit -p "test_*.py" -v
```

---

## 🤖 Catálogo de Algoritmos Implementados

| Algoritmo | Familia | Ubicación | Descripción |
|---|---|---|---|
| **DreamerV3.1** | Model-Based RL (RSSM) | [src/doom_agent/algorithms/dreamer/v3](src/doom_agent/algorithms/dreamer/v3) | **Agente insignia**. RSSM discreto, actor `onehot`+`reinforce`, entradas multimodales (`image` + `vector`), *critic warmup* BC→RL, buffer multi-entorno y *mirror learning*. |
| **Mamba-PPO + V-SimBa** | Model-Free (On-Policy SSM) | [src/doom_agent/algorithms/mamba_ppo](src/doom_agent/algorithms/mamba_ppo) | PPO de alto throughput con encoder IMPALA + bloques `V-SimBa` y memoria 3D basada en **Selective SSM (Mamba)**. |
| **PQN + V-SimBa** | Model-Free (Online TD) | [src/doom_agent/algorithms/pqn](src/doom_agent/algorithms/pqn) | *Parallelized Q-Network* con $Q(\lambda)$ online y `LayerNorm`, **sin replay buffer ni target network**. |
| **R2I** | Model-Based RL (SSM) | [src/doom_agent/algorithms/r2i](src/doom_agent/algorithms/r2i) | *Recall to Imagine*: World Model basado en **Selective SSM** para memoria espacial de largo horizonte + imaginación latente + BC. |
| **TWISTER** | Model-Based RL (Transformer) | [src/doom_agent/algorithms/twister](src/doom_agent/algorithms/twister) | Transformer causal estocástico + **AC-CPC** (InfoNCE contrastivo multi-paso condicionado por acción) + imaginación latente + BC. |
| **EfficientZero V2** | Model-Based + MCTS | [src/doom_agent/algorithms/efficientzero_v2](src/doom_agent/algorithms/efficientzero_v2) | World Model latente + consistencia temporal **SimSiam** + planificación deliberativa **Latent MCTS (PUCT)**. |
| **PPO (v1 - v5)** | Policy Gradient | [src/doom_agent/algorithms/ppo](src/doom_agent/algorithms/ppo) | Baselines sobre Stable-Baselines3; PPO v5 incluye currículo de habilidades y arquitectura transformer. |
| **DQN / A2C / A3C / DDPG** | Clásicos RL | [src/doom_agent/algorithms](src/doom_agent/algorithms) | Implementaciones clásicas de referencia. |

---

## 🏆 Suite de Benchmarking SOTA y Ablaciones

El proyecto integra adaptadores estandarizados que implementan el protocolo [BaseAgent](src/doom_agent/core/interfaces.py) (`select_action` → vector universal de 7 botones) en [src/doom_agent/baselines](src/doom_agent/baselines) para comparar **DreamerV3** contra referentes históricos en `deathmatch.cfg`:
- **Arnold (2017)** — DRQN campeón de ViZDoom 2017 ([arnold.py](src/doom_agent/baselines/arnold.py))
- **Intel DFP (2016)** — Direct Future Prediction ([dfp.py](src/doom_agent/baselines/dfp.py))
- **Sample Factory (2022)** — APPO LSTM con espacio de acción de 6 ramas ([sample_factory.py](src/doom_agent/baselines/sample_factory.py))
- **Random Baseline** — Control aleatorio uniforme ([random_agent.py](src/doom_agent/baselines/random_agent.py))

```bash
# Evaluación científica estandarizada (con Welch's t-test pairwise y gráficas)
python scripts/run_scientific_benchmark.py --episodes 30 --dreamer_ckpt <RUTA_AL_CHECKPOINT.pt>

# Suite de ablaciones (BC, simetría, reward shaping, capacidad RSSM)
bash scripts/launch/ablation_suite.sh
python scripts/compare_ablations.py --dir results/ablations
```

Consulta la metodología completa en [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## 📂 Estructura del Repositorio

```text
doom-agent/
├── pyproject.toml                       # Empaquetado editable, CLI (doom-train, doom-watch) y pytest
├── requirements_cloud.txt               # Dependencias fijadas para despliegue en GPU cloud
├── configs/                             # Configuraciones Hydra centralizadas (agent/, scenario/, hardware/)
├── src/doom_agent/
│   ├── core/                            # Protocolo BaseAgent y seeding determinista
│   ├── baselines/                       # Adaptadores SOTA (dreamer, arnold, dfp, sample_factory, random_agent)
│   ├── algorithms/
│   │   ├── dreamer/v3/                  # DreamerV3 modular (agent, trainer, pretrainer, checkpoint_manager, replay_buffer, callbacks, patches)
│   │   ├── ppo/                         # PPO v1 - v5 (SB3 + currículo)
│   │   └── dqn/ a2c/ a3c/ ddpg/         # Implementaciones clásicas de referencia
│   ├── common/                          # Acciones canónicas y utilidades compartidas (actions.py, models.py)
│   ├── data/                            # OfflineDoomDataset para Behavior Cloning (.npz)
│   ├── scenarios/                       # Escenarios (.cfg) y mapas (.wad) de ViZDoom
│   ├── utils/                           # Schedulers y utilidades auxiliares
│   └── wrappers/                        # Wrappers de Gymnasium / ViZDoom
├── scripts/
│   ├── launch/                          # Lanzadores GPU (rtx3060, rtx5090, rtx6000ada, h200, ablations, watch)
│   ├── setup/                           # Aprovisionamiento (cloud.sh, arnold.sh, dfp.sh)
│   └── *.py                             # Benchmarking, recolección de replays, validación y exportación
├── tests/
│   ├── unit/                            # Tests unitarios rápidos (agent, BC, replay buffer, callbacks, arquitectura)
│   └── integration/                     # Tests de integración con ViZDoom y video
├── docs/                                # Documentación técnica, arquitectura, benchmarks y papers
├── external/                            # Repositorios y pesos preentrenados (Arnold, DFP, Sample Factory)
├── data/expert_replays/                 # Chunks .npz de demostraciones expertas para BC
├── artifacts/                           # Checkpoints, runs y logs en ejecución (gitignored; fuera de src/)
└── results/                             # Métricas, reportes de benchmark y ablaciones versionables
```

---

## 📜 Licencia y Referencias

Proyecto desarrollado con fines de investigación en Inteligencia Artificial y Aprendizaje por Refuerzo.

### Citas Relevantes
- **DreamerV3**: Hafner et al. (2023) *Mastering Diverse Domains through World Models*.
- **Arnold**: Lample & Chaplot (2017) *Playing FPS Games with Deep Reinforcement Learning*.
- **Direct Future Prediction**: Dosovitskiy & Koltun (2016) *Learning to Act by Predicting the Future*.
- **Sample Factory**: Petrenko et al. (2020) *Sample Factory: Egocentric 3D Control from Pixels at 100000 FPS with Asynchronous Reinforcement Learning*.
