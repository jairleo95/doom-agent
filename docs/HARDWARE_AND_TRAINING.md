# ⚡ Guía de Entrenamiento y Perfiles de Hardware

Este documento describe la configuración de infraestructura, perfiles de aceleración por GPU, gestión de memoria y el sistema de seguimiento de experimentos para [doom-agent](../README.md).

---

## 1. Sistema de Configuración con Hydra

Los entrenamientos de DreamerV3 se parametrizan mediante [Hydra](../src/doom_agent/algorithms/dreamer/v3/conf/config.yaml), lo que permite sobreescribir cualquier variable desde la línea de comandos sin alterar el código fuente:

```bash
python src/doom_agent/algorithms/dreamer/v3/train.py \
  scenario=deathmatch_curriculum \
  hardware=rtx3060 \
  wandb.enabled=true \
  device=cuda
```

### Jerarquía de Configuración (`conf/`)

- [conf/config.yaml](../src/doom_agent/algorithms/dreamer/v3/conf/config.yaml): Parámetros raíz (semilla reproducible `seed`, `device`, W&B).
- [conf/agent/dreamer_v3.yaml](../src/doom_agent/algorithms/dreamer/v3/conf/agent/dreamer_v3.yaml): Hiperparámetros del agente (`actor.dist=onehot`, `imag_gradient=reinforce`, BC, simetría).
- [conf/scenario/](../src/doom_agent/algorithms/dreamer/v3/conf/scenario): Definición de escenarios (*deathmatch*, *deathmatch_curriculum*, *deadly_corridor*, *defend_the_center*).
- [conf/hardware/](../src/doom_agent/algorithms/dreamer/v3/conf/hardware): Especificaciones de `n_envs`, batch size, capacidad del RSSM y gestión de VRAM (todas con `# @package _global_`).

---

## 2. Perfiles de Hardware Soportados

| Perfil | VRAM | Caso de Uso | Script Preparado | Configuración Clave |
|---|---|---|---|---|
| **rtx3060** | 12 GB | Desarrollo local y depuración rápida | [test_local_3060.sh](../test_local_3060.sh) | `n_envs=12`, `batch_size=32`, `expandable_segments:True` |
| **rtx5090** | 32 GB | Estación de trabajo de alto rendimiento | [run_deathmatch_5090.sh](../run_deathmatch_5090.sh) | `n_envs=16`, `batch_size=128`, `train_every=128` |
| **rtx6000ada** | 48 GB | Workstation profesional para runs prolongados | [run_deathmatch_6000ada.sh](../run_deathmatch_6000ada.sh) | `dyn_deter=1024`, `imag_horizon=20`, `precision=16` |
| **rtx6000_peak** | 48–96 GB | Máximo throughput en workstation multi-core | [run_peak_performance.sh](../run_peak_performance.sh) | `n_envs=64`, `batch_size=256`, `compile=true` |
| **h200** | 141 GB HBM3e | Entrenamiento masivo en clúster cloud | [train_h200_sota.sh](../train_h200_sota.sh) | `dyn_deter=2048`, `batch_length=128`, `actor.dist=onehot` |

---

## 3. Despliegue en Servidores Cloud (RunPod / Vast.ai / AWS)

En entornos de computación sin servidor gráfico o contenedores remotos, ViZDoom requiere dependencias de sistema y controladores de audio simulados para evitar cuelgues.

### Preparación del Entorno Cloud

El script [setup_cloud.sh](../setup_cloud.sh) automatiza:
1. Instalación de paquetes de sistema (`libboost`, `libgl1`, `libsdl2-dev`, etc.).
2. Clonado de `nm512_dreamer` y aplicación automática de [nm512_dreamer.patch](../src/doom_agent/algorithms/dreamer/v3/patches/nm512_dreamer.patch) (actualización de PyTorch 2.x AMP, *random crop* y soporte `spawn`).
3. Instalación de dependencias desde [requirements_cloud.txt](../requirements_cloud.txt) (incluyendo `seaborn` y `scipy` para benchmarks y ablaciones).

```bash
# Ejecutar configuración automática en una instancia limpia
bash setup_cloud.sh
```

---

## 4. Monitoreo, Telemetría y Visualización

### 4.1. Weights & Biases (WandB)

El entrenamiento registra en tiempo real métricas de rendimiento y dinámicas del agente:
- **Rendimiento**: FPS de simulación, FPS de entrenamiento de red, uso de memoria GPU.
- **Gameplay**: Recompensa media acumulada, frags conseguidos, ratio K/D, duración del episodio.
- **World Model**: Pérdida de reconstrucción de imágenes, error de predicción de dinámica latente y entropía de la política.

Para habilitarlo:
```bash
python src/doom_agent/algorithms/dreamer/v3/train.py wandb.enabled=true wandb.project="doom-dreamer"
```

### 4.2. Grabación de Vídeos (Episodios Reales vs. Imaginados)

El agente cuenta con callbacks especializados en [callbacks/](../src/doom_agent/algorithms/dreamer/v3/callbacks):
- **[VideoRecorderCallback](../src/doom_agent/algorithms/dreamer/v3/callbacks/video.py)**: Guarda clips GIF del agente jugando en el simulador usando `eval_state` aislado y disparo por umbral (compatible con cualquier `n_envs`).
- **[ImaginationVideoCallback](../src/doom_agent/algorithms/dreamer/v3/callbacks/imagination.py)**: Reconstruye mediante `DreamerV3Agent.predict_imagination_video` las trayectorias open-loop *(Truth | Prediction | Error)* del World Model en TensorBoard y W&B.

### 4.3. Herramientas de Inspección Local

- **Visualizar checkpoints locales**:
  ```bash
  python src/doom_agent/algorithms/dreamer/v3/visualize.py --path <RUTA_CHECKPOINT.pt>
  ```
- **Monitorear en directo el agente en ejecución**:
  ```bash
  bash watch_dreamer.sh
  ```
- **Descargar y evaluar artefactos de WandB**:
  ```bash
  bash visualize_from_wandb.sh
  ```
