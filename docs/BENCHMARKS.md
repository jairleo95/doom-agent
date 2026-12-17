# 🔬 Benchmarking Científico y Comparativa SOTA

Este documento describe la suite de benchmarking, la metodología de evaluación experimental y los agentes de referencia integrados en [doom-agent](../README.md).

---

## 1. Agentes y Modelos de Referencia (SOTA)

Para validar el rendimiento de las arquitecturas propuestas de forma reproducible e imparcial, el repositorio integra implementaciones oficiales de los hitos históricos en ViZDoom:

| Agente | Año | Paradigma | Innovación Clave | Ubicación del Adaptador |
|---|---|---|---|---|
| **Random Baseline** | N/A | Heurístico | Selección aleatoria uniforme de acciones para control base | [random_agent.py](../src/doom_agent/baselines/random_agent.py) |
| **Intel DFP** | 2016 | Direct Future Prediction | Predicción supervisada de métricas futuras (Salud, Balas, Frags) sin Bellman | [dfp.py](../src/doom_agent/baselines/dfp.py) / [external/dfp](../external/dfp) |
| **Arnold** | 2017 | Model-Free (DRQN) | Campeón ViZDoom 2017. Redes desacopladas para navegación y combate | [arnold.py](../src/doom_agent/baselines/arnold.py) / [external/arnold](../external/arnold) |
| **Sample Factory** | 2022 | Model-Free (APPO) | PPO asíncrono con espacio de acción de 6 ramas `Tuple([3,3,8,2,2,21])` y núcleo LSTM | [sample_factory.py](../src/doom_agent/baselines/sample_factory.py) |
| **DreamerV3** | 2023 | Model-Based RL (RSSM) | Imaginación en espacio latente discreto, actor `onehot`+`reinforce`, SymLog y *mirror learning* | [dreamer.py](../src/doom_agent/baselines/dreamer.py) |

---

## 2. Metodología del Benchmark Científico

El script [run_scientific_benchmark.py](../scripts/run_scientific_benchmark.py) orquesta la evaluación comparativa mediante `ScientificBenchmark`:

- **Escenario**: `deathmatch.cfg` (combate abierto contra bots de ViZDoom bajo semillas fijas).
- **Muestreo**: 30 episodios por agente para significancia estadística.
- **Métricas Registradas**:
  - **Frags**: Bajas enemigas confirmadas por episodio.
  - **Deaths**: Muertes sufridas por el agente.
  - **K/D Ratio**: Ratio de eficacia en combate ($\frac{\text{Frags}}{\max(1, \text{Deaths})}$).
  - **Survival Time**: Tiempo de vida promedio en ticks antes de ser eliminado.
  - **Net Reward**: Recompensa acumulada según las políticas de reward shaping.
  - **Throughput (FPS)**: Rendimiento computacional de inferencia.

### Ejecución del Benchmark

```bash
# Ejecutar la suite completa indicando el checkpoint de DreamerV3
python scripts/run_scientific_benchmark.py --episodes 30 --dreamer_ckpt <RUTA_AL_CHECKPOINT.pt>
```

> `DreamerV3Adapter` nunca hace fallback silencioso a una política aleatoria: si no se encuentra un checkpoint válido, el benchmark omite DreamerV3 con un aviso explícito.

Los resultados se exportan automáticamente a:
- `results/benchmarks/scientific_benchmark_raw.csv` (Métricas crudas por episodio)
- `results/benchmarks/SCIENTIFIC_BENCHMARK.md` (Resumen estadístico y tabla de Welch's t-test pairwise)
- `results/benchmarks/benchmark_violin.png` y `benchmark_scatter.png` (Distribuciones y eficiencia de combate)

---

## 3. Validador Interactivo de Reward Shaping

Antes de lanzar entrenamientos prolongados en GPUs o clústeres cloud, es crucial verificar el comportamiento de los incentivos (hambre de combate, penalización de daño, gasto de munición). Para ello se utiliza [test_reward_shaping.py](../scripts/test_reward_shaping.py).

### Modos de Validación

1. **Modo Manual (Humano)**:
   Permite controlar al jugador con teclado (`W/S/A/D/Q/E/Space`) para experimentar en tiempo real el valor numérico de las recompensas generadas:
   ```bash
   python scripts/test_reward_shaping.py --manual
   ```

2. **Modo Espectador AI (DreamerV3 Checkpoint)**:
   Supervisa el comportamiento en vivo de un agente entrenado bajo un identificador de corrida:
   ```bash
   python scripts/test_reward_shaping.py --agent_run <RUN_ID>
   ```

3. **Modo Arnold ("Boss Mode")**:
   Carga el modelo preentrenado del campeón mundial 2017 para observar cómo sus decisiones activan las recompensas diseñadas:
   ```bash
   # Configuración inicial de Arnold (descarga de pesos y dependencias)
   bash scripts/setup/arnold.sh

   # Ejecución en modo espectador
   python scripts/test_reward_shaping.py --arnold
   ```

4. **Modo Intel DFP**:
   Evalúa el agente basado en predicción directa de medidas futuras:
   ```bash
   # Configuración y parches de compatibilidad TF2
   bash scripts/setup/dfp.sh

   # Ejecución en modo espectador
   python scripts/test_reward_shaping.py --dfp
   ```

---

## 4. Pruebas de Ablación

El script [compare_ablations.py](../scripts/compare_ablations.py) y la suite [ablation_suite.sh](../scripts/launch/ablation_suite.sh) permiten medir el impacto aislado de componentes clave:
- Impacto de **Behavior Cloning** (Pre-entrenamiento offline vs. RL puro desde cero).
- Impacto de **Mirror Learning** (Aumentación de simetría horizontal).
- Impacto de **Curriculum Learning** (Entrenamiento escalonado Skill 2 $\rightarrow$ Skill 5 vs. entrenamiento directo en Skill 5).
