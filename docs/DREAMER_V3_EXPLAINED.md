# 🧠 DreamerV3 Explicado en Claro

## La idea en una frase

En lugar de aprender solo a base de ensayo y error en el juego real, **DreamerV3 construye un simulador mental del entorno (*World Model*) y entrena su política "soñando" trayectorias futuras dentro de ese modelo**.

---

## 1. El ciclo de 3 pasos

![Ciclo general de DreamerV3](images/dreamer_v3/01_overview_loop.jpg)

1. **Jugar y guardar**: el agente interactúa con ViZDoom y guarda sus experiencias `(imagen, acción, recompensa)` en el *Replay Buffer*.
2. **Aprender el World Model**: con esas experiencias reales, entrena una red que comprime cada frame en un estado compacto $(h_t, z_t)$ y aprende a predecir qué pasará después y qué recompensa obtendrá.
3. **Soñar y mejorar la política**: partiendo de estados reales, el agente **imagina** rollouts de 15 pasos hacia el futuro *sin tocar el simulador* y actualiza su **Actor** (qué acción elegir) y su **Crítico** (qué tan bueno es un estado).

> **Ventaja clave**: necesita muchas menos horas de juego real (*sample efficiency*) porque cada experiencia real alimenta miles de "sueños" en GPU.

---

## 2. Por dentro del World Model (RSSM)

![Arquitectura RSSM de DreamerV3](images/dreamer_v3/02_rssm_world_model.jpg)

El cerebro predictivo es un **RSSM (*Recurrent State-Space Model*)** que representa el mundo con dos piezas complementarias:

- **Memoria determinista ($h_t$)**: un estado recurrente (GRU) que recuerda el pasado (*qué pasillo crucé, de dónde vino un disparo*) a partir de $h_{t-1}$ y la acción previa $a_{t-1}$.
- **Estado estocástico discreto ($z_t$)**: una cuadrícula de **32 variables categóricas de 32 clases** (*one-hot*). Captura la incertidumbre del entorno (*un enemigo puede aparecer o no al doblar la esquina*) evitando predicciones borrosas.

A partir del estado combinado $s_t = (h_t, z_t)$, tres cabezas obligan al modelo a entender lo importante del juego:
- **Decoder**: reconstruye la imagen $\hat{x}_t$ (fuerza al modelo a conservar información visual).
- **Recompensa**: predice $\hat{r}_t$ (bajas, daño, gasto de munición).
- **Continuar**: predice $\hat{c}_t \in [0, 1]$ (si el episodio sigue vivo o el agente muere).

---

## 3. Aprendizaje en Imaginación (Actor-Crítico)

![Aprendizaje en Imaginación de DreamerV3](images/dreamer_v3/03_imagination_actor_critic.jpg)

Para aprender a jugar, DreamerV3 **no renderiza imágenes**: sueña directamente en el espacio latente compacto:

$$s_0 \xrightarrow{a_0} \hat{s}_1 \xrightarrow{a_1} \hat{s}_2 \dots \xrightarrow{a_{14}} \hat{s}_{15}$$

- **Actor**: propone acciones discretas (`onehot`) y se actualiza (vía *REINFORCE* + entropía) para maximizar los retornos imaginados.
- **Crítico**: estima el valor a largo plazo $V(\hat{s}_t)$ más allá del horizonte de 15 pasos usando retornos $\lambda$ (*TD-$\lambda$*).

---

## 4. ¿Qué hace especial a la versión v3?

Tres técnicas simples que permiten usar **los mismos hiperparámetros** en juegos con escalas muy distintas (Atari, Doom, Minecraft):

| Técnica | Qué problema resuelve | Cómo funciona |
|---|---|---|
| **SymLog** | Recompensas muy pequeñas ($0.01$) o enormes ($+1000$) rompen el entrenamiento. | Comprime valores con $\text{symlog}(x) = \text{sign}(x)\ln(|x|+1)$ al predecir recompensas y valores. |
| **KL Balancing + Free Nats** | El World Model puede colapsar a estados triviales. | Entrena el *prior* más rápido hacia el *posterior* ($0.5$ vs $0.1$) y corta la pérdida KL por debajo de $1.0$. |
| **Normalización EMA de retornos** | Escalas cambiantes desestabilizan los gradientes del Actor. | Escala los retornos con percentiles móviles (5%–95%) para mantener gradientes acotados. |

---

## 5. Dónde está cada pieza en este repositorio

- **World Model + Actor-Crítico**: [src/doom_agent/algorithms/dreamer/v3/agent.py](../src/doom_agent/algorithms/dreamer/v3/agent.py)
- **Replay Buffer multi-entorno**: [src/doom_agent/algorithms/dreamer/v3/replay_buffer.py](../src/doom_agent/algorithms/dreamer/v3/replay_buffer.py)
- **Bucle de entrenamiento y currículo**: [src/doom_agent/algorithms/dreamer/v3/trainer.py](../src/doom_agent/algorithms/dreamer/v3/trainer.py)
- **Configuración Hydra**: [configs/agent/dreamer_v3.yaml](../configs/agent/dreamer_v3.yaml)
