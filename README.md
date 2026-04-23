# AHA-TD3: Adaptive Hardware-Accelerated TD3 for Rocket Trajectory Optimization

Reference implementation of the experiments from:

> **Adaptive Rocket Trajectory Optimization via Reinforcement Learning and FPGA Acceleration**
> (AHA-TD3 framework)

This repository reproduces the simulation and software-side experiments of the paper, including:

1. A 6-DOF reusable-rocket powered-descent environment (Section II)
2. The AHA-TD3 algorithm: TD3 backbone + hierarchical (strategic 10 Hz / tactical 1 kHz) policy + online adaptive refinement (Section III)
3. Baseline TD3 for ablation (Section V, Table 6)
4. Training, evaluation, ablation, Monte-Carlo robustness, and out-of-distribution testing (Section V–VI)
5. FPGA Q8.8 fixed-point inference simulator + CPU/GPU/FPGA latency benchmark (Section IV, Table 5)

> **Note on scope.** This repository covers the *software* side (RL training, environment, quantized inference simulation, latency benchmarking). The bit-accurate Verilog / HLS implementation of the systolic array and the board-level validation on the Xilinx VCU118 are **not** in this repo — they require the physical hardware and the Xilinx toolchain, as described in the paper.

> **Note on the FPGA latency number.** `fpga/inference_simulator.py` is a *structural* cycle-accurate estimator calibrated so that the analytical latency for the tactical actor (25→256→128→64→4) lands near the paper's 245 μs. The constant `CYCLES_LAYER_OVERHEAD` captures DMA stalls and control-FSM overheads that are not explicitly enumerated in the manuscript; tune it for a different hardware implementation. The strategic-network latency in the paper (1.2 ms) additionally reflects time-multiplexing with tactical inferences, which this estimator does not model.

---

## Installation

```bash
# Python 3.10+ recommended
pip install -r requirements.txt
```

Optional (for PPO/SAC/DDPG baselines via stable-baselines3):
```bash
pip install stable-baselines3[extra]
```

---

## Quick start

```bash
# 0. Sanity check (torch-optional; runs in seconds)
python scripts/health_check.py

# 1. Train AHA-TD3 (default config)
python scripts/train.py --algo aha_td3 --episodes 10000 --config config/default.yaml

# 2. Train baseline TD3 for ablation
python scripts/train.py --algo td3       --episodes 10000 --config config/default.yaml

# 3. Evaluate a trained policy (nominal scenarios, Table 4 row)
python scripts/evaluate.py --algo aha_td3 --checkpoint runs/<run_name>/best.pt --episodes 1000

# 4. Reproduce Table 6 (ablation)
python scripts/run_ablation.py --td3_ckpt runs/td3/best.pt --aha_ckpt runs/aha_td3/best.pt

# 5. Reproduce Table 5 (hardware latency benchmark)
python scripts/hardware_benchmark.py

# 6. Monte-Carlo robustness (Section VI-C)
python scripts/robustness_analysis.py --algo aha_td3 --checkpoint runs/aha_td3/best.pt --episodes 1000
```

---

## Directory layout

```
rocket_rl/
├── config/             # YAML configs, hyperparameters (Table 1)
├── dynamics/           # 6-DOF rocket equations of motion
├── environment/        # Gymnasium-style environment wrapper
├── networks/           # Actor/critic networks + Q8.8 quantization
├── algorithms/         # TD3, AHA-TD3, and baseline stubs
├── training/           # Replay buffer, training loop
├── evaluation/         # Metrics, rollouts, MC robustness
├── fpga/               # Software simulator for the FPGA pipeline
├── scripts/            # Entry points (train/eval/ablation/benchmark)
└── utils/              # Logging, visualization, seeding
```

---

## Vehicle and environment parameters (Section V-A)

| Parameter | Value |
|-----------|-------|
| Initial mass | 5200 kg |
| Dry mass | 4000 kg |
| Max thrust | 160 kN (throttleable down to 40 kN) |
| Height | 12 m |
| Diameter | 2.25 m |
| Initial altitude | 5000 m |
| Initial horizontal velocity | 120 m/s |
| Control rate (tactical) | 1 kHz |
| Strategic decision rate | 10 Hz |

---

## Citation
If you use this code, please cite the paper. See the top-level manuscript for author and venue information.
