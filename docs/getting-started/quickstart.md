# Quick Start

AlphaDP supports two immediate workflows: evaluating bundled **pretrained DRL checkpoints** against classical **PID** and **MPC** baselines (no training required), or **training a DRL agent from scratch**.

=== "Path A: Pretrained Demo + PID/MPC"

    Load the bundled converged `PPO` checkpoint, evaluate it on the default `moderate` four-corner maneuver with trajectory animation enabled, and compare it against classical `PID` and `MPC` under the exact same sea state:

    ```python
    import alphadp

    # Inspect bundled pretrained models
    print(alphadp.list_pretrained())

    # Load converged PPO checkpoint (trained on MSSOSVVessel + kinematic EKF)
    ppo = alphadp.load_pretrained("PPO")
    res_ppo = alphadp.evaluate(
        ppo,
        mode="four_corner",
        disturbance="moderate",
        animate=True,
        save_dir="runs/demo_ppo",
    )

    # Evaluate classical baselines under identical conditions
    pid = alphadp.PIDDPController()
    mpc = alphadp.MPCDPController()
    res_pid = alphadp.evaluate(
        pid,
        mode="four_corner",
        disturbance="moderate",
        save_dir="runs/demo_pid",
    )
    res_mpc = alphadp.evaluate(
        mpc,
        mode="four_corner",
        disturbance="moderate",
        save_dir="runs/demo_mpc",
    )

    # Generate side-by-side comparison figures and metrics table
    alphadp.plot_controller_comparison(
        {"PPO (Pretrained)": res_ppo, "PID": res_pid, "MPC": res_mpc},
        save_dir="runs/comparison",
    )
    ```

=== "Path B: Train From Scratch"

    Switch between `PPO`, `TD3`, `SAC`, `DDPG`, and `TQC` with a single argument. Checkpoints, logs, and training curves are saved in real time to `save_dir`:

    ```python
    import alphadp

    # Train PPO under default domain-randomized disturbances
    result = alphadp.train(
        algo="PPO",
        total_steps=245_760,
        seed=42,
        save_dir="runs/ppo_scratch",
    )

    print(f"Best step: {result.best_step}, Best eval reward: {result.best_eval_reward:.2f}")

    # Evaluate the best checkpoint on the moderate four-corner benchmark
    res = alphadp.evaluate(
        result.best_model_path,
        mode="four_corner",
        disturbance="moderate",
        save_dir="runs/ppo_scratch_eval",
    )
    ```

## Rough Sea Point-to-Point Stress Test

Test any controller on a demanding point-to-point maneuver under the `rough` sea-state preset ($H_s = 2.8\text{ m}$, $V_w = 14\text{ m/s}$, $V_c = 0.60\text{ m/s}$):

```python
import alphadp

ppo = alphadp.load_pretrained("PPO")
res_rough = alphadp.evaluate(
    ppo,
    mode="point_to_point",
    start=[0.0, 0.0, 0.0],
    target=[10.0, 6.0, 30.0],
    segment_time=120.0,
    disturbance="rough",
    min_hold_time_s=10.0,
    save_dir="runs/rough_p2p_ppo",
)
print(res_rough.metrics)
```

## Example Notebooks

Four end-to-end executed Jupyter notebooks are provided in `examples/`:

| Notebook | Focus |
|---|---|
| `examples/0_AlphaDP_Demo.ipynb` | Path A instant demo, PID vs MPC vs PPO comparisons, all 5 pretrained benchmarks, Path B training from scratch |
| `examples/1_Custom_Reward_Design.ipynb` | `RewardBuilder`, custom Python reward terms, training, and P2P evaluation |
| `examples/2_Custom_DRL_Algorithm.ipynb` | Gymnasium `AlphaDP-v0` / `make_vec_env`, `@register_algorithm` (`RESIDUAL_PPO`), standalone A2C loop |
| `examples/3_Custom_Neural_Network.ipynb` | Built-in backbones and custom 23-dim Feature-Group Attention + Gating backbone (`dp_attention`) |
