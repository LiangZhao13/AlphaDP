"""Tests for bundled pretrained models, classical PID/MPC controllers, and GIF animation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import alphadp


def test_list_and_load_all_pretrained():
    names = alphadp.list_pretrained()
    for algo in ("PPO", "TQC", "DDPG", "SAC", "TD3"):
        assert algo in names

    info = alphadp.get_pretrained_info("PPO")
    assert info["algo"] == "PPO"
    assert info["trained_steps"] >= 200_000

    all_info = alphadp.get_pretrained_info()
    assert "PPO" in all_info

    for algo in names:
        agent, meta = alphadp.load_pretrained(algo, device="cpu", return_metadata=True)
        assert agent.algo_name == algo
        act = agent.select_action(np.zeros(23, dtype=np.float32), deterministic=True)
        assert act.shape == (4,)
        assert np.all(np.isfinite(act))
        assert np.all(np.abs(act) <= 1.0 + 1e-6)
        assert isinstance(meta, dict)


def test_thrust_allocator_handles_4_and_6_thrusters():
    # Default allocator is the 4-thruster MSS OSV layout
    alloc4 = alphadp.ThrustAllocator()
    a4, u4 = alloc4.allocate(np.array([8e4, 1.2e5, 1.5e6]))
    assert a4.shape == (4,) and u4.shape == (4,)
    assert np.all(np.abs(a4) <= 1.0 + 1e-6)

    # Custom 6-thruster configuration still works cleanly
    thr6 = alphadp.ThrusterConfig(
        types=("T", "T", "T", "T", "M", "M"),
        l_x=(30.0, 22.0, -22.0, -30.0, -38.1, -38.1),
        l_y=(0.0, 0.0, 0.0, 0.0, 8.0, -8.0),
        k_thr=(3.2, 3.2, 3.2, 3.2, 31.2, 31.2),
        n_max=(250.0, 250.0, 250.0, 250.0, 160.0, 160.0),
    )
    alloc6 = alphadp.ThrustAllocator(thr6)
    a6, u6 = alloc6.allocate(np.array([1e5, 8e4, 2e6]))
    assert a6.shape == (6,) and u6.shape == (6,)
    assert np.all(np.abs(a6) <= 1.0 + 1e-6)
    tau_rec = alloc6.T_thr @ u6
    assert np.allclose(tau_rec, np.array([1e5, 8e4, 2e6]), rtol=0.05, atol=1e3)


def test_pid_and_mpc_evaluate_on_default_vessel(tmp_path: Path):
    pid = alphadp.PIDDPController()
    mpc = alphadp.MPCDPController()

    res_pid = alphadp.evaluate(
        pid,
        mode="four_corner",
        disturbance="moderate",
        save_dir=tmp_path / "pid_fc",
        save_plots=True,
        show_plots=False,
        verbose=False,
    )
    res_mpc = alphadp.evaluate(
        mpc,
        mode="four_corner",
        disturbance="moderate",
        save_dir=tmp_path / "mpc_fc",
        save_plots=True,
        show_plots=False,
        verbose=False,
    )
    assert res_pid.metrics["max_end_pos_err_m"] < 2.0
    assert res_mpc.metrics["max_end_pos_err_m"] < 2.0
    assert (tmp_path / "pid_fc" / "tracking_and_thrusters.png").exists()
    assert (tmp_path / "mpc_fc" / "tracking_and_thrusters.png").exists()

    _, saved_cmp = alphadp.plot_controller_comparison(
        {"PID": res_pid, "MPC": res_mpc},
        save_dir=tmp_path / "cmp",
        show=False,
    )
    assert len(saved_cmp) == 1 and saved_cmp[0].exists()


def test_evaluate_animate_gif(tmp_path: Path):
    ppo = alphadp.load_pretrained("PPO", device="cpu")
    res = alphadp.evaluate(
        ppo,
        mode="point_to_point",
        target=[6.0, 4.0, 15.0],
        segment_time=10.0,
        disturbance="moderate",
        save_dir=tmp_path / "anim",
        save_plots=True,
        animate=True,
        show_plots=False,
        verbose=False,
    )
    gifs = [p for p in res.saved_files if p.suffix == ".gif"]
    assert len(gifs) == 1 and gifs[0].exists() and gifs[0].stat().st_size > 1000
