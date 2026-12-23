"""CPU smoke tests for dependency updates; no Isaac Sim, GPU, data or network.

Dependabot security PRs are merged automatically once CI passes, so these
tests exercise the code paths the pinned dependencies feed:

* every PRISM script and HoloSoma module that doesn't need Isaac Sim imports,
* the installed distributions satisfy each other's requirements,
* the real teacher and student training CLIs parse through tyro/pydantic,
* the teacher actor/critic take a PPO update and the student actor a DAgger
  (behaviour cloning) update against a frozen teacher, with the optimizer the
  configs name,
* a checkpoint round-trips through HoloSoma's verified weights-only loader,
* the fresh-teacher ONNX preflight exports and checks parity in onnxruntime.

Weights are random; nothing is downloaded.
"""

from __future__ import annotations

import importlib
import math
import pkgutil
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

# Modules that need software install.sh doesn't provide, or a selected
# simulator at import time. Everything else must import.
EXCLUDED = {
    # Robot SDKs for real-robot deployment (HoloSoma's `booster`/`unitree`
    # extras and ROS 2); not part of the simulation install.
    "holosoma.bridge.booster": "booster_robotics_sdk (robot SDK)",
    "holosoma_inference.sdk.command_sender.booster": "booster_robotics_sdk (robot SDK)",
    "holosoma_inference.sdk.state_processor.booster": "booster_robotics_sdk (robot SDK)",
    "holosoma.bridge.unitree": "unitree_interface (robot SDK)",
    "holosoma_inference.sdk.state_processor.unitree": "unitree_sdk2py (robot SDK)",
    "holosoma.bridge.ros2": "rclpy (ROS 2)",
    # MuJoCo backend and viewer; mujoco/glfw are not in the simulation manifests.
    "holosoma.simulator.mujoco": "mujoco (not installed by install.sh)",
    "holosoma_inference.sdk.bridge": "glfw (not installed by install.sh)",
    # Picks Isaac Gym/Isaac Sim draw adapters at import; raises until a
    # simulator type is set.
    "holosoma.utils.draw": "needs a selected simulator at import time",
}


def _module_names() -> list[str]:
    names = []
    for package in ("holosoma", "holosoma_inference"):
        module = importlib.import_module(package)
        names += [
            info.name for info in pkgutil.walk_packages(module.__path__, package + ".")
        ]
    names += [
        f"scripts.{path.stem}" for path in sorted((ROOT / "scripts").glob("*.py"))
    ]
    return names


def test_excluded_modules_exist():
    """Keep the exclusion list honest: drop entries for removed modules."""
    assert set(EXCLUDED) <= set(_module_names())


def test_every_module_imports(monkeypatch):
    # Some scripts import their siblings as top-level modules, as when run
    # as `python scripts/<name>.py`.
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    failures = {}
    for name in _module_names():
        if name in EXCLUDED:
            continue
        try:
            importlib.import_module(name)
        except Exception as error:  # noqa: BLE001 - report every failure at once
            failures[name] = f"{type(error).__name__}: {error}"
    assert not failures, "\n".join(
        f"{name}: {error}" for name, error in failures.items()
    )
    for module in ("isaacsim", "isaaclab", "omni", "pxr", "carb"):
        assert module not in sys.modules, (
            f"{module} was imported; Isaac must not be needed here"
        )


def test_installed_distributions_are_consistent():
    """install.sh's own post-install dependency check (no vendor overrides apply without Isaac)."""
    from scripts.check_environment import check_dependencies

    assert check_dependencies() == []


def _cli(role: str, tmp_path: Path, monkeypatch) -> tuple[list[str], dict[str, str]]:
    """Render the training CLI and its HOLOSOMA_* settings as train_*.sh --check does."""
    from scripts import _student, _teacher, _training

    monkeypatch.setattr(
        "scripts._training_topology.visible_devices", lambda **kw: ["0"]
    )
    module = _teacher if role == "teacher" else _student
    argv = [
        "--motion-bank",
        str(tmp_path / "bank"),
        "--entity",
        "smoke",
        "--output",
        str(tmp_path / "out"),
        "--check",
    ]
    if role == "distillation":
        for flag in (
            "contact-bank",
            "robot-assets",
            "teacher-checkpoint",
            "initializer-checkpoint",
        ):
            argv += [f"--{flag}", str(tmp_path / flag)]
    _, _, cli, env, _ = _training.prepare(role, module.CLI, module.ENVIRONMENT, 1, argv)
    return cli, {
        key: value for key, value in env.items() if key.startswith("HOLOSOMA_")
    }


@pytest.fixture
def teacher_cli(tmp_path, monkeypatch):
    return _cli("teacher", tmp_path, monkeypatch)


@pytest.fixture
def student_cli(tmp_path, monkeypatch):
    return _cli("distillation", tmp_path, monkeypatch)


def _validated_config(role_cli, monkeypatch):
    """Parse and validate as launch() does, then apply the overrides training applies."""
    import runpy

    from holosoma.observation.config_utils import apply_observation_overrides
    from holosoma.perception.config_utils import apply_perception_overrides

    cli, env = role_cli
    preflight = runpy.run_path(str(ROOT / "scripts" / "validate_train_cli.py"))
    with monkeypatch.context() as scoped:
        for key, value in env.items():
            scoped.setenv(key, value)
        config = preflight["parse_and_validate_train_cli"](
            cli, expected_motion_end_mode="episodic"
        )
        return apply_perception_overrides(apply_observation_overrides(config))


def test_training_clis_parse_and_validate(teacher_cli, student_cli, monkeypatch):
    teacher = _validated_config(teacher_cli, monkeypatch)
    student = _validated_config(student_cli, monkeypatch)
    assert teacher.algo.config.distill.enabled is False
    assert student.algo.config.distill.enabled is True
    assert student.algo.config.distill.mode == "dagger"
    # The student sees depth images through a CNN encoder; the teacher doesn't.
    assert teacher.algo.config.module_dict.actor.type == "MLP"
    assert student.algo.config.module_dict.actor.type == "MLPPerceptionEncoder"


NUM_ACTIONS = 29
BATCH = 64


def _networks(config, obs_dims):
    from holosoma.agents.modules.module_utils import (
        setup_ppo_actor_module,
        setup_ppo_critic_module,
    )
    from holosoma.utils.helpers import instantiate

    algo = config.algo.config
    history = dict.fromkeys(obs_dims, 1)
    actor = setup_ppo_actor_module(
        obs_dims,
        algo.module_dict.actor,
        NUM_ACTIONS,
        algo.init_noise_std,
        "cpu",
        history,
    )
    critic = setup_ppo_critic_module(obs_dims, algo.module_dict.critic, "cpu", history)
    actor_optimizer = instantiate(
        algo.actor_optimizer, params=actor.parameters(), lr=algo.actor_learning_rate
    )
    critic_optimizer = instantiate(
        algo.critic_optimizer, params=critic.parameters(), lr=algo.critic_learning_rate
    )
    return actor, critic, actor_optimizer, critic_optimizer


def _obs(dims, keys):
    return torch.cat([torch.randn(BATCH, dims[key]) for key in keys], dim=-1)


def _teacher(teacher_cli, monkeypatch):
    config = _validated_config(teacher_cli, monkeypatch)
    module_dict = config.algo.config.module_dict
    dims = {"actor_obs": 178, "critic_obs": 240}
    assert module_dict.actor.input_dim == [
        "actor_obs"
    ] and module_dict.critic.input_dim == ["critic_obs"]
    return config, dims, *_networks(config, dims)


def _params(module):
    return [parameter.detach().clone() for parameter in module.parameters()]


def _changed(before, module):
    return any(
        not torch.equal(old, new)
        for old, new in zip(before, module.parameters(), strict=True)
    )


def test_teacher_ppo_update(teacher_cli, monkeypatch):
    torch.manual_seed(0)
    config, dims, actor, critic, actor_optimizer, critic_optimizer = _teacher(
        teacher_cli, monkeypatch
    )
    algo = config.algo.config
    state = {
        "actor_obs": _obs(dims, ["actor_obs"]),
        "critic_obs": _obs(dims, ["critic_obs"]),
    }

    # Rollout statistics as the collector stores them.
    with torch.no_grad():
        actions = actor.act(state)
        old_log_prob = actor.get_actions_log_prob(actions)
        old_values = critic.evaluate(state)
    returns = old_values + torch.randn_like(old_values)
    advantages = (returns - old_values).squeeze(-1)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    actor_before, critic_before = _params(actor), _params(critic)
    actor.update_distribution_from_policy_state(state)
    ratio = torch.exp(actor.get_actions_log_prob(actions) - old_log_prob)
    surrogate = torch.max(
        -advantages * ratio,
        -advantages * torch.clamp(ratio, 1 - algo.clip_param, 1 + algo.clip_param),
    ).mean()
    value_loss = (returns - critic.evaluate(state)).pow(2).mean()
    loss = (
        surrogate
        + algo.value_loss_coef * value_loss
        - algo.entropy_coef * actor.entropy.mean()
    )
    assert torch.isfinite(loss)
    actor_optimizer.zero_grad()
    critic_optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), algo.max_grad_norm)
    torch.nn.utils.clip_grad_norm_(critic.parameters(), algo.max_grad_norm)
    actor_optimizer.step()
    critic_optimizer.step()
    assert _changed(actor_before, actor) and _changed(critic_before, critic)


def test_student_dagger_update(teacher_cli, student_cli, monkeypatch):
    """DAgger step: the depth student regresses the frozen teacher's actions."""
    torch.manual_seed(0)
    _, teacher_dims, teacher, _, _, _ = _teacher(teacher_cli, monkeypatch)
    config = _validated_config(student_cli, monkeypatch)
    actor_config = config.algo.config.module_dict.actor
    layer = actor_config.layer_config
    groups = actor_config.input_dim + config.algo.config.module_dict.critic.input_dim
    dims = {key: 32 + 8 * index for index, key in enumerate(groups)}
    dims[layer.perception_input_name] = (
        layer.perception_input_height * layer.perception_input_width
    )
    actor, _, actor_optimizer, _ = _networks(config, dims)

    teacher.eval()
    with torch.no_grad():
        target = teacher.act_inference({"actor_obs": _obs(teacher_dims, ["actor_obs"])})
    state = {
        "actor_obs": _obs(dims, actor_config.input_dim),
        layer.perception_input_name: torch.rand(
            BATCH, dims[layer.perception_input_name]
        ),
    }
    losses = []
    for _ in range(5):
        loss = torch.nn.functional.mse_loss(actor.act_inference(state), target)
        actor_optimizer.zero_grad()
        loss.backward()
        actor_optimizer.step()
        losses.append(loss.item())
    assert all(map(math.isfinite, losses))
    assert losses[-1] < losses[0]


def test_checkpoint_round_trip(teacher_cli, tmp_path, monkeypatch):
    from holosoma.utils.checkpoint_validation import load_verified_torch_checkpoint

    torch.manual_seed(0)
    _, dims, actor, critic, actor_optimizer, critic_optimizer = _teacher(
        teacher_cli, monkeypatch
    )
    state = {
        "actor_obs": _obs(dims, ["actor_obs"]),
        "critic_obs": _obs(dims, ["critic_obs"]),
    }
    path = tmp_path / "model_1.pt"
    torch.save(
        {
            "actor_model_state_dict": actor.state_dict(),
            "critic_model_state_dict": critic.state_dict(),
            "actor_optimizer_state_dict": actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": critic_optimizer.state_dict(),
            "iter": 1,
        },
        path,
    )
    loaded, digest = load_verified_torch_checkpoint(path, map_location="cpu")
    assert len(digest) == 64

    _, _, actor2, critic2, actor_optimizer2, _ = _teacher(teacher_cli, monkeypatch)
    actor2.load_state_dict(loaded["actor_model_state_dict"])
    critic2.load_state_dict(loaded["critic_model_state_dict"])
    actor_optimizer2.load_state_dict(loaded["actor_optimizer_state_dict"])
    with torch.no_grad():
        assert torch.equal(actor.act_inference(state), actor2.act_inference(state))
        assert torch.equal(critic.evaluate(state), critic2.evaluate(state))


def test_teacher_onnx_preflight(teacher_cli, tmp_path):
    """Run launch()'s fresh-teacher ONNX export and onnxruntime parity check.

    It runs in its own process with the teacher's HOLOSOMA_* settings, as
    launch() runs it.
    """
    import json
    import os
    import subprocess

    cli, env = teacher_cli
    path = tmp_path / "teacher.onnx"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "_training.py"),
            "--teacher-onnx",
            str(path),
            "16",
            *cli,
        ],
        cwd=ROOT,
        env={**os.environ, **env, "PYTHONPATH": str(ROOT)},
        check=True,
    )
    assert path.stat().st_size > 0
    assert (
        json.loads(path.with_suffix(".json").read_text())["scope"]
        == "fresh_teacher_actor"
    )
