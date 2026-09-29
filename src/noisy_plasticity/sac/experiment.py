"""Drives one SAC run: env interaction, updates, periodic evaluation and plasticity metric
extraction, plus checkpointing so a preempted SLURM job resumes in the same directory."""

import logging
import os
import pickle
import random
import signal
from pathlib import Path
from time import time

# deterministic reductions + no kernel tuning (moderate performance hit)
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true" + " --xla_gpu_autotune_level=0"
# use full precision (GPU)
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"

import gymnasium as gym
import jax

# full precision for JAX
jax.config.update("jax_default_matmul_precision", "highest")
import dataclasses

import numpy as np
import torch
import yaml
from exputils.run.info import RunInfo, create_run_id, get_commit_hash
from exputils.run.setup import setup_wandb

from noisy_plasticity.configuration.full import SACConfig
from noisy_plasticity.env_utils import MujocoNoiseWrapper, make_env
from noisy_plasticity.metrics.extract_metrics import (
    extract_representation_metrics,
    extract_representations,
    extract_vector_norms,
    extract_weight_metrics,
)
from noisy_plasticity.performance import run_eval
from noisy_plasticity.plasticity import plasticity_test_function
from noisy_plasticity.sac.algorithm import SACAlgorithm
from noisy_plasticity.sac.policy import SACPolicy
from noisy_plasticity.tracking.meters import AvgMeterDefaultDict
from noisy_plasticity.tracking.storage import MetricsStoreDF


class SACExperiment:
    def __init__(self, config: SACConfig, resume: bool = False):
        self.logger = logging.getLogger(name=self.__class__.__name__)

        self.config = config
        if self.config.run_id is None:
            self.config.run_id = create_run_id()

        self.logger.info(f"Storing results under: {os.getcwd()}")

        # extract some important parameters
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.info(f"Using device: {self.device}")
        self.seed = self.config.seed

        # if experiment should be resumed also resume existing wandb run
        self.metric_update_freq = 5000
        self.avg_freq = 25
        self.avg_meter = AvgMeterDefaultDict(meter_type="running")

        if resume:
            self._init_random_state()
            self._init_learning()
            self.load_run_state()
            self._init_wandb_run(resume=resume)
            self.metrics_df = MetricsStoreDF.init_from_csv("metrics.csv")
            self.metrics_df.wandb_run = self.wandb_run
        else:
            # init the experiment: seeding, learner components
            self._init_random_state()
            self._init_learning()
            self._init_wandb_run(resume=resume)
            self.metrics_df = MetricsStoreDF(self.wandb_run)

            with open("config.yaml", "w") as f:
                yaml.dump(dataclasses.asdict(self.config), f, sort_keys=False)

        # in all cases run info should refer to most recent run
        self.run_info = RunInfo(run_id=self.config.run_id, commit_hash=get_commit_hash(Path(__file__).parent))
        self.run_info.to_yaml("run_info.yaml")

        # Register SIGTERM handler for graceful preemption
        signal.signal(signal.SIGTERM, self._handle_sigterm)

    def run(self) -> None:
        self._timer_last = time()
        self._step_last = self.global_step

        if self.global_step == 0:
            self.compute_plasticity_metrics()

        while True:
            # increase first because all metrics computed relative to env steps taken
            self.global_step += 1

            if self.global_step >= self.config.task.total_steps:
                self.finalize_experiment()
                return

            self.environment_interaction()

            if self.global_step >= self.config.task.learning_starts:
                if self.config.learn.reset_type == "full":
                    assert self.config.learn.reset_freq is not None, "Reset frequency must be specified for full reset type."
                    if self.global_step % self.config.learn.reset_freq == 0:
                        self.logger.info(f"Resetting online networks at step {self.global_step}.")
                        self.policy.build_training_states(
                            lr_actor=self.config.learn.policy_lr, lr_critic=self.config.learn.lr, preserve_target=True
                        )

                self.update_critic_policy_target()

            if self.global_step % self.metric_update_freq == 0 and self.global_step >= self.config.task.learning_starts:
                self.update_metrics()
                self._checkpoint_pending = True

            if self._checkpoint_pending and self._done:
                self.save_run_state()
                self._checkpoint_pending = False

    def _init_random_state(self) -> None:
        # set seeding
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def _init_learning(self) -> None:
        """Initializes all objects for learning: env, policy, agent, replay buffer"""
        # setup the learning
        self.global_step = 0

        self.env = make_env(
            env_id=self.config.task.env_id,
            seed=self.config.seed,
            obs_noise=self.config.task.observation_noise,
            rew_noise=self.config.task.reward_noise,
            action_noise=self.config.task.action_noise,
            capture_video=False,
        )

        self.eval_env_noisy = make_env(
            env_id=self.config.task.env_id,
            seed=self.config.seed + 1000,
            obs_noise=self.config.task.observation_noise,
            rew_noise=self.config.task.reward_noise,
            action_noise=self.config.task.action_noise,
            capture_video=False,
        )

        self.eval_env = make_env(
            env_id=self.config.task.env_id,
            seed=self.config.seed + 1000,
            obs_noise=0.0,
            rew_noise=0.0,
            action_noise=0.0,
            capture_video=False,
        )

        self._last_obs, _ = self.env.reset()
        self._done = False
        self._checkpoint_pending = False

        # Initialize JAX policy and algorithm
        self.rng_key = jax.random.PRNGKey(self.seed)
        self.rng_key, policy_key, alpha_key = jax.random.split(self.rng_key, 3)

        assert isinstance(self.env.action_space, gym.spaces.Box), "SACAlgorithm only supports continuous (Box) action spaces."

        # Setup the architecture
        use_ln = self.config.learn.r_space.type == "ln"
        critic_kwargs = {
            "depth": self.config.learn.arch.depth,
            "width": self.config.learn.arch.width,
            "use_ln": use_ln,
        }
        actor_kwargs = {
            "use_ln": use_ln,
        }

        self.policy = SACPolicy(
            observation_space=self.env.observation_space,
            action_space=self.env.action_space,
            rng=policy_key,
            actor_arch_kwargs=actor_kwargs,
            critic_arch_kwargs=critic_kwargs,
        )
        self.policy.build_training_states(lr_actor=self.config.learn.policy_lr, lr_critic=self.config.learn.lr)
        self.logger.info("Policy initialized, weights are located on: %s", jax.tree.map(lambda x: x.device, self.policy.actor_state.params))

        self.agent = SACAlgorithm(
            alpha_init_rng=alpha_key,
            policy=self.policy,
            action_space=self.env.action_space,
            observation_space=self.env.observation_space,
            buffer_size=self.config.learn.buffer_size,
            buffer_device="cpu",
            reg_type=self.config.learn.w_space.type,
            weight_decay=self.config.learn.w_space.lambd,
            alpha_init=self.config.learn.alpha,
            lr=self.config.learn.lr,
            wd_schedule=self.config.learn.w_space.schedule,
            total_env_steps=self.config.task.total_steps,
        )

    def _init_wandb_run(self, resume: bool) -> None:
        if self.config.log_to_wandb:
            self.wandb_run = setup_wandb(config=self.config, resume=resume)
        else:
            self.wandb_run = None

    def environment_interaction(self) -> None:

        if self._done:
            obs, _ = self.env.reset()
            self._done = False
        else:
            obs = self._last_obs

        # JAX policy action selection
        if self.global_step <= self.config.task.learning_starts:
            action = self.env.action_space.sample()
        else:
            action, _ = self.policy.sample_action(obs=obs, deterministic=False)

        next_obs, reward, done, truncated, info = self.env.step(action)
        self.agent.store_transition(obs, next_obs, action, reward, done, info={})

        self._last_obs = next_obs
        self._done = done or truncated

        # Metrics collection skipped for now
        if done or truncated:
            self.avg_meter["train_episode_return"].update(info["episode"]["r"])
            self.avg_meter["train_episode_length"].update(info["episode"]["l"])

    def update_critic_policy_target(self) -> None:

        batch = self.agent.sample_batch(self.config.learn.bs * self.config.learn.replay_ratio)

        if self.global_step == self.config.task.learning_starts:
            self.logger.debug(f"Batch sampled, batch data is located on: {jax.tree.map(lambda x: x.device, batch)}")

        self.rng_key, update_key = jax.random.split(self.rng_key)
        self.policy.critic_state, self.policy.actor_state, self.agent.alpha_state, metrics = self.agent.perform_n_updates(
            key=update_key,
            n_updates=self.config.learn.replay_ratio,
            tau=self.config.learn.tau,
            gamma=self.config.learn.gamma,
            target_entropy=self.agent.target_entropy,
            data=batch,
            critic_state=self.policy.critic_state,
            actor_state=self.policy.actor_state,
            alpha_state=self.agent.alpha_state,
            critic_reg_fn=self.agent.critic_reg_fn,
            actor_reg_fn=self.agent.actor_reg_fn,
            weight_decay=self.agent.weight_decay_schedule(self.global_step),
        )
        # Metrics and weight extraction skipped for now
        if self.global_step % self.avg_freq == 0:
            self._extract_average_metrics(metrics)

    def _extract_average_metrics(self, metrics: dict) -> None:
        self.avg_meter["policy_entropy"].update(metrics["actor_info"]["entropy"])
        self.avg_meter["alpha"].update(self.agent.alpha_state.apply_fn(self.agent.alpha_state.params))
        self.avg_meter["q_max"].update(metrics["actor_info"]["q_max"])
        self.avg_meter["loss_actor"].update(metrics["actor_info"]["loss"])
        self.avg_meter["loss_critic"].update(metrics["critic_info"]["loss"])

        grad_actor = metrics["actor_info"]["grad"]
        grad_critic = metrics["critic_info"]["grad"]
        norms = extract_vector_norms(typ="grad", actor_params=grad_actor, critic_params=grad_critic, slice=True)
        for metric_name, value in norms.items():
            self.avg_meter[metric_name].update(value)

    def _extract_weight_and_representation_metrics(self) -> None:
        metrics = {}

        representations = extract_representations(algorithm=self.agent)
        critic_params = self.policy.critic_state.params
        actor_params = self.policy.actor_state.params

        metrics.update(extract_representation_metrics(representations=representations))
        metrics.update(extract_weight_metrics(critic_params=critic_params, actor_params=actor_params))  # type: ignore

        self.metrics_df.add_multiple_values(metrics=metrics, step=self.global_step)

    def compute_plasticity_metrics(self) -> None:
        # compute plasticity metrics on critic and actor representations
        dataset_size = 5_000
        n_steps = 2_000
        batch_size = self.config.learn.bs

        critic_plasticity_values = []
        critic_stability_values = []
        actor_plasticity_values = []
        actor_stability_values = []

        for _ in range(3):
            self.rng_key, consume = jax.random.split(self.rng_key)
            c_plasticity, c_stability, _ = plasticity_test_function(
                module=self.policy.critic,
                train_state=self.policy.critic_state,
                obs_space=self.eval_env.observation_space,
                action_space=self.eval_env.action_space,
                dataset_size=dataset_size,
                n_steps=n_steps,
                batch_size=batch_size,
                rng_key=consume,
                reg_fn=self.agent.critic_reg_fn,
                weight_decay=float(self.agent.weight_decay_schedule(self.global_step)),
                is_vectorized=True,
            )
            critic_plasticity_values.append(c_plasticity)
            critic_stability_values.append(c_stability)

            self.rng_key, consume = jax.random.split(self.rng_key)
            a_plasticity, a_stability, _ = plasticity_test_function(
                module=self.policy.actor,
                train_state=self.policy.actor_state,
                obs_space=self.eval_env.observation_space,
                action_space=None,
                dataset_size=dataset_size,
                n_steps=n_steps,
                rng_key=consume,
                target_range=(self.eval_env.action_space.low[0], self.eval_env.action_space.high[0]),  # type: ignore
                output_idx=-1,
                reg_fn=self.agent.actor_reg_fn,
                weight_decay=float(self.agent.weight_decay_schedule(self.global_step)),
            )
            actor_plasticity_values.append(a_plasticity)
            actor_stability_values.append(a_stability)
        c_plasticity = np.mean(critic_plasticity_values).item()
        a_plasticity = np.mean(actor_plasticity_values).item()
        c_stability = np.mean(critic_stability_values).item()
        a_stability = np.mean(actor_stability_values).item()
        self.metrics_df.add_value("plasticity_critic", self.global_step, c_plasticity)
        self.metrics_df.add_value("plasticity_actor", self.global_step, a_plasticity)
        self.metrics_df.add_value("stability_critic", self.global_step, c_stability)
        self.metrics_df.add_value("stability_actor", self.global_step, a_stability)

    def update_metrics(self, final: bool = False) -> None:
        eval_rew, eval_len = run_eval(self.policy, self.eval_env, num_episodes=5)

        if self.config.task.observation_noise > 0.0 or self.config.task.reward_noise > 0.0 or self.config.task.action_noise > 0.0:
            eval_rew_noisy, eval_len_noisy = run_eval(self.policy, self.eval_env_noisy, num_episodes=5)
        else:
            eval_rew_noisy, eval_len_noisy = eval_rew, eval_len

        self.logger.info(f"Eval reward: {eval_rew:.2f} | Eval length: {int(eval_len)}")
        sps = (self.global_step - self._step_last) / float(time() - self._timer_last)
        self._step_last = self.global_step
        self._timer_last = time()
        self.logger.info(f"SPS: {sps:.2f}")

        self.metrics_df.add_value("eval_episode_return", self.global_step, eval_rew)
        self.metrics_df.add_value("eval_episode_length", self.global_step, eval_len)
        self.metrics_df.add_value("eval_episode_return_noisy", self.global_step, eval_rew_noisy)
        self.metrics_df.add_value("eval_episode_length_noisy", self.global_step, eval_len_noisy)

        self._extract_weight_and_representation_metrics()
        if self.global_step % (self.metric_update_freq * 2) == 0 or final:
            self.compute_plasticity_metrics()

        for metric, meter in self.avg_meter.items():
            if "grad" in metric and self.global_step < self.config.task.learning_starts + self.metric_update_freq:
                # skip gradient metrics while there is insufficient data for averaging
                continue
            self.metrics_df.add_value(metric, self.global_step, meter.average())
            meter.reset()

        if self.wandb_run is not None:
            self.wandb_run.log({"sps": sps}, step=self.global_step, commit=True)

    def load_run_state(self) -> None:
        """Load full experiment state from checkpoint."""
        ckpt_path = "checkpoint.pkl"
        self.logger.info(f"Loading checkpoint from {ckpt_path}")

        with open(ckpt_path, "rb") as f:
            ckpt = pickle.load(f)

        # Restore training step
        self.global_step = ckpt["global_step"]

        # Restore JAX train states (params + optimizer states)
        self.policy.actor_state = self.policy.actor_state.replace(
            params=ckpt["actor_params"],
            opt_state=ckpt["actor_opt_state"],
            step=ckpt["actor_step"],
        )
        self.policy.critic_state = self.policy.critic_state.replace(
            params=ckpt["critic_params"],
            target_params=ckpt["critic_target_params"],
            opt_state=ckpt["critic_opt_state"],
            step=ckpt["critic_step"],
        )
        self.agent.alpha_state = self.agent.alpha_state.replace(
            params=ckpt["alpha_params"],
            opt_state=ckpt["alpha_opt_state"],
            step=ckpt["alpha_step"],
        )

        # Restore replay buffer
        with open("replay_buffer.pkl", "rb") as f:
            self.agent.buffer = pickle.load(f)

        # Restore Python/numpy/torch RNG states
        self._set_random_state(ckpt["rng_states"])

        # Restore environment RNG states
        self._set_env_rng_state(self.env, ckpt["env_rng"])
        self._set_env_rng_state(self.eval_env, ckpt["eval_env_rng"])
        self._set_env_rng_state(self.eval_env_noisy, ckpt["eval_env_noisy_rng"])

        # Checkpoint was saved at an episode boundary (_done=True).
        # The next environment_interaction() call will see _done=True
        # and call env.reset() with the restored RNG, reproducing
        # the same initial observation deterministically.
        self._done = True

        self.logger.info(f"Checkpoint loaded, resuming from step {self.global_step}.")

    def save_run_state(self) -> None:
        """Save full experiment state for checkpoint/resume.

        Only called at episode boundaries (self._done is True), so the
        env is about to be reset. We capture RNG states *before* the reset
        so that on resume, replaying env.reset() reproduces the same
        initial observation — no MuJoCo physics state needed.
        """
        self.metrics_df.to_csv("metrics.csv")
        self.run_info.to_yaml("run_info.yaml")

        # Capture env RNG states before the next reset
        env_rng = self._get_env_rng_state(self.env)
        eval_env_rng = self._get_env_rng_state(self.eval_env)
        eval_env_noisy_rng = self._get_env_rng_state(self.eval_env_noisy)

        # Save JAX states and experiment metadata
        ckpt = {
            "global_step": self.global_step,
            # Actor
            "actor_params": self.policy.actor_state.params,
            "actor_opt_state": self.policy.actor_state.opt_state,
            "actor_step": self.policy.actor_state.step,
            # Critic
            "critic_params": self.policy.critic_state.params,
            "critic_target_params": self.policy.critic_state.target_params,
            "critic_opt_state": self.policy.critic_state.opt_state,
            "critic_step": self.policy.critic_state.step,
            # Alpha
            "alpha_params": self.agent.alpha_state.params,
            "alpha_opt_state": self.agent.alpha_state.opt_state,
            "alpha_step": self.agent.alpha_state.step,
            # Python/numpy/torch RNG states
            "rng_states": self._random_state_to_dict(),
            # Environment RNG states (captured before the training env reset)
            "env_rng": env_rng,
            "eval_env_rng": eval_env_rng,
            "eval_env_noisy_rng": eval_env_noisy_rng,
        }

        self._atomic_pickle(ckpt, "checkpoint.pkl")
        self._atomic_pickle(self.agent.buffer, "replay_buffer.pkl")

    def _set_random_state(self, state_dict) -> None:
        random.setstate(state_dict["random"])
        np.random.set_state(state_dict["numpy"])
        if self.device == torch.device("cuda") and state_dict["cuda"] is not None:
            torch.cuda.set_rng_state_all(state_dict["cuda"])
        else:
            torch.set_rng_state(state_dict["torch"].to("cpu"))
        self.rng_key = state_dict["jax_rng_key"]
        self.policy.rng = state_dict["jax_policy_rng"]

    def _random_state_to_dict(self) -> dict:
        state_dict = {}
        state_dict["random"] = random.getstate()
        state_dict["numpy"] = np.random.get_state()
        state_dict["torch"] = torch.get_rng_state()
        if self.device == torch.device("cuda"):
            state_dict["cuda"] = torch.cuda.get_rng_state_all()
        state_dict["jax_rng_key"] = self.rng_key
        state_dict["jax_policy_rng"] = self.policy.rng
        return state_dict

    @staticmethod
    def _get_rng_obj_state(rng) -> dict:
        """Get state from either np.random.Generator or legacy np.random.RandomState."""
        if isinstance(rng, np.random.Generator):
            return {"type": "generator", "state": rng.bit_generator.state}
        else:
            return {"type": "random_state", "state": rng.get_state()}

    @staticmethod
    def _set_rng_obj_state(rng, saved: dict) -> None:
        """Restore state to either np.random.Generator or legacy np.random.RandomState."""
        if saved["type"] == "generator":
            rng.bit_generator.state = saved["state"]
        else:
            rng.set_state(saved["state"])

    @staticmethod
    def _get_env_rng_state(env: gym.Env) -> dict:
        """Capture all RNG states for a gymnasium env (env, spaces, noise wrapper)."""
        state = {
            "env_np_random": SACExperiment._get_rng_obj_state(env.np_random),
            "action_space_np_random": SACExperiment._get_rng_obj_state(env.action_space.np_random),
            "observation_space_np_random": SACExperiment._get_rng_obj_state(env.observation_space.np_random),
        }
        # MujocoNoiseWrapper has its own RNG
        if isinstance(env, MujocoNoiseWrapper):
            state["noise_rng"] = SACExperiment._get_rng_obj_state(env.noise_rng)
        return state

    @staticmethod
    def _set_env_rng_state(env: gym.Env, state: dict) -> None:
        """Restore all RNG states for a gymnasium env."""
        SACExperiment._set_rng_obj_state(env.np_random, state["env_np_random"])
        SACExperiment._set_rng_obj_state(env.action_space.np_random, state["action_space_np_random"])
        SACExperiment._set_rng_obj_state(env.observation_space.np_random, state["observation_space_np_random"])
        if isinstance(env, MujocoNoiseWrapper) and "noise_rng" in state:
            SACExperiment._set_rng_obj_state(env.noise_rng, state["noise_rng"])

    def _atomic_pickle(self, obj, path: str) -> None:
        """Write a pickle file atomically: write to temp file, then rename."""
        import tempfile

        fd, tmp_path = tempfile.mkstemp(dir=".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(obj, f)
            os.replace(tmp_path, path)
        except BaseException:
            os.unlink(tmp_path)
            raise

    def _handle_sigterm(self, signum, frame) -> None:
        """Signal handler for SIGTERM — marks run as preempted, renames SLURM job, and exits.

        Requeuing is handled by SLURM (--requeue for node failures/preemption,
        submitit's max_num_timeout for timeouts). This handler only persists
        the preempted status so the resume detection works on restart.
        """
        import subprocess
        import sys

        self.logger.info(f"Received SIGTERM at step {self.global_step}. Resuming from last checkpoint.")
        self.run_info.status = "preempted"
        self.run_info.to_yaml("run_info.yaml")

        # Rename the SLURM job to make requeues visible in squeue
        slurm_job_id = os.environ.get("SLURM_JOB_ID")
        if slurm_job_id is not None:
            job_name = os.environ.get("SLURM_JOB_NAME", "unknown")
            if not job_name.endswith("_requeued"):
                subprocess.run(
                    ["scontrol", "update", f"JobId={slurm_job_id}", f"Name={job_name}_requeued"],
                    capture_output=True,
                )
        else:
            self.logger.info("Not running under SLURM. Relaunch manually to resume from last checkpoint.")

        sys.exit(0)

    def finalize_experiment(self) -> None:
        self.update_metrics(final=True)
        self.run_info.finalize_run()
        self.save_run_state()
        self.env.close()
        self.eval_env.close()
        self.eval_env_noisy.close()
