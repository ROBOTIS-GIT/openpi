import dataclasses
import enum
import logging
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class HierarchicalArgs:
    # If true, serve hierarchical policy outputs (actions + predicted subtasks).
    enable: bool = False
    # H: number of actions returned per chunk.
    h: int | None = None
    # K: replan interval in chunks.
    k: int = 4
    # Maximum number of generated subtask tokens.
    max_subtask_len: int = 16
    # If true, LL is conditioned on obs + subtask only (no instruction leakage).
    no_instruction_for_ll: bool = True


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)
    # Optional hierarchical inference settings.
    hierarchical: HierarchicalArgs = dataclasses.field(default_factory=HierarchicalArgs)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(
    env: EnvMode, *, default_prompt: str | None = None, hierarchical: HierarchicalArgs | None = None
) -> _policy.BasePolicy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        train_config = _config.get_config(checkpoint.config)
        if hierarchical is not None and hierarchical.enable:
            return _policy_config.create_trained_hierarchical_policy(
                train_config,
                checkpoint.dir,
                default_prompt=default_prompt,
                action_chunk_horizon=hierarchical.h,
                hl_replan_interval_chunks=hierarchical.k,
                max_subtask_len=hierarchical.max_subtask_len,
                no_instruction_for_ll=hierarchical.no_instruction_for_ll,
            )
        return _policy_config.create_trained_policy(train_config, checkpoint.dir, default_prompt=default_prompt)
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.BasePolicy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            train_config = _config.get_config(args.policy.config)
            if args.hierarchical.enable:
                return _policy_config.create_trained_hierarchical_policy(
                    train_config,
                    args.policy.dir,
                    default_prompt=args.default_prompt,
                    action_chunk_horizon=args.hierarchical.h,
                    hl_replan_interval_chunks=args.hierarchical.k,
                    max_subtask_len=args.hierarchical.max_subtask_len,
                    no_instruction_for_ll=args.hierarchical.no_instruction_for_ll,
                )
            return _policy_config.create_trained_policy(train_config, args.policy.dir, default_prompt=args.default_prompt)
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt, hierarchical=args.hierarchical)


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
