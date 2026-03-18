from __future__ import annotations

import os
import re


def _list_subdirs(path: str) -> list[str]:
    """Return the sorted child directories for the input path."""
    if not os.path.isdir(path):
        return []
    return sorted(entry.name for entry in os.scandir(path) if entry.is_dir())


def _list_files(path: str) -> list[str]:
    """Return the sorted child files for the input path."""
    if not os.path.isdir(path):
        return []
    return sorted(entry.name for entry in os.scandir(path) if entry.is_file())


def resolve_checkpoint_path(log_root_path: str, load_run: str, load_checkpoint: str) -> str:
    """Resolve the latest checkpoint path with actionable error messages."""
    # 先在脚本侧做目录检查，把底层 `os.scandir` 的报错转成可执行提示。
    if not os.path.isdir(log_root_path):
        experiments_root = os.path.dirname(log_root_path)
        available_experiments = _list_subdirs(experiments_root)

        message = [
            f"Experiment log directory does not exist: '{log_root_path}'.",
            "Run `./scripts/rsl_rl/train.py --task <task>` first, or pass `--experiment_name` to an existing log directory.",
        ]
        if available_experiments:
            message.append(
                f"Available experiment directories under '{experiments_root}': {', '.join(available_experiments)}."
            )
        else:
            message.append(f"No experiment directories were found under '{experiments_root}'.")
        raise FileNotFoundError(" ".join(message))

    runs = [
        entry.path for entry in os.scandir(log_root_path) if entry.is_dir() and re.match(load_run, entry.name)
    ]
    runs.sort()
    if not runs:
        available_runs = _list_subdirs(log_root_path)
        message = [
            f"Unable to resolve a run from '{log_root_path}' with `--load_run {load_run}`."
        ]
        if available_runs:
            message.append(f"Available run directories: {', '.join(available_runs)}.")
        else:
            message.append("No run directories were found. Train a policy first.")
        raise FileNotFoundError(" ".join(message))

    candidate_runs: list[tuple[str, list[str]]] = []
    for run_path in runs:
        model_checkpoints = [file_name for file_name in _list_files(run_path) if re.match(load_checkpoint, file_name)]
        if model_checkpoints:
            model_checkpoints.sort(key=lambda file_name: f"{file_name:0>15}")
            candidate_runs.append((run_path, model_checkpoints))

    if not candidate_runs:
        selected_run = runs[-1]
        # 只把包含匹配 checkpoint 的目录视为有效 run，避免 `isaaclab/` 之类辅助目录被误选中。
        message = [
            f"Unable to resolve a checkpoint from '{selected_run}' with "
            f"`--load_run {load_run}` and `--checkpoint {load_checkpoint}`."
        ]
        available_files = _list_files(selected_run)
        if available_files:
            message.append(f"Available files in the selected run: {', '.join(available_files)}.")
        else:
            message.append("The selected run directory is empty.")
        raise FileNotFoundError(" ".join(message))

    candidate_runs.sort(key=lambda item: item[0])
    run_path, model_checkpoints = candidate_runs[-1]
    return os.path.join(run_path, model_checkpoints[-1])
