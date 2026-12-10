# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ray actors and runtime helpers for RoboDojo cohort simulator processes."""

from __future__ import annotations

import base64
import io
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import ray
import yaml
from omegaconf import DictConfig, OmegaConf

__all__ = [
    "UNSTABLE_RESET_ATTEMPTS",
    "RoboDojoCohortProcess",
    "SubprocessRoboDojoCohortClient",
    "build_robodojo_runtime_env_vars",
    "build_robodojo_task_config",
    "create_curobo_configs",
    "encode_rgb_to_png_b64",
    "is_unstable_scene",
]


def encode_rgb_to_png_b64(image: Any, *, compress_level: int = 1) -> str:
    """Losslessly encode an HxWx3 uint8 RGB array (or PIL Image) to base64 PNG."""
    from PIL import Image

    if isinstance(image, Image.Image):
        pil_img = image if image.mode == "RGB" else image.convert("RGB")
    else:
        arr = np.asarray(image)
        pil_img = Image.fromarray(arr)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=compress_level)
    return base64.b64encode(buf.getvalue()).decode("ascii")


UNSTABLE_RESET_ATTEMPTS = 8

_PASSTHROUGH_ENV_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "PYTHONPATH",
    "ROBODOJO_ASSETS_ROOT",
    "OMNI_KIT_ACCEPT_EULA",
    "ISAAC_PATH",
    "EXP_PATH",
    "CARB_APP_PATH",
)


def is_unstable_scene(exc: BaseException) -> bool:
    """Return whether a bridge error is RoboDojo's layout settle failure."""
    return type(exc).__name__ == "UnStableError" or "UnStableError" in str(exc)


def _curobo_config_resolves(config: Path) -> bool:
    try:
        kinematics = yaml.safe_load(config.read_text())["robot_cfg"]["kinematics"]
        asset_root = kinematics["asset_root_path"]
        urdf_path = kinematics["urdf_path"]
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return False
    return os.path.isdir(asset_root) and os.path.isfile(urdf_path)


def create_curobo_configs(assets_path: str) -> None:
    """Ensure every robot's ``curobo.yml`` resolves against ``assets_path``."""
    robots_dir = Path(assets_path) / "Assets" / "Robots"
    if not robots_dir.is_dir():
        return
    for robot in sorted(robots_dir.iterdir()):
        if not robot.is_dir():
            continue
        config = robot / "curobo.yml"
        if config.is_file() and _curobo_config_resolves(config):
            continue
        template = robot / "curobo_tmp.yml"
        if not template.is_file():
            raise FileNotFoundError(
                f"{robot} has no usable curobo.yml and no curobo_tmp.yml "
                "template; the RoboDojo runtime cannot build its motion planner."
            )
        content = template.read_text().replace("${ASSETS_PATH}", assets_path)
        temporary = config.with_name(f".{config.name}.{os.getpid()}.tmp")
        temporary.write_text(content)
        if config.exists():
            os.replace(temporary, config)
        else:
            try:
                os.link(temporary, config)
            except FileExistsError:
                pass
            finally:
                temporary.unlink()


def build_robodojo_runtime_env_vars(
    assets_path: str | None = None,
    *,
    cuda_visible_devices: str | None = None,
    cuda_mps_pipe_dir: str | None = None,
    pythonpath: str | None = None,
) -> dict[str, str]:
    """Build ``runtime_env['env_vars']`` for a RoboDojo Ray cohort actor."""
    env_vars = {
        key: os.environ[key] for key in _PASSTHROUGH_ENV_VARS if key in os.environ
    }
    if assets_path is not None:
        env_vars["ROBODOJO_ASSETS_ROOT"] = str(assets_path)
    if cuda_visible_devices is not None:
        env_vars["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    if cuda_mps_pipe_dir is not None:
        env_vars["CUDA_MPS_PIPE_DIRECTORY"] = str(cuda_mps_pipe_dir)
    if pythonpath is not None:
        env_vars["PYTHONPATH"] = str(pythonpath)
    env_vars.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
    return env_vars


def build_robodojo_task_config(task_config: dict | DictConfig) -> dict[str, Any]:
    """Return a plain task_config dict with RLinf's lean simulator defaults."""
    resolved = (
        OmegaConf.to_container(task_config, resolve=True)
        if isinstance(task_config, DictConfig)
        else dict(task_config)
    )
    resolved.setdefault("include_depth", False)
    resolved.setdefault("include_camera_calibration", False)
    resolved.setdefault("include_vision_dict", False)
    resolved.setdefault("lazy_planner", True)
    return resolved


class _RoboDojoCohortCore:
    """In-process RoboDojo ``CohortEnv`` wrapper shared by Ray and subprocess workers."""

    def __init__(
        self,
        task_config: dict,
        num_envs: int,
        env_seeds: list[int] | None = None,
    ):
        from robodojo_runtime.bridge import CohortEnv

        self.cohort = CohortEnv(
            task_config=task_config,
            num_envs=num_envs,
            env_seeds=env_seeds,
            in_process=True,
        )
        self._png_executor = ThreadPoolExecutor(
            max_workers=min(8, max(2, int(num_envs))),
            thread_name_prefix="cohort-png",
        )

    def _encode_results_in_actor(
        self, results: list[dict], compress_level: int
    ) -> list[dict]:
        t0 = time.perf_counter()
        tasks: list[tuple[int, int, Any]] = []
        for slot_idx, item in enumerate(results):
            imgs = item.get("images")
            if imgs:
                for img_idx, img in enumerate(imgs):
                    tasks.append((slot_idx, img_idx, img))
        encoded_map: dict[tuple[int, int], str] = {}
        if tasks:
            futs = [
                (
                    s_i,
                    im_i,
                    self._png_executor.submit(
                        encode_rgb_to_png_b64, img, compress_level=compress_level
                    ),
                )
                for s_i, im_i, img in tasks
            ]
            for s_i, im_i, fut in futs:
                encoded_map[(s_i, im_i)] = fut.result()
        encode_s = time.perf_counter() - t0
        for slot_idx, item in enumerate(results):
            imgs = item.pop("images", None)
            if imgs:
                item["image_data"] = [
                    encoded_map[(slot_idx, im_i)] for im_i in range(len(imgs))
                ]
            else:
                item["image_data"] = None
            timing = dict(item.get("timing") or {})
            timing["encode_s"] = encode_s
            item["timing"] = timing
        return results

    def ready(self) -> None:
        """Confirm construction without touching the scene."""

    def reset_macro(
        self,
        env_seeds: list[int] | None = None,
        *,
        encode_png_compress_level: int | None = None,
    ) -> list[dict]:
        """Reset all slots in this cohort and return initial PEAR macro observations."""
        results = self.cohort.reset_macro(env_seeds=env_seeds)
        if encode_png_compress_level is not None:
            return self._encode_results_in_actor(results, encode_png_compress_level)
        return results

    def step_macro(
        self,
        actions: list[dict[str, dict[str, float]] | None],
        *,
        encode_png_compress_level: int | None = None,
    ) -> list[dict]:
        """Execute one PEAR macro action per active slot in this cohort."""
        results = self.cohort.step_macro(actions)
        if encode_png_compress_level is not None:
            return self._encode_results_in_actor(results, encode_png_compress_level)
        return results

    def close(self, clear_cache: bool = True) -> None:
        """Release simulator resources owned by this cohort."""
        try:
            self._png_executor.shutdown(wait=False)
        finally:
            self.cohort.close(clear_cache)


@ray.remote(
    num_cpus=0, num_gpus=0, max_concurrency=1, max_restarts=0, max_task_retries=0
)
class RoboDojoCohortProcess(_RoboDojoCohortCore):
    """Own one in-process RoboDojo ``CohortEnv`` on a synchronous Ray actor's main thread."""


_HEADER_STRUCT = struct.Struct("!Q")


def _send_json_frame(sock: socket.socket, payload: Any) -> None:
    data = json.dumps(payload).encode("utf-8")
    sock.sendall(_HEADER_STRUCT.pack(len(data)) + data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("RoboDojo cohort subprocess closed RPC socket")
        buf.extend(chunk)
    return bytes(buf)


def _recv_json_frame(sock: socket.socket) -> Any:
    (length,) = _HEADER_STRUCT.unpack(_recv_exact(sock, _HEADER_STRUCT.size))
    return json.loads(_recv_exact(sock, length).decode("utf-8"))


class SubprocessRoboDojoCohortClient:
    """Spawn a RoboDojo cohort in an external Python interpreter over Unix socket JSON RPC.

    Used when Isaac Sim / RoboDojo lives in a separate Python interpreter (e.g. Python 3.11)
    from the RLinf training cluster (e.g. Python 3.12), where Ray cannot spawn cross-version
    actors in the same cluster.
    """

    def __init__(
        self,
        python_executable: str,
        task_config: dict[str, Any],
        num_envs: int,
        env_seeds: list[int],
        env_vars: dict[str, str],
        log_path: Path,
    ) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._log_path = Path(log_path)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(child_sock.fileno(), True)
        self._sock: socket.socket | None = parent_sock
        self._log_file = self._log_path.open("wb")
        env = {**os.environ, **env_vars}
        # Never leak parent training venv LD_PRELOAD/LD_LIBRARY_PATH (e.g. CUDA 13
        # torch_memory_saver) into an external Isaac Sim Python interpreter.
        env.pop("LD_PRELOAD", None)
        if "LD_LIBRARY_PATH" in env:
            parent_prefix = str(Path(sys.executable).resolve().parent.parent)
            filtered = [
                p
                for p in env["LD_LIBRARY_PATH"].split(":")
                if p and parent_prefix not in p
            ]
            if filtered:
                env["LD_LIBRARY_PATH"] = ":".join(filtered)
            else:
                env.pop("LD_LIBRARY_PATH", None)
        try:
            self._proc = subprocess.Popen(
                [
                    str(python_executable),
                    "-m",
                    "rlinf.envs.sim.robodojo.robodojo_process",
                    "--rpc-fd",
                    str(child_sock.fileno()),
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                pass_fds=(child_sock.fileno(),),
                start_new_session=True,
            )
        finally:
            child_sock.close()
        self._init_payload = {
            "task_config": task_config,
            "num_envs": int(num_envs),
            "env_seeds": [int(s) for s in env_seeds],
        }
        self._ready_sent = False

    def _call(self, method: str, payload: Any = None, timeout_s: float = 300.0) -> Any:
        with self._lock:
            if self._sock is None:
                raise RuntimeError("RoboDojo cohort subprocess is closed")
            self._sock.settimeout(timeout_s)
            try:
                _send_json_frame(self._sock, {"method": method, "payload": payload})
                resp = _recv_json_frame(self._sock)
            except socket.timeout as exc:
                raise TimeoutError(
                    f"RoboDojo cohort subprocess timed out in {method} after "
                    f"{timeout_s:.0f}s ({self._log_path})"
                ) from exc
            finally:
                if self._sock is not None:
                    self._sock.settimeout(None)
            if not resp.get("ok"):
                raise RuntimeError(
                    f"RoboDojo cohort subprocess error ({self._log_path}): "
                    f"{resp.get('error', 'unknown error')}"
                )
            return resp.get("result")

    def ready(self) -> None:
        if not self._ready_sent:
            self._ready_sent = True
            self._call("init", self._init_payload, timeout_s=600.0)

    def reset_macro(
        self,
        env_seeds: list[int] | None = None,
        *,
        encode_png_compress_level: int = 1,
    ) -> list[dict[str, Any]]:
        return self._call(
            "reset_macro",
            {
                "env_seeds": env_seeds,
                "encode_png_compress_level": int(encode_png_compress_level),
            },
        )

    def step_macro(
        self,
        actions: list[dict[str, dict[str, float]] | None],
        *,
        encode_png_compress_level: int = 1,
    ) -> list[dict[str, Any]]:
        return self._call(
            "step_macro",
            {
                "actions": actions,
                "encode_png_compress_level": int(encode_png_compress_level),
            },
        )

    def close(self, clear_cache: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._sock is not None and self._proc.poll() is None:
                self._sock.settimeout(5.0)
                _send_json_frame(
                    self._sock,
                    {"method": "close", "payload": {"clear_cache": bool(clear_cache)}},
                )
                try:
                    _recv_json_frame(self._sock)
                except Exception:
                    pass
        except Exception:
            pass
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._proc.poll() is None:
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self._proc.pid, signal.SIGTERM)
                    self._proc.wait(timeout=3.0)
                except Exception:
                    try:
                        os.killpg(self._proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
        try:
            self._log_file.close()
        except Exception:
            pass


def _run_subprocess_cohort_server(rpc_fd: int) -> None:
    sock = socket.socket(fileno=rpc_fd)
    core: _RoboDojoCohortCore | None = None
    try:
        while True:
            try:
                req = _recv_json_frame(sock)
            except EOFError:
                break
            method = req.get("method")
            payload = req.get("payload") or {}
            try:
                if method == "init":
                    core = _RoboDojoCohortCore(
                        payload["task_config"],
                        int(payload["num_envs"]),
                        payload.get("env_seeds"),
                    )
                    _send_json_frame(sock, {"ok": True, "result": None})
                elif method == "reset_macro":
                    assert core is not None, "cohort not initialized"
                    res = core.reset_macro(
                        env_seeds=payload.get("env_seeds"),
                        encode_png_compress_level=int(
                            payload.get("encode_png_compress_level", 1)
                        ),
                    )
                    _send_json_frame(sock, {"ok": True, "result": res})
                elif method == "step_macro":
                    assert core is not None, "cohort not initialized"
                    res = core.step_macro(
                        actions=payload["actions"],
                        encode_png_compress_level=int(
                            payload.get("encode_png_compress_level", 1)
                        ),
                    )
                    _send_json_frame(sock, {"ok": True, "result": res})
                elif method == "close":
                    if core is not None:
                        core.close(bool(payload.get("clear_cache", False)))
                        core = None
                    _send_json_frame(sock, {"ok": True, "result": None})
                    break
                else:
                    _send_json_frame(
                        sock, {"ok": False, "error": f"unknown method: {method!r}"}
                    )
            except Exception as exc:
                _send_json_frame(
                    sock, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                )
    finally:
        if core is not None:
            try:
                core.close(False)
            except Exception:
                pass
        try:
            sock.close()
        except Exception:
            pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-fd", type=int, required=True)
    _args = parser.parse_args()
    _run_subprocess_cohort_server(_args.rpc_fd)
