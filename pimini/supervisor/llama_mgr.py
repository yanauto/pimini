from __future__ import annotations

import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pimini.core.killswitch import KillSwitch
from pimini.timeutil import iso_cst


def measure_process_rss_mb(pid: int) -> float | None:
    try:
        res = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(int(pid))],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode != 0:
            return None
        val = res.stdout.strip()
        if not val:
            return None
        return round(int(val) / 1024.0, 2)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@dataclass
class LlamaServerConfig:
    model_path: str
    binary: str = "llama-server"
    host: str = "127.0.0.1"
    port: int = 18088
    ctx_size: int = 131072
    n_gpu_layers: int = 99
    n_parallel: int = 1
    # Native Metal dk256_dv256 FlashAttention compiles q4_0/q4_1/q5_0/q5_1/q8_0/f16/bf16 (not iq4_nl).
    cache_type_k: str = "q4_0"
    cache_type_v: str = "q4_0"
    cache_ram_mib: int = 1024
    idle_ttl_s: float = 120.0
    lora_path: str | None = None
    lora_scale: float | None = None
    lazy_mode: str = "auto"
    slot_save_path: str | None = None
    mmproj_path: str | None = None
    ctx_checkpoints: int = 4
    checkpoint_min_step: int = 8192
    startup_timeout_s: float = 90.0
    term_grace_s: float = 5.0
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError(f"llama-server must bind strictly to loopback, got {self.host!r}")
        if int(self.n_parallel) < 1:
            raise ValueError(f"n_parallel must be >= 1, got {self.n_parallel!r}")
        if int(self.cache_ram_mib) < 0:
            raise ValueError(f"cache_ram_mib must be >= 0, got {self.cache_ram_mib!r}")
        for arg in self.extra_args:
            if "--sleep-idle-seconds" in arg:
                raise ValueError("--sleep-idle-seconds is NO_GO (Metal/CUDA leaks); use idle_ttl_s subprocess reap")


class LlamaSupervisor:
    """Direct child subprocess supervisor for llama-server with idle TTL process-group reaping."""

    def __init__(
        self,
        config: LlamaServerConfig | None = None,
        state_dir: Path | str | None = None,
        killswitch: KillSwitch | None = None,
        *,
        model_path: Path | str | None = None,
        binary: str = "llama-server",
        host: str = "127.0.0.1",
        port: int = 18088,
        ctx_size: int = 131072,
        n_parallel: int = 1,
        cache_type_k: str = "q4_0",
        cache_type_v: str = "q4_0",
        cache_ram_mib: int = 1024,
        idle_ttl_s: float = 120.0,
        slot_save_path: Path | str | None = None,
        lora_path: Path | str | None = None,
    ) -> None:
        if config is None:
            if model_path is None:
                raise ValueError("either config or model_path must be provided")
            config = LlamaServerConfig(
                model_path=str(model_path),
                binary=str(binary),
                host=host,
                port=int(port),
                ctx_size=int(ctx_size),
                n_parallel=int(n_parallel),
                cache_type_k=str(cache_type_k),
                cache_type_v=str(cache_type_v),
                cache_ram_mib=int(cache_ram_mib),
                idle_ttl_s=float(idle_ttl_s),
                slot_save_path=str(slot_save_path) if slot_save_path is not None else None,
                lora_path=str(lora_path) if lora_path is not None else None,
            )
        self.config = config
        resolved_state = Path(state_dir) if state_dir is not None else (
            Path(config.slot_save_path).parent if config.slot_save_path else Path(config.model_path).parent
        )
        self.state_dir = resolved_state
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.killswitch = killswitch or KillSwitch(self.state_dir)
        self._proc: subprocess.Popen[bytes] | None = None
        self._api_key: str = ""
        self._api_key_file: Path = self.state_dir / ".llama_api_key"
        self._log_path: Path = self.state_dir / "llama_server.log"
        self._log_fh: Any = None
        self._last_used: float = 0.0
        self._started_at_cst: str | None = None
        self._slot_file: str = "pimini_slot0.bin"
        self._lifeline_w: int | None = None
        self._lifeline_proc: subprocess.Popen[bytes] | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{int(self.config.port)}"

    @property
    def api_key(self) -> str:
        return self._api_key

    def is_running(self) -> bool:
        if self._proc is None:
            return False
        if self._proc.poll() is not None:
            self._cleanup_after_exit()
            return False
        return True

    def _resolve_binary(self) -> str:
        cand = Path(self.config.binary)
        if cand.is_file():
            return str(cand)
        found = shutil.which(self.config.binary)
        if found:
            return found
        raise FileNotFoundError(f"llama-server binary not found: {self.config.binary!r}")

    def _write_ephemeral_key_file(self) -> Path:
        self._api_key = secrets.token_urlsafe(24)
        # Pass API key via 0600 file rather than CLI argv so `ps` cannot read it.
        self._api_key_file.write_text(self._api_key + "\n", encoding="utf-8")
        os.chmod(self._api_key_file, 0o600)
        return self._api_key_file

    def build_command(self, api_key_file: Path | None = None) -> list[str]:
        binary = self._resolve_binary()
        argv = [
            binary,
            "-m",
            str(self.config.model_path),
            "--host",
            self.config.host,
            "--port",
            str(int(self.config.port)),
            "-c",
            str(int(self.config.ctx_size)),
            "-np",
            str(int(self.config.n_parallel)),
            "-ngl",
            str(int(self.config.n_gpu_layers)),
            "--jinja",
            "-fa",
            "on",
            "-ctk",
            str(self.config.cache_type_k),
            "-ctv",
            str(self.config.cache_type_v),
            "--cache-ram",
            str(int(self.config.cache_ram_mib)),
        ]
        if self.config.lazy_mode:
            argv.extend(["--lazy-mode", self.config.lazy_mode])
        if self.config.ctx_checkpoints >= 0:
            argv.extend(["--ctx-checkpoints", str(int(self.config.ctx_checkpoints))])
            if self.config.ctx_checkpoints > 0:
                argv.extend(["--checkpoint-min-step", str(int(self.config.checkpoint_min_step))])
        if api_key_file is not None:
            argv.extend(["--api-key-file", str(api_key_file)])
        if self.config.lora_path:
            if self.config.lora_scale is not None:
                argv.extend(["--lora-scaled", f"{self.config.lora_path}:{self.config.lora_scale}"])
            else:
                argv.extend(["--lora", str(self.config.lora_path)])
        if self.config.mmproj_path:
            argv.extend(["--mmproj", str(self.config.mmproj_path)])
        if self.config.slot_save_path:
            Path(self.config.slot_save_path).mkdir(parents=True, exist_ok=True)
            argv.extend(["--slot-save-path", str(self.config.slot_save_path)])
        argv.extend(self.config.extra_args)
        return argv

    def ensure_running(self) -> tuple[str, str, float]:
        if self.is_running():
            self.touch()
            return self.base_url, self._api_key, 0.0

        t0 = time.monotonic()
        key_file = self._write_ephemeral_key_file()
        argv = self.build_command(api_key_file=key_file)
        self._log_fh = self._log_path.open("ab")
        proc = subprocess.Popen(
            argv,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._proc = proc
        self._started_at_cst = iso_cst()
        self.killswitch.register_process(proc.pid, pgid=proc.pid, label="llama-server")
        self._start_parent_lifeline(proc.pid)

        # Lazy import keeps urllib/ssl (~8 MB RSS) out of idle Tier -1 daemon memory.
        from pimini.core.protocol import LlamaClient

        client = LlamaClient(base_url=self.base_url, api_key=self._api_key, timeout_s=3.0)
        deadline = time.monotonic() + float(self.config.startup_timeout_s)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                rc = proc.returncode
                self._cleanup_after_exit()
                raise RuntimeError(f"llama-server exited prematurely (code={rc}); inspect {self._log_path}")
            try:
                h = client.health(timeout_s=1.5)
                if str(h.get("status", "")).lower() == "ok":
                    break
            except Exception:
                pass
            time.sleep(0.15)
        else:
            self.stop()
            raise TimeoutError(f"llama-server failed health check within {self.config.startup_timeout_s}s")

        if self.config.slot_save_path:
            slot_disk = Path(self.config.slot_save_path) / self._slot_file
            if slot_disk.is_file():
                try:
                    client.restore_slot(0, self._slot_file, timeout_s=15.0)
                except Exception:
                    pass

        self.touch()
        return self.base_url, self._api_key, round(time.monotonic() - t0, 3)

    def touch(self) -> None:
        self._last_used = time.monotonic()

    def maybe_reap_idle(self) -> bool:
        if not self.is_running():
            return False
        if self._last_used <= 0.0:
            return False
        if (time.monotonic() - self._last_used) >= float(self.config.idle_ttl_s):
            self.stop()
            return True
        return False

    def check_idle(self) -> bool:
        return self.maybe_reap_idle()

    def stop(self) -> bool:
        if self._proc is None:
            return False
        proc = self._proc
        pid = proc.pid

        if proc.poll() is None and self.config.slot_save_path:
            try:
                from pimini.core.protocol import LlamaClient

                client = LlamaClient(base_url=self.base_url, api_key=self._api_key, timeout_s=5.0)
                client.save_slot(0, self._slot_file, timeout_s=5.0)
            except Exception:
                pass

        if proc.poll() is None:
            # Always reap the whole process group to guarantee zero lingering Metal/CUDA workers.
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=float(self.config.term_grace_s))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass

        self._cleanup_after_exit(pid_override=pid)
        return True

    def _cleanup_after_exit(self, pid_override: int | None = None) -> None:
        pid = pid_override or (self._proc.pid if self._proc is not None else None)
        if pid is not None:
            self.killswitch.unregister_process(pid)
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        if self._api_key_file.exists():
            try:
                self._api_key_file.unlink()
            except OSError:
                pass
        self._close_parent_lifeline()
        self._proc = None
        self._api_key = ""
        self._last_used = 0.0

    def _start_parent_lifeline(self, target_pid: int) -> None:
        # start_new_session isolates llama-server from terminal SIGHUP; an anonymous pipe EOF guarantees
        # immediate reap even when the parent supervisor dies via SIGHUP (closing terminal tab) or SIGKILL.
        self._close_parent_lifeline()
        r_fd, w_fd = os.pipe()
        watcher_code = (
            "import os, signal, sys, time\n"
            "r_fd, pid, grace, key_p = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]\n"
            "try:\n"
            "    while os.read(r_fd, 64):\n"
            "        pass\n"
            "except OSError:\n"
            "    pass\n"
            "try:\n"
            "    os.killpg(pid, signal.SIGTERM)\n"
            "except ProcessLookupError:\n"
            "    sys.exit(0)\n"
            "except PermissionError:\n"
            "    try:\n"
            "        os.kill(pid, signal.SIGTERM)\n"
            "    except ProcessLookupError:\n"
            "        sys.exit(0)\n"
            "dl = time.monotonic() + max(0.2, grace)\n"
            "while time.monotonic() < dl:\n"
            "    try:\n"
            "        os.kill(pid, 0)\n"
            "    except ProcessLookupError:\n"
            "        break\n"
            "    time.sleep(0.05)\n"
            "else:\n"
            "    for fn in (lambda: os.killpg(pid, signal.SIGKILL), lambda: os.kill(pid, signal.SIGKILL)):\n"
            "        try:\n"
            "            fn()\n"
            "            break\n"
            "        except (ProcessLookupError, PermissionError):\n"
            "            pass\n"
            "if key_p and os.path.exists(key_p):\n"
            "    try:\n"
            "        os.unlink(key_p)\n"
            "    except OSError:\n"
            "        pass\n"
        )
        try:
            self._lifeline_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    watcher_code,
                    str(r_fd),
                    str(int(target_pid)),
                    str(float(self.config.term_grace_s)),
                    str(self._api_key_file),
                ],
                pass_fds=(r_fd,),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self._lifeline_w = w_fd
        except Exception:
            try:
                os.close(w_fd)
            except OSError:
                pass
        finally:
            try:
                os.close(r_fd)
            except OSError:
                pass

    def _close_parent_lifeline(self) -> None:
        if self._lifeline_w is not None:
            try:
                os.close(self._lifeline_w)
            except OSError:
                pass
            self._lifeline_w = None
        if self._lifeline_proc is not None:
            try:
                self._lifeline_proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                try:
                    self._lifeline_proc.kill()
                except OSError:
                    pass
            self._lifeline_proc = None

    def status(self) -> dict[str, Any]:
        running = self.is_running()
        pid = self._proc.pid if (running and self._proc is not None) else None
        idle_s = round(max(0.0, time.monotonic() - self._last_used), 2) if (running and self._last_used > 0) else 0.0
        return {
            "running": running,
            "pid": pid,
            "pgid": pid,
            "base_url": self.base_url,
            "idle_s": idle_s,
            "idle_ttl_s": self.config.idle_ttl_s,
            "rss_mb": measure_process_rss_mb(pid) if pid is not None else 0.0,
            "started_at_cst": self._started_at_cst if running else None,
        }


LlamaServerManager = LlamaSupervisor

