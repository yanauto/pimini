from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pimini.core.killswitch import KillSwitch
from pimini.supervisor.llama_mgr import LlamaServerConfig, LlamaSupervisor, measure_process_rss_mb
from pimini.timeutil import iso_cst


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_isolated_pi_cli(explicit_path: str | Path | None = None) -> Path:
    """Resolve ONLY our isolated pi-fork CLI inside the repo (never host ~/.local/bin/pi or ~/.pi/)."""
    raw = explicit_path or os.environ.get("PIMINI_PI_CLI")
    if raw:
        cand = Path(raw).expanduser().resolve()
    else:
        cand = (_repo_root() / "runs" / "pi-upstream" / "packages" / "coding-agent" / "dist" / "cli.js").resolve()

    home = Path.home().resolve()
    forbidden = (home / ".local" / "bin", home / ".pi")
    for bad in forbidden:
        try:
            cand.relative_to(bad)
            raise ValueError(f"Refusing host pi path {cand}; build isolated fork via `bash pi-fork/build.sh`")
        except ValueError as exc:
            if "Refusing host pi path" in str(exc):
                raise

    if not cand.is_file():
        raise FileNotFoundError(
            f"Isolated pi CLI not found at {cand}. Build it first with: bash pi-fork/build.sh"
        )
    return cand


def resolve_extension_entry(explicit_path: str | Path | None = None) -> Path:
    raw = explicit_path or os.environ.get("PIMINI_PI_EXT")
    cand = Path(raw).expanduser().resolve() if raw else (_repo_root() / "pimini-pi-ext" / "index.ts").resolve()
    if not cand.is_file():
        raise FileNotFoundError(f"PiMini pi extension not found at {cand}")
    return cand


@dataclass
class PiSupervisorConfig:
    workspace_dir: Path
    state_dir: Path
    model: str = "local"
    base_url: str = ""
    api_key: str = ""
    model_path: str = ""
    llama_bin: str = "llama-server"
    host: str = "127.0.0.1"
    port: int = 18088
    ctx_size: int = 131072
    n_gpu_layers: int = 99
    n_parallel: int = 1
    cache_type_k: str = "q4_0"
    cache_type_v: str = "q4_0"
    cache_ram_mib: int = 1024
    ctx_checkpoints: int = 4
    checkpoint_min_step: int = 8192
    idle_ttl_s: float = 120.0
    lora_path: str | None = None
    slot_save_path: str | None = None
    sandbox_mode: str = "seatbelt" if sys.platform == "darwin" else "none_isolated_dir"
    approval_mode: str = "auto"
    enable_memory: bool = False
    max_tokens: int = 2048
    temperature: float | None = None
    pi_cli_path: str | None = None
    extension_path: str | None = None
    node_bin: str = "node"
    term_grace_s: float = 5.0
    extra_pi_args: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class PiRunResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    pi_pid: int | None
    pi_rss_peak_mb: float | None
    llama_pid: int | None
    reaped_clean: bool
    ts_cst: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_s": round(self.duration_s, 3),
            "pi_pid": self.pi_pid,
            "pi_rss_peak_mb": self.pi_rss_peak_mb,
            "llama_pid": self.llama_pid,
            "reaped_clean": self.reaped_clean,
            "ts_cst": self.ts_cst,
        }


def _reap_process_group(pid: int, term_grace_s: float = 5.0) -> bool:
    """SIGTERM -> grace -> SIGKILL entire process group; return True when process is gone."""
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except PermissionError:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return True

    deadline = time.monotonic() + max(0.2, term_grace_s)
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)

    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except PermissionError:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            return True

    for _ in range(20):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


class PiSessionSupervisor:
    """Manages isolated pi 1.8.0 + lazy llama-server lifecycle with guaranteed pgid reap."""

    def __init__(self, config: PiSupervisorConfig, llama_supervisor: LlamaSupervisor | None = None) -> None:
        self.config = config
        self.workspace_dir = Path(config.workspace_dir).resolve()
        self.state_dir = Path(config.state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.agent_dir = self.state_dir / "pi_agent"
        self.agent_dir.mkdir(parents=True, exist_ok=True)
        self.killswitch = KillSwitch(self.state_dir)
        self.pi_cli = resolve_isolated_pi_cli(config.pi_cli_path)
        self.ext_entry = resolve_extension_entry(config.extension_path)
        self._owns_llama = llama_supervisor is None and bool(config.model_path) and not config.base_url
        self._llama: LlamaSupervisor | None = llama_supervisor
        if self._owns_llama:
            lcfg = LlamaServerConfig(
                model_path=str(config.model_path),
                binary=config.llama_bin,
                host=config.host,
                port=config.port,
                ctx_size=config.ctx_size,
                n_gpu_layers=config.n_gpu_layers,
                n_parallel=config.n_parallel,
                cache_type_k=config.cache_type_k,
                cache_type_v=config.cache_type_v,
                cache_ram_mib=config.cache_ram_mib,
                ctx_checkpoints=config.ctx_checkpoints,
                checkpoint_min_step=config.checkpoint_min_step,
                idle_ttl_s=config.idle_ttl_s,
                lora_path=config.lora_path,
                slot_save_path=config.slot_save_path,
                term_grace_s=config.term_grace_s,
            )
            self._llama = LlamaSupervisor(lcfg, state_dir=self.state_dir, killswitch=self.killswitch)
        self._active_pi_proc: subprocess.Popen[Any] | None = None

    def _ensure_backend(self) -> tuple[str, str, int | None]:
        if self._llama is not None:
            self._llama.ensure_running()
            pid = self._llama._proc.pid if self._llama._proc is not None else None
            return f"{self._llama.base_url.rstrip('/')}/v1", self._llama.api_key or "pimini-local", pid
        if not self.config.base_url:
            raise ValueError("either model_path or base_url must be configured")
        base = self.config.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        return base, self.config.api_key or "pimini-local", None

    def _write_isolated_models_json(self, base_url_v1: str) -> Path:
        model_entry: dict[str, Any] = {
            "id": self.config.model,
            "name": self.config.model,
            "contextWindow": int(self.config.ctx_size),
            "maxTokens": int(self.config.max_tokens),
            "compat": {
                "supportsDeveloperRole": False,
                "supportsStore": False,
            },
        }
        if self.config.temperature is not None:
            model_entry["samplingParams"] = {"temperature": float(self.config.temperature)}

        payload = {
            "providers": {
                "pimini-local": {
                    "baseUrl": base_url_v1,
                    "api": "openai-completions",
                    "apiKey": "$PIMINI_LOCAL_API_KEY",
                    "models": [model_entry],
                }
            }
        }
        models_path = self.agent_dir / "models.json"
        models_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return models_path

    def _build_env(self, api_key: str, *, approval_mode: str | None = None, task_id: str | None = None) -> dict[str, str]:
        env = os.environ.copy()
        # Isolate ALL pi config/sessions/cache inside state_dir; never touch host ~/.pi/.
        env["PI_CODING_AGENT_DIR"] = str(self.agent_dir)
        env["PIMINI_STRICT_LOCAL"] = "1"
        env["PIMINI_LOCAL_API_KEY"] = api_key
        env["PIMINI_WORKSPACE_DIR"] = str(self.workspace_dir)
        env["PIMINI_STATE_DIR"] = str(self.state_dir)
        env["PIMINI_SANDBOX_MODE"] = self.config.sandbox_mode
        raw_approval = (approval_mode or self.config.approval_mode or "auto").strip().lower()
        env["PIMINI_APPROVAL_MODE"] = "queue" if raw_approval == "strict" else raw_approval
        env["PIMINI_ENABLE_MEMORY"] = "1" if self.config.enable_memory else "0"
        if task_id:
            env["PIMINI_TASK_ID"] = task_id
        # Strip proxy CA env overrides that interfere with local loopback fetch if present.
        for k in ("NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
            env.pop(k, None)
        # Honor user HTTP(S)_PROXY for host web_search/web_fetch while always bypassing proxy for loopback llama-server.
        if any(env.get(k) for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")):
            env.setdefault("NODE_USE_ENV_PROXY", "1")
            for nk in ("NO_PROXY", "no_proxy"):
                existing = [p.strip() for p in env.get(nk, "").split(",") if p.strip()]
                for local_host in ("127.0.0.1", "localhost", "::1"):
                    if local_host not in existing:
                        existing.insert(0, local_host)
                env[nk] = ",".join(existing)
        return env

    def _build_argv(
        self,
        *,
        prompt: str | None = None,
        mode: str | None = None,
        no_session: bool = False,
        thinking: str | None = None,
        interactive: bool = False,
    ) -> list[str]:
        node = shutil.which(self.config.node_bin) or self.config.node_bin
        argv = [
            node,
            str(self.pi_cli),
            "--provider",
            "pimini-local",
            "--model",
            self.config.model,
            "--no-builtin-tools",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
        ]
        # Interactive TUI keeps pi's native themes and workspace AGENTS.md context; headless/queue stays frozen-isolated.
        if not interactive:
            argv.extend(["--no-themes", "--no-context-files"])
        argv.extend(
            [
                "--no-mcp",
                "--offline",
                "-e",
                str(self.ext_entry),
            ]
        )
        if thinking:
            argv.extend(["--thinking", thinking])
        if no_session:
            argv.append("--no-session")
        else:
            sess_dir = self.state_dir / "pi_sessions"
            sess_dir.mkdir(parents=True, exist_ok=True)
            argv.extend(["--session-dir", str(sess_dir)])
        if mode:
            argv.extend(["--mode", mode])
        argv.extend(self.config.extra_pi_args)
        if prompt is not None:
            argv.extend(["-p", prompt])
        return argv

    def run_prompt(
        self,
        prompt: str,
        *,
        mode: str = "json",
        timeout_s: float = 120.0,
        approval_mode: str = "queue",
        task_id: str | None = None,
        thinking: str | None = None,
        keep_backend_alive: bool = False,
        no_session: bool = True,
    ) -> PiRunResult:
        t0 = time.monotonic()
        base_url_v1, api_key, llama_pid = self._ensure_backend()
        self._write_isolated_models_json(base_url_v1)
        env = self._build_env(api_key, approval_mode=approval_mode, task_id=task_id)
        argv = self._build_argv(prompt=prompt, mode=mode, no_session=no_session, thinking=thinking)

        proc = subprocess.Popen(
            argv,
            cwd=str(self.workspace_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        self._active_pi_proc = proc
        self.killswitch.register_process(proc.pid, pgid=proc.pid, label="isolated-pi")
        peak_rss: float | None = measure_process_rss_mb(proc.pid)

        try:
            out, err = proc.communicate(timeout=timeout_s)
            exit_code = int(proc.returncode if proc.returncode is not None else -1)
        except subprocess.TimeoutExpired:
            _reap_process_group(proc.pid, term_grace_s=min(2.0, self.config.term_grace_s))
            out, err = proc.communicate()
            exit_code = 124
        finally:
            self.killswitch.unregister_process(proc.pid)
            self._active_pi_proc = None
            pi_reaped = _reap_process_group(proc.pid, term_grace_s=1.0)
            if self._llama is not None:
                self._llama.touch()

        backend_reaped = True
        if not keep_backend_alive and self._owns_llama:
            self.reap_all()
            backend_reaped = self._llama is None or not self._llama.is_running()

        return PiRunResult(
            exit_code=exit_code,
            stdout=out,
            stderr=err,
            duration_s=time.monotonic() - t0,
            pi_pid=proc.pid,
            pi_rss_peak_mb=peak_rss,
            llama_pid=llama_pid,
            reaped_clean=pi_reaped and backend_reaped,
            ts_cst=iso_cst(),
        )

    def run_interactive(self, *, thinking: str | None = None) -> int:
        base_url_v1, api_key, _ = self._ensure_backend()
        self._write_isolated_models_json(base_url_v1)
        env = self._build_env(api_key, approval_mode=self.config.approval_mode)
        argv = self._build_argv(prompt=None, mode=None, no_session=False, thinking=thinking, interactive=True)

        proc = subprocess.Popen(
            argv,
            cwd=str(self.workspace_dir),
            env=env,
            start_new_session=False,
        )
        self._active_pi_proc = proc
        self.killswitch.register_process(proc.pid, pgid=os.getpgid(proc.pid), label="isolated-pi-tui")
        prev_handlers: dict[int, Any] = {}

        def _on_term_or_hup(signum: int, _frame: Any) -> None:
            raise SystemExit(128 + signum)

        for sig_name in ("SIGHUP", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    prev_handlers[sig] = signal.signal(sig, _on_term_or_hup)
                except (OSError, ValueError):
                    pass

        try:
            return int(proc.wait())
        except KeyboardInterrupt:
            proc.send_signal(signal.SIGINT)
            return int(proc.wait())
        except SystemExit:
            _reap_process_group(proc.pid, term_grace_s=min(2.0, self.config.term_grace_s))
            raise
        finally:
            for sig, prev in prev_handlers.items():
                try:
                    signal.signal(sig, prev)
                except (OSError, ValueError):
                    pass
            self.killswitch.unregister_process(proc.pid)
            self._active_pi_proc = None
            if self._owns_llama:
                self.reap_all()

    def reap_all(self) -> dict[str, Any]:
        pi_gone = True
        if self._active_pi_proc is not None and self._active_pi_proc.poll() is None:
            pid = self._active_pi_proc.pid
            pi_gone = _reap_process_group(pid, term_grace_s=self.config.term_grace_s)
            try:
                self._active_pi_proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
            self._active_pi_proc = None

        llama_gone = True
        if self._llama is not None:
            self._llama.stop()
            llama_gone = not self._llama.is_running()

        return {"pi_reaped": pi_gone, "llama_reaped": llama_gone, "ts_cst": iso_cst()}
