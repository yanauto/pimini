from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pimini.timeutil import iso_cst


def _default_state_dir() -> Path:
    env = os.environ.get("PIMINI_STATE_DIR")
    if env:
        return Path(env)
    return Path.cwd() / ".pimini"


def _cmd_init(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir)
    for sub in ("events", "events_done", "memory", "reports", "routines", "sessions", "staging"):
        (state_dir / sub).mkdir(parents=True, exist_ok=True)
    cfg_path = state_dir / "config.json"
    if not cfg_path.exists() or args.force:
        cfg = {
            "version": "0.1.0",
            "created_at_cst": iso_cst(),
            "workspace_dir": str(Path(args.workspace).resolve()),
            "llm_base_url": args.base_url,
            "model": args.model,
            "sandbox_mode": "seatbelt" if sys.platform == "darwin" else "none_isolated_dir",
            "idle_ttl_s": 120.0,
        }
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"initialized": str(state_dir.resolve()), "config": str(cfg_path.resolve())}, indent=2))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from pimini.api import run_task

    res = run_task(
        workspace_dir=Path(args.workspace),
        state_dir=Path(args.state_dir),
        prompt=args.prompt,
        llm_base_url=args.base_url,
        model=args.model,
        api_key=args.api_key or os.environ.get("PIMINI_API_KEY", ""),
        sandbox_mode=args.sandbox,
        max_turns=args.max_turns,
        max_wall_clock_s=args.timeout,
        enable_grounding=not args.no_grounding,
        enable_memory=not args.no_memory,
    )
    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(res.final_text)
        if res.pending_approvals:
            print("\nPending approvals:")
            for item in res.pending_approvals:
                print(
                    f"  - {item['approval_id']} [{item['risk_category']}] hash={item['plan_sha256'][:8]} :: {item['summary']}"
                )
    return 0 if res.error is None else 1


def _cmd_daemon(args: argparse.Namespace) -> int:
    from pimini.supervisor.daemon import DaemonConfig, TierMinus1Daemon

    state_dir = Path(args.state_dir)
    workspace_dir = Path(args.workspace)
    supervisor = None
    if args.model_path:
        from pimini.supervisor.llama_mgr import LlamaServerConfig, LlamaSupervisor

        lcfg = LlamaServerConfig(
            model_path=args.model_path,
            binary=args.llama_bin,
            port=args.port,
            ctx_size=args.ctx_size,
            n_parallel=args.parallel,
            cache_type_k=args.cache_type_k,
            cache_type_v=args.cache_type_v,
            cache_ram_mib=args.cache_ram,
            idle_ttl_s=args.idle_ttl,
            lora_path=args.lora,
            slot_save_path=args.slot_save_path,
        )
        supervisor = LlamaSupervisor(lcfg, state_dir=state_dir)

    daemon = TierMinus1Daemon(
        DaemonConfig(
            state_dir=state_dir,
            workspace_dir=workspace_dir,
            poll_interval_s=args.poll_interval,
            model=args.model,
            sandbox_mode=args.sandbox,
        ),
        supervisor=supervisor,
    )
    if args.once:
        out = daemon.run_once()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    daemon.serve_forever(max_ticks=args.max_ticks)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from pimini.sandbox.approval import ApprovalGate

    state_dir = Path(args.state_dir)
    status_file = state_dir / "daemon_status.json"
    daemon_info = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {"running": False}
    pending = ApprovalGate(state_dir).list_items(status="PENDING_APPROVAL") if (state_dir / "approvals.db").exists() else []
    print(
        json.dumps(
            {
                "state_dir": str(state_dir.resolve()),
                "ts_cst": iso_cst(),
                "daemon": daemon_info,
                "pending_approvals": len(pending),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_approvals(args: argparse.Namespace) -> int:
    from pimini.sandbox.approval import ApprovalGate

    gate = ApprovalGate(Path(args.state_dir))
    items = gate.list_items(status=None if args.all else "PENDING_APPROVAL")
    if args.json:
        print(json.dumps([i.to_dict() for i in items], ensure_ascii=False, indent=2))
        return 0
    if not items:
        print("No approvals matching filter.")
        return 0
    for i in items:
        print(f"{i.approval_id}  {i.status:<16}  {i.plan_sha256[:8]}  [{i.risk_category}]  {i.summary}")
        if i.unified_diff:
            print(i.unified_diff.rstrip())
    return 0


def _cmd_approve(args: argparse.Namespace) -> int:
    from pimini.sandbox.approval import ApprovalGate
    from pimini.sandbox.staging import StagingArea

    state_dir = Path(args.state_dir)
    gate = ApprovalGate(state_dir)
    item = gate.approve(args.approval_id, args.hash)
    promoted_path = None
    if item.action_type == "staged_promotion" and args.workspace:
        area = StagingArea(Path(args.workspace), state_dir, item.task_id)
        promoted_path = str(area.promote(item, gate))
    print(
        json.dumps(
            {"approval_id": item.approval_id, "status": item.status, "promoted_path": promoted_path},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_reject(args: argparse.Namespace) -> int:
    from pimini.sandbox.approval import ApprovalGate

    item = ApprovalGate(Path(args.state_dir)).reject(args.approval_id)
    print(json.dumps({"approval_id": item.approval_id, "status": item.status}, ensure_ascii=False, indent=2))
    return 0


def _cmd_memory(args: argparse.Namespace) -> int:
    from pimini.memory.store import MemoryStore

    store = MemoryStore(Path(args.state_dir))
    if args.mem_cmd == "diff":
        diff = store.memory_diff()
        print(diff if diff else "No memory changes since last approved baseline.")
        return 0
    if args.mem_cmd == "approve-baseline":
        p = store.approve_markdown_baseline()
        print(f"Approved memory baseline written to {p}")
        return 0
    return 1


def _cmd_kill(args: argparse.Namespace) -> int:
    from pimini.core.killswitch import KillSwitch

    ks = KillSwitch(Path(args.state_dir))
    res = ks.send_remote_kill()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_undo(args: argparse.Namespace) -> int:
    from pimini.sandbox.undo import list_undo_tasks, rollback_undo_task

    state_dir = Path(args.undo_state_dir or args.state_dir)
    workspace_dir = Path(args.workspace) if args.workspace else None

    if args.list:
        tasks = list_undo_tasks(state_dir, workspace_dir)
        if args.json:
            print(json.dumps([t.to_dict() for t in tasks], ensure_ascii=False, indent=2))
            return 0
        if not tasks:
            print("No undo snapshots found.")
            return 0
        for t in tasks:
            status = f"rolled_back({t.rolled_back_at_cst})" if t.rolled_back_at_cst else "active"
            print(f"{t.task_id}  {status:<34}  {t.entry_count} ops  {', '.join(t.rel_paths)}")
        return 0

    try:
        res = rollback_undo_task(
            state_dir,
            task_id=args.task_id,
            workspace_dir=workspace_dir,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            sys.stderr.write(f"Error: {exc}\n")
        return 1

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        prefix = "[DRY-RUN] " if res["dry_run"] else ""
        print(f"{prefix}Rolled back task {res['task_id']} in {res['workspace_dir']}:")
        for act in res["actions"]:
            print(f"  #{act['seq']} {act['action']}: {act['rel_path']}")
    return 0


def _cmd_pi(args: argparse.Namespace) -> int:
    from pimini.supervisor.pi_mgr import PiSessionSupervisor, PiSupervisorConfig

    state_dir = Path(args.pi_state_dir or args.state_dir)
    norm_approval = "queue" if args.approval_mode == "strict" else args.approval_mode
    cfg = PiSupervisorConfig(
        workspace_dir=Path(args.workspace),
        state_dir=state_dir,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key or os.environ.get("PIMINI_API_KEY", ""),
        model_path=args.model_path,
        llama_bin=args.llama_bin,
        port=args.port,
        ctx_size=args.ctx_size,
        n_parallel=args.parallel,
        cache_type_k=args.cache_type_k,
        cache_type_v=args.cache_type_v,
        cache_ram_mib=args.cache_ram,
        idle_ttl_s=args.idle_ttl,
        lora_path=args.lora,
        slot_save_path=args.slot_save_path,
        sandbox_mode=args.sandbox,
        approval_mode=norm_approval,
        enable_memory=args.enable_memory,
        pi_cli_path=args.pi_cli or None,
    )
    sup = PiSessionSupervisor(cfg)
    if args.prompt is not None:
        # Headless -p runs remain non-interactive queue/strict so unattended prompts never silently mutate disk.
        headless_mode = "queue" if norm_approval in ("auto", "ask") else norm_approval
        res = sup.run_prompt(
            args.prompt,
            mode=args.mode,
            timeout_s=args.timeout,
            approval_mode=headless_mode,
            thinking=args.thinking or None,
        )
        if args.json:
            print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        else:
            if res.stdout:
                sys.stdout.write(res.stdout)
            if res.stderr:
                sys.stderr.write(res.stderr)
        return res.exit_code
    return sup.run_interactive(thinking=args.thinking or None)


def _parse_kv_defaults(items: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"--default must be key=value, got {raw!r}")
        k, v = raw.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"--default key cannot be empty in {raw!r}")
        parsed[k] = v.strip()
    return parsed


def _cmd_routines(args: argparse.Namespace) -> int:
    from pimini.supervisor.routines import (
        RoutineSpec,
        compute_routine_stats,
        list_routines,
        remove_routine,
        routines_dir,
        save_routine,
    )

    state_dir = Path(getattr(args, "routines_state_dir", None) or args.state_dir)
    cmd = args.routines_cmd

    if cmd == "list":
        items = list_routines(state_dir)
        if args.json:
            print(json.dumps([r.to_dict() for r in items], ensure_ascii=False, indent=2))
            return 0
        if not items:
            print("No routines configured.")
            return 0
        for r in items:
            tools_str = ",".join(r.allowed_tools)
            status = "enabled" if r.enabled else "disabled"
            print(
                f"{r.routine_id:<24}  {status:<8}  every={int(r.interval_s):>5}s  "
                f"tools=[{tools_str}]  defaults={len(r.defaults)}  watch={len(r.watch_paths)}"
            )
        return 0

    if cmd == "add":
        try:
            new_defaults = _parse_kv_defaults(args.default)
            existing_path = routines_dir(state_dir) / f"{args.routine_id.strip()}.json"
            existing: RoutineSpec | None = None
            if existing_path.is_file():
                existing = RoutineSpec.from_dict(
                    json.loads(existing_path.read_text(encoding="utf-8")),
                    fallback_id=args.routine_id.strip(),
                )
            prompt = args.prompt if args.prompt is not None else (existing.micro_prompt if existing else "")
            if not prompt:
                raise ValueError("--prompt is required when creating a new routine")
            if args.tools is not None:
                tools = tuple(t.strip() for t in args.tools.split(",") if t.strip())
            elif existing is not None:
                tools = existing.allowed_tools
            else:
                tools = ("search", "read")
            merged_defaults = dict(existing.defaults) if existing is not None else {}
            merged_defaults.update(new_defaults)
            watch_paths = tuple(args.watch) if args.watch else (existing.watch_paths if existing is not None else ())
            interval_s = args.interval if args.interval is not None else (existing.interval_s if existing is not None else 3600.0)
            spec = RoutineSpec(
                routine_id=args.routine_id,
                micro_prompt=prompt,
                allowed_tools=tools,
                defaults=merged_defaults,
                watch_paths=watch_paths,
                interval_s=interval_s,
                urgent=bool(args.urgent or (existing.urgent if existing is not None else False)),
                workspace_dir=args.workspace if args.workspace is not None else (existing.workspace_dir if existing else None),
                model=args.model if args.model is not None else (existing.model if existing else None),
                created_at_cst=existing.created_at_cst if existing is not None else "",
            )
            saved_path = save_routine(state_dir, spec)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            if args.json:
                print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
            else:
                sys.stderr.write(f"Error: {exc}\n")
            return 1

        payload = {"saved": str(saved_path.resolve()), "routine": spec.to_dict()}
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(
                f"Saved routine '{spec.routine_id}' -> {saved_path} "
                f"(tools={','.join(spec.allowed_tools)}, defaults={len(spec.defaults)}, interval={int(spec.interval_s)}s)"
            )
        return 0

    if cmd == "stats":
        report = compute_routine_stats(state_dir, days=args.days, ask_threshold=args.threshold)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        rows = report["routines"]
        if not rows:
            print(f"No routine telemetry in last {report['window_days']} day(s) ({report['from_date_cst']}..{report['to_date_cst']} CST).")
            return 0
        print(
            f"Routine telemetry ({report['from_date_cst']}..{report['to_date_cst']} CST, "
            f"runs={report['total_runs']}, overall_silent={report['overall_silent_rate']*100:.1f}%, "
            f"threshold={report['ask_threshold']:.2f} asks/day):"
        )
        for row in rows:
            flag = "  [TUNE DEFAULTS]" if row["needs_default_tuning"] else ""
            print(
                f"  {row['routine_id']:<24}  runs={row['runs']:>3}  silent={row['silent_rate']*100:>5.1f}%  "
                f"asks={row['total_asks']:>3}  asks/day={row['asks_per_day']:>5.2f}  defaults={row['defaults_count']}{flag}"
            )
            if row.get("tuning_hint"):
                print(f"    -> {row['tuning_hint']}")
        return 0

    if cmd == "remove":
        try:
            removed = remove_routine(state_dir, args.routine_id)
        except ValueError as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return 1
        if args.json:
            print(json.dumps({"routine_id": args.routine_id, "removed": removed}, ensure_ascii=False, indent=2))
        else:
            print(f"Removed routine '{args.routine_id}'." if removed else f"Routine '{args.routine_id}' not found.")
        return 0 if removed else 1

    return 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    import platform
    import shutil

    from pimini.sandbox.docker_drv import is_bwrap_available, is_docker_available
    from pimini.sandbox.seatbelt import is_seatbelt_available
    from pimini.supervisor.daemon import is_on_ac_power
    from pimini.supervisor.llama_mgr import measure_process_rss_mb

    report = {
        "ts_cst": iso_cst(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "self_rss_mb": measure_process_rss_mb(os.getpid()),
        "seatbelt_available": is_seatbelt_available(),
        "docker_available": is_docker_available(),
        "bwrap_available": is_bwrap_available(),
        "llama_server_path": shutil.which("llama-server"),
        "on_ac_power": is_on_ac_power(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pimini", description="PiMini v0.1 ultra-lean local assistant harness")
    p.add_argument("--state-dir", default=str(_default_state_dir()), help="PiMini state directory")
    sub = p.add_subparsers(dest="command", required=True)

    sp_init = sub.add_parser("init", help="Initialize PiMini state directory")
    sp_init.add_argument("--workspace", default=".", help="Default workspace directory")
    sp_init.add_argument("--base-url", default="http://127.0.0.1:18088", help="LLM OpenAI-compatible base URL")
    sp_init.add_argument("--model", default="local", help="Default model name")
    sp_init.add_argument("--force", action="store_true", help="Overwrite existing config.json")
    sp_init.set_defaults(func=_cmd_init)

    sp_ask = sub.add_parser("ask", help="Run a single sandboxed task")
    sp_ask.add_argument("prompt", help="Task prompt")
    sp_ask.add_argument("--workspace", default=".", help="Target workspace directory")
    sp_ask.add_argument("--base-url", default="http://127.0.0.1:18088", help="LLM base URL")
    sp_ask.add_argument("--model", default="local", help="Model ID")
    sp_ask.add_argument("--api-key", default="", help="Optional API key")
    sp_ask.add_argument("--sandbox", default="seatbelt" if sys.platform == "darwin" else "none_isolated_dir")
    sp_ask.add_argument("--max-turns", type=int, default=12)
    sp_ask.add_argument("--timeout", type=float, default=120.0)
    sp_ask.add_argument("--no-grounding", action="store_true")
    sp_ask.add_argument("--no-memory", action="store_true")
    sp_ask.add_argument("--json", action="store_true")
    sp_ask.set_defaults(func=_cmd_ask)

    sp_daemon = sub.add_parser("daemon", help="Run Tier -1 always-on event daemon (<25 MB RSS)")
    sp_daemon.add_argument("--workspace", default=".")
    sp_daemon.add_argument("--model", default="local")
    sp_daemon.add_argument("--model-path", default="", help="Optional GGUF path for managed llama-server")
    sp_daemon.add_argument("--llama-bin", default="llama-server")
    sp_daemon.add_argument("--port", type=int, default=18088)
    sp_daemon.add_argument("--ctx-size", type=int, default=131072)
    sp_daemon.add_argument("-np", "--parallel", dest="parallel", type=int, default=1, help="Concurrent llama-server slots (default 1)")
    sp_daemon.add_argument("-ctk", "--cache-type-k", dest="cache_type_k", default="q4_0", help="KV cache K quantization (default q4_0)")
    sp_daemon.add_argument("-ctv", "--cache-type-v", dest="cache_type_v", default="q4_0", help="KV cache V quantization (default q4_0)")
    sp_daemon.add_argument("--cache-ram", dest="cache_ram", type=int, default=1024, help="Prompt cache RAM limit in MiB (default 1024)")
    sp_daemon.add_argument("--idle-ttl", type=float, default=120.0)
    sp_daemon.add_argument("--lora", default=None)
    sp_daemon.add_argument("--slot-save-path", default=None)
    sp_daemon.add_argument("--sandbox", default="seatbelt" if sys.platform == "darwin" else "none_isolated_dir")
    sp_daemon.add_argument("--poll-interval", type=float, default=1.0)
    sp_daemon.add_argument("--once", action="store_true")
    sp_daemon.add_argument("--max-ticks", type=int, default=None)
    sp_daemon.set_defaults(func=_cmd_daemon)

    sp_status = sub.add_parser("status", help="Show daemon and approval queue status")
    sp_status.set_defaults(func=_cmd_status)

    sp_aprs = sub.add_parser("approvals", help="List pending approvals")
    sp_aprs.add_argument("--all", action="store_true", help="Show decided approvals too")
    sp_aprs.add_argument("--json", action="store_true")
    sp_aprs.set_defaults(func=_cmd_approvals)

    sp_apr = sub.add_parser("approve", help="Approve a pending action by ID and plan hash prefix")
    sp_apr.add_argument("approval_id")
    sp_apr.add_argument("--hash", required=True, help="First 6+ hex chars of plan_sha256")
    sp_apr.add_argument("--workspace", default=None, help="Workspace dir (promotes staged files if given)")
    sp_apr.set_defaults(func=_cmd_approve)

    sp_rej = sub.add_parser("reject", help="Reject a pending approval")
    sp_rej.add_argument("approval_id")
    sp_rej.set_defaults(func=_cmd_reject)

    sp_mem = sub.add_parser("memory", help="Inspect or baseline Tier-1 memory")
    mem_sub = sp_mem.add_subparsers(dest="mem_cmd", required=True)
    mem_sub.add_parser("diff", help="Show unified diff since last approved memory baseline")
    mem_sub.add_parser("approve-baseline", help="Mark current MEMORY.md as approved baseline")
    sp_mem.set_defaults(func=_cmd_memory)

    sp_kill = sub.add_parser("kill", help="Out-of-band SIGKILL all registered worker process groups")
    sp_kill.set_defaults(func=_cmd_kill)

    sp_doc = sub.add_parser("doctor", help="Check local sandbox, llama-server, RSS, and power status")
    sp_doc.set_defaults(func=_cmd_doctor)

    sp_undo = sub.add_parser("undo", help="Roll back automatic pre-edit workspace snapshots from interactive auto mode")
    sp_undo.add_argument("--task-id", default=None, help="Specific task_id to roll back (defaults to latest active task)")
    sp_undo.add_argument("--workspace", default=None, help="Workspace directory (defaults to manifest workspace_dir)")
    sp_undo.add_argument("--state-dir", dest="undo_state_dir", default=None, help="PiMini state directory")
    sp_undo.add_argument("--list", action="store_true", help="List available undo snapshots")
    sp_undo.add_argument("--dry-run", action="store_true", help="Show rollback plan without modifying files")
    sp_undo.add_argument("--json", action="store_true", help="Emit JSON output")
    sp_undo.set_defaults(func=_cmd_undo)

    sp_rt = sub.add_parser("routines", help="Manage per-routine micro-prompts, scoped tools, and asks/day telemetry")
    rt_sub = sp_rt.add_subparsers(dest="routines_cmd", required=True)

    rt_list = rt_sub.add_parser("list", help="List configured routines")
    rt_list.add_argument("--state-dir", dest="routines_state_dir", default=None)
    rt_list.add_argument("--json", action="store_true")

    rt_add = rt_sub.add_parser("add", help="Create or update a scoped background routine")
    rt_add.add_argument("routine_id", help="Routine identifier (e.g. daily_inbox_digest)")
    rt_add.add_argument("--prompt", default=None, help="Short routine micro-prompt (required for new routine)")
    rt_add.add_argument("--tools", default=None, help="Comma-separated allowed tool subset (default: search,read)")
    rt_add.add_argument("--default", action="append", default=[], help="Default rule key=value (repeatable)")
    rt_add.add_argument("--watch", action="append", default=[], help="Watched path for 0-LLM SHA-256 skip (repeatable)")
    rt_add.add_argument("--interval", type=float, default=None, help="Run interval in seconds (default: 3600)")
    rt_add.add_argument("--urgent", action="store_true", help="Allow running on battery power")
    rt_add.add_argument("--workspace", default=None, help="Optional routine workspace override")
    rt_add.add_argument("--model", default=None, help="Optional routine model override")
    rt_add.add_argument("--state-dir", dest="routines_state_dir", default=None)
    rt_add.add_argument("--json", action="store_true")

    rt_stats = rt_sub.add_parser("stats", help="Show per-routine asks/day and silent completion rate")
    rt_stats.add_argument("--days", type=int, default=7, help="Lookback window in Beijing calendar days (default: 7)")
    rt_stats.add_argument("--threshold", type=float, default=0.5, help="asks/day threshold flagging missing defaults (default: 0.5)")
    rt_stats.add_argument("--state-dir", dest="routines_state_dir", default=None)
    rt_stats.add_argument("--json", action="store_true")

    rt_rm = rt_sub.add_parser("remove", help="Remove a configured routine")
    rt_rm.add_argument("routine_id")
    rt_rm.add_argument("--state-dir", dest="routines_state_dir", default=None)
    rt_rm.add_argument("--json", action="store_true")

    sp_rt.set_defaults(func=_cmd_routines)

    sp_pi = sub.add_parser("pi", help="Launch isolated pi 1.8.0 with pimini-pi-ext + managed llama-server")
    sp_pi.add_argument("-p", "--prompt", default=None, help="Run a single non-interactive prompt")
    sp_pi.add_argument("--workspace", default=".", help="Target workspace directory")
    sp_pi.add_argument("--state-dir", dest="pi_state_dir", default=None, help="Isolated PiMini state directory")
    sp_pi.add_argument("--model", default="local", help="Model ID")
    sp_pi.add_argument("--model-path", default="", help="Local GGUF path for lazily managed llama-server")
    sp_pi.add_argument("--base-url", default="", help="Existing OpenAI-compatible server URL (skips spawning llama-server)")
    sp_pi.add_argument("--api-key", default="", help="Optional API key")
    sp_pi.add_argument("--llama-bin", default="llama-server", help="Path to llama-server binary")
    sp_pi.add_argument("--port", type=int, default=18088)
    sp_pi.add_argument("--ctx-size", type=int, default=131072)
    sp_pi.add_argument("-np", "--parallel", dest="parallel", type=int, default=1, help="Concurrent llama-server slots (default 1)")
    sp_pi.add_argument("-ctk", "--cache-type-k", dest="cache_type_k", default="q4_0", help="KV cache K quantization (default q4_0)")
    sp_pi.add_argument("-ctv", "--cache-type-v", dest="cache_type_v", default="q4_0", help="KV cache V quantization (default q4_0)")
    sp_pi.add_argument("--cache-ram", dest="cache_ram", type=int, default=1024, help="Prompt cache RAM limit in MiB (default 1024)")
    sp_pi.add_argument("--idle-ttl", type=float, default=120.0)
    sp_pi.add_argument("--lora", default=None)
    sp_pi.add_argument("--slot-save-path", default=None)
    sp_pi.add_argument("--sandbox", default="seatbelt" if sys.platform == "darwin" else "none_isolated_dir")
    sp_pi.add_argument(
        "--approval-mode",
        default="auto",
        choices=("auto", "ask", "queue", "strict"),
        help="auto: 0-popup workspace edits/offline scripts/web + undo snapshots (confirm deletes/network); ask: confirm every edit/script; queue|strict: read-only + staging",
    )
    sp_pi.add_argument("--enable-memory", action="store_true")
    sp_pi.add_argument("--mode", default="text", choices=("text", "json"))
    sp_pi.add_argument("--thinking", default="", help="Optional pi thinking level (off, minimal, low, medium, high)")
    sp_pi.add_argument("--timeout", type=float, default=120.0)
    sp_pi.add_argument("--pi-cli", default="", help="Override isolated pi dist/cli.js path")
    sp_pi.add_argument("--json", action="store_true", help="Emit PiRunResult JSON envelope")
    sp_pi.set_defaults(func=_cmd_pi)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
