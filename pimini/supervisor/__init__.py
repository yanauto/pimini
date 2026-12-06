def __getattr__(name: str):
    if name in {"DaemonConfig", "FileChangeFilter", "TierMinus1Daemon", "TierMinusOneDaemon", "is_on_ac_power"}:
        from pimini.supervisor import daemon

        return getattr(daemon, name)
    if name in {"LlamaServerConfig", "LlamaServerManager", "LlamaSupervisor", "measure_process_rss_mb"}:
        from pimini.supervisor import llama_mgr

        return getattr(llama_mgr, name)
    if name in {"PiRunResult", "PiSessionSupervisor", "PiSupervisorConfig", "resolve_extension_entry", "resolve_isolated_pi_cli"}:
        from pimini.supervisor import pi_mgr

        return getattr(pi_mgr, name)
    raise AttributeError(f"module 'pimini.supervisor' has no attribute {name!r}")


__all__ = [
    "DaemonConfig",
    "FileChangeFilter",
    "LlamaServerConfig",
    "LlamaServerManager",
    "LlamaSupervisor",
    "PiRunResult",
    "PiSessionSupervisor",
    "PiSupervisorConfig",
    "TierMinus1Daemon",
    "TierMinusOneDaemon",
    "is_on_ac_power",
    "measure_process_rss_mb",
    "resolve_extension_entry",
    "resolve_isolated_pi_cli",
]
