import { spawn } from "node:child_process";
import { existsSync, mkdirSync, realpathSync, statSync } from "node:fs";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";

export const SANDBOX_EXEC_BIN = "/usr/bin/sandbox-exec";

const SYSTEM_READ_ROOTS: readonly string[] = [
	"/bin",
	"/sbin",
	"/usr/bin",
	"/usr/sbin",
	"/usr/lib",
	"/usr/libexec",
	"/usr/share",
	"/System",
	"/Library/Frameworks",
	"/Library/Preferences",
	"/dev",
	"/private/var/select",
	"/private/var/db",
	"/private/etc/localtime",
];

export class PathContainmentError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "PathContainmentError";
	}
}

export interface SandboxPolicy {
	workspaceDir: string;
	stagingDir: string;
	mode: "seatbelt" | "none_isolated_dir";
	readPaths: string[];
	writePaths: string[];
	deniedPaths: string[];
	allowNetwork: boolean;
	maxWallClockMs: number;
	maxOutputBytes: number;
}

export interface ExecResult {
	exitCode: number;
	stdout: string;
	stderr: string;
	truncated: boolean;
	durationMs: number;
	timedOut: boolean;
	sandboxMode: string;
}

export function canonicalPath(rawPath: string): string {
	// Match Python os.path.realpath: resolve symlink prefixes even when leaf does not yet exist.
	const abs = resolve(rawPath);
	try {
		return realpathSync(abs);
	} catch {
		const missing: string[] = [];
		let cur = abs;
		while (true) {
			const parent = dirname(cur);
			missing.unshift(cur.slice(parent.length).replace(/^[/\\]+/, ""));
			if (parent === cur) {
				return abs;
			}
			cur = parent;
			try {
				const realParent = realpathSync(cur);
				return join(realParent, ...missing);
			} catch {
				continue;
			}
		}
	}
}

export function isSubpath(child: string, parent: string): boolean {
	const c = canonicalPath(child);
	const p = canonicalPath(parent);
	const rel = relative(p, c);
	return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
}

export function resolveContainedPath(workspaceDir: string, rawPath: string): string {
	const cleaned = rawPath.trim().replace(/^@/, "");
	if (!cleaned) {
		throw new PathContainmentError("empty path");
	}
	const wsReal = canonicalPath(workspaceDir);
	const candidate = isAbsolute(cleaned) ? cleaned : join(wsReal, cleaned);
	const resolved = canonicalPath(candidate);
	if (!isSubpath(resolved, wsReal)) {
		throw new PathContainmentError(`path escapes workspace: ${rawPath} -> ${resolved}`);
	}
	return resolved;
}

export function toRelativePosix(workspaceDir: string, resolvedPath: string): string {
	const wsReal = canonicalPath(workspaceDir);
	const rel = relative(wsReal, resolvedPath);
	return rel.split(sep).join("/") || ".";
}

export function isSeatbeltAvailable(): boolean {
	return process.platform === "darwin" && existsSync(SANDBOX_EXEC_BIN);
}

export function createSandboxPolicy(options: {
	workspaceDir: string;
	stagingDir: string;
	mode?: "seatbelt" | "none_isolated_dir";
	allowWorkspaceWrite?: boolean;
	allowNetwork?: boolean;
	maxWallClockMs?: number;
	maxOutputBytes?: number;
}): SandboxPolicy {
	const wsReal = canonicalPath(options.workspaceDir);
	const stageReal = canonicalPath(options.stagingDir);
	const mode = options.mode ?? (isSeatbeltAvailable() ? "seatbelt" : "none_isolated_dir");
	// Only grant workspace write for a single explicitly approved action; never outside workspaceDir.
	const writePaths = options.allowWorkspaceWrite ? [wsReal, stageReal] : [stageReal];
	return {
		workspaceDir: wsReal,
		stagingDir: stageReal,
		mode,
		readPaths: [wsReal, stageReal],
		writePaths,
		deniedPaths: [],
		allowNetwork: Boolean(options.allowNetwork),
		maxWallClockMs: options.maxWallClockMs ?? 30_000,
		maxOutputBytes: options.maxOutputBytes ?? 65_536,
	};
}

function sbplQuote(p: string): string {
	if (/["\\\n\r\0]/.test(p)) {
		throw new Error(`unsafe characters for Seatbelt profile path: ${p}`);
	}
	return `"${p}"`;
}

export function generateSeatbeltProfile(
	policy: SandboxPolicy,
	extraRoRoots: readonly string[] = [],
): string {
	const lines: string[] = [
		"(version 1)",
		"(deny default)",
		"(allow process-exec process-fork signal)",
		"(allow sysctl-read)",
		"(allow mach-lookup)",
		// Required by dyld on macOS 27.x; omitting causes immediate SIGABRT (exit 134).
		"(allow file-map-executable)",
		"(allow file-read-metadata)",
		// Required by /bin/sh startup on macOS 27.x; literal "/" grants no child directory access.
		'(allow file-read* (literal "/"))',
	];

	const networkExtraRoots = policy.allowNetwork
		? ["/private/etc/ssl", "/private/var/run/resolv.conf"]
		: [];
	const roCandidates: string[] = [];
	for (const root of [...SYSTEM_READ_ROOTS, ...networkExtraRoots, ...extraRoRoots, ...policy.readPaths]) {
		const real = canonicalPath(root);
		if (!roCandidates.includes(real)) {
			roCandidates.push(real);
		}
	}

	for (const p of roCandidates) {
		const q = sbplQuote(p);
		let isFile = false;
		try {
			isFile = statSync(p).isFile();
		} catch {
			isFile = false;
		}
		lines.push(isFile ? `(allow file-read* (literal ${q}))` : `(allow file-read* (subpath ${q}))`);
	}

	lines.push('(allow file-write* (literal "/dev/null") (literal "/dev/tty"))');
	for (const wp of policy.writePaths) {
		lines.push(`(allow file-write* (subpath ${sbplQuote(canonicalPath(wp))}))`);
	}

	lines.push(policy.allowNetwork ? "(allow network*)" : "(deny network*)");

	// SBPL last-rule-wins: place explicit denies after allows so denied paths always override.
	for (const dp of policy.deniedPaths) {
		const real = canonicalPath(dp);
		const q = sbplQuote(real);
		let isFile = false;
		try {
			isFile = statSync(real).isFile();
		} catch {
			isFile = false;
		}
		if (isFile) {
			lines.push(`(deny file-read* (literal ${q}))`);
			lines.push(`(deny file-write* (literal ${q}))`);
		} else {
			lines.push(`(deny file-read* (subpath ${q}))`);
			lines.push(`(deny file-write* (subpath ${q}))`);
		}
	}

	return `${lines.join("\n")}\n`;
}

function minimalEnv(policy: SandboxPolicy): Record<string, string> {
	return {
		PATH: "/usr/bin:/bin:/usr/sbin:/sbin",
		LANG: "C.UTF-8",
		LC_ALL: "C.UTF-8",
		TZ: "Asia/Shanghai",
		HOME: policy.stagingDir,
		TMPDIR: policy.stagingDir,
		PIMINI_WORKSPACE: policy.workspaceDir,
		PIMINI_STAGING: policy.stagingDir,
	};
}

function execProcess(
	bin: string,
	args: string[],
	policy: SandboxPolicy,
	cwd: string,
	sandboxMode: string,
	timeoutMs: number,
	signal?: AbortSignal,
): Promise<ExecResult> {
	return new Promise((resolvePromise) => {
		const started = performance.now();
		const child = spawn(bin, args, {
			cwd,
			env: minimalEnv(policy),
			stdio: ["ignore", "pipe", "pipe"],
			detached: true,
		});

		const outChunks: Buffer[] = [];
		const errChunks: Buffer[] = [];
		let outBytes = 0;
		let errBytes = 0;
		let truncated = false;
		let timedOut = false;
		let settled = false;

		const killGroup = () => {
			if (child.pid) {
				try {
					process.kill(-child.pid, "SIGKILL");
				} catch {
					try {
						child.kill("SIGKILL");
					} catch {
						// already exited
					}
				}
			}
		};

		const timer = setTimeout(() => {
			timedOut = true;
			killGroup();
		}, Math.max(100, timeoutMs));

		const onAbort = () => {
			timedOut = true;
			killGroup();
		};
		if (signal) {
			if (signal.aborted) {
				onAbort();
			} else {
				signal.addEventListener("abort", onAbort, { once: true });
			}
		}

		child.stdout?.on("data", (chunk: Buffer) => {
			if (outBytes < policy.maxOutputBytes) {
				const keep = chunk.subarray(0, policy.maxOutputBytes - outBytes);
				outChunks.push(keep);
				outBytes += keep.length;
				if (keep.length < chunk.length) {
					truncated = true;
				}
			} else {
				truncated = true;
			}
		});

		child.stderr?.on("data", (chunk: Buffer) => {
			if (errBytes < policy.maxOutputBytes) {
				const keep = chunk.subarray(0, policy.maxOutputBytes - errBytes);
				errChunks.push(keep);
				errBytes += keep.length;
				if (keep.length < chunk.length) {
					truncated = true;
				}
			} else {
				truncated = true;
			}
		});

		const finish = (code: number | null, sig: NodeJS.Signals | null) => {
			if (settled) return;
			settled = true;
			clearTimeout(timer);
			if (signal) {
				signal.removeEventListener("abort", onAbort);
			}
			const durationMs = performance.now() - started;
			let exitCode = code ?? -1;
			if (timedOut) {
				exitCode = 124;
			} else if (code === null && sig) {
				exitCode = -1;
			}
			resolvePromise({
				exitCode,
				stdout: Buffer.concat(outChunks).toString("utf8"),
				stderr: Buffer.concat(errChunks).toString("utf8"),
				truncated,
				durationMs,
				timedOut,
				sandboxMode,
			});
		};

		child.on("error", (err) => {
			errChunks.push(Buffer.from(String(err.message || err), "utf8"));
			finish(-1, null);
		});
		child.on("close", (code, sig) => finish(code, sig));
	});
}

export async function runSandboxed(
	policy: SandboxPolicy,
	command: string | string[],
	options?: {
		cwd?: string;
		extraRoRoots?: readonly string[];
		timeoutMs?: number;
		signal?: AbortSignal;
	},
): Promise<ExecResult> {
	mkdirSync(policy.stagingDir, { recursive: true });
	const runCwd = options?.cwd ? canonicalPath(options.cwd) : policy.workspaceDir;
	const timeoutMs = options?.timeoutMs ?? policy.maxWallClockMs;
	const cmdArgv = typeof command === "string" ? ["/bin/sh", "-c", command] : command;

	if (policy.mode === "seatbelt" && isSeatbeltAvailable()) {
		const profile = generateSeatbeltProfile(policy, options?.extraRoRoots ?? []);
		return execProcess(
			SANDBOX_EXEC_BIN,
			["-p", profile, ...cmdArgv],
			policy,
			runCwd,
			"seatbelt",
			timeoutMs,
			options?.signal,
		);
	}
	return execProcess(
		cmdArgv[0],
		cmdArgv.slice(1),
		policy,
		runCwd,
		"none_isolated_dir",
		timeoutMs,
		options?.signal,
	);
}
