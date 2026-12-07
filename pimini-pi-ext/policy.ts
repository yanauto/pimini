import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { appendFileSync, chmodSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";

import { isoCst } from "./contract.ts";
import {
	PathContainmentError,
	canonicalPath,
	isSubpath,
	resolveContainedPath,
	toRelativePosix,
} from "./seatbelt.ts";

export type ApprovalMode = "auto" | "ask" | "queue";

export function normalizeApprovalMode(raw?: string | null): ApprovalMode {
	const v = (raw ?? "auto").trim().toLowerCase();
	if (v === "ask") return "ask";
	if (v === "queue" || v === "strict") return "queue";
	return "auto";
}

export interface RiskAssessment {
	allowed: boolean;
	riskCategory: string;
	reason: string;
	confirmable?: boolean;
	allowWorkspaceWrite?: boolean;
}

export interface ApprovedCapabilities {
	allowWorkspaceWrite: boolean;
	allowNetwork: boolean;
}

export interface ApprovalRecord {
	approval_id: string;
	task_id: string;
	action_type: string;
	risk_category: string;
	summary: string;
	payload: Record<string, unknown>;
	unified_diff: string;
	plan_sha256: string;
	idempotency_key: string;
	status: string;
	created_at_cst: string;
	hmac_sha256: string;
}

export interface StagedChange {
	relPath: string;
	stagedPath: string;
	unifiedDiff: string;
	originalSha256: string | null;
	stagedSha256: string;
}

const DESTRUCTIVE_BINS = new Set([
	"rm",
	"rmdir",
	"unlink",
	"shred",
	"srm",
	"mv",
	"truncate",
	"dd",
	"mkfs",
	"diskutil",
	"kill",
	"killall",
	"pkill",
]);

const PRIV_BINS = new Set([
	"sudo",
	"su",
	"doas",
	"chmod",
	"chown",
	"chgrp",
	"chflags",
	"xattr",
	"crontab",
	"launchctl",
	"systemctl",
	"service",
	"dscl",
]);

const NETWORK_BINS = new Set([
	"curl",
	"wget",
	"nc",
	"ncat",
	"netcat",
	"socat",
	"ssh",
	"scp",
	"sftp",
	"rsync",
	"ftp",
	"telnet",
	"sendmail",
	"mail",
	"mailx",
	"msmtp",
	"mutt",
	"osascript",
	"dig",
	"nslookup",
	"host",
	"ping",
	"whois",
	"open",
	"pbcopy",
]);

const INTERPRETER_OR_SHELL_BINS = new Set([
	"sh",
	"bash",
	"zsh",
	"dash",
	"ksh",
	"fish",
	"csh",
	"tcsh",
	"python",
	"python2",
	"python3",
	"node",
	"deno",
	"bun",
	"perl",
	"ruby",
	"php",
	"lua",
	"rscript",
	"make",
	"cmake",
	"npm",
	"npx",
	"uv",
	"pip",
	"pip3",
	"cargo",
	"go",
	"swift",
	"expect",
	"xargs",
	"env",
	"eval",
	"exec",
	"source",
	".",
]);

// Explicit read-only allowlist mirroring pimini/sandbox/approval.py: opaque scripts default-deny to approval.
const SAFE_READONLY_BINS = new Set([
	"ls",
	"cat",
	"head",
	"tail",
	"wc",
	"grep",
	"egrep",
	"fgrep",
	"rg",
	"ag",
	"find",
	"stat",
	"file",
	"sort",
	"uniq",
	"cut",
	"tr",
	"nl",
	"diff",
	"cmp",
	"pwd",
	"echo",
	"printf",
	"basename",
	"dirname",
	"realpath",
	"readlink",
	"sha256sum",
	"shasum",
	"md5",
	"md5sum",
	"cksum",
	"du",
	"tree",
	"jq",
	"awk",
	"sed",
	"test",
	"[",
	"true",
	"false",
	"date",
	"cal",
	"column",
	"rev",
	"fold",
	"fmt",
	"strings",
	"hexdump",
	"xxd",
]);

const SAFE_GIT_SUBCOMMANDS = new Set(["status", "log", "diff", "show", "ls-files", "rev-parse"]);
const AUTO_SAFE_GIT_SUBCOMMANDS = new Set([
	"status",
	"log",
	"diff",
	"show",
	"ls-files",
	"rev-parse",
	"describe",
	"shortlog",
	"blame",
	"grep",
	"add",
	"commit",
	"branch",
	"switch",
	"checkout",
	"stash",
	"init",
	"tag",
]);
const SAFE_SYS_BIN_DIRS = new Set(["/bin", "/usr/bin", "/sbin", "/usr/sbin"]);
const AUTO_SAFE_SYS_BIN_DIRS = new Set([
	"/bin",
	"/usr/bin",
	"/sbin",
	"/usr/sbin",
	"/opt/homebrew/bin",
	"/opt/homebrew/sbin",
	"/usr/local/bin",
	"/usr/local/sbin",
]);
const MUTATING_BINS = new Set(["tee", "cp", "install", "ln", "touch", "mkdir"]);

// Destructive binaries that ALWAYS require interactive confirmation even in auto mode (mv handled separately for overwrite check).
const AUTO_ALWAYS_DESTRUCTIVE_BINS = new Set([
	"rm",
	"rmdir",
	"unlink",
	"shred",
	"srm",
	"truncate",
	"dd",
	"mkfs",
	"diskutil",
	"kill",
	"killall",
	"pkill",
]);

const SENSITIVE_PATH_PATTERNS: readonly RegExp[] = [
	/(^|\/)\.ssh(\/|$)/,
	/(^|\/)\.gnupg(\/|$)/,
	/(^|\/)\.aws(\/|$)/,
	/(^|\/)\.kube(\/|$)/,
	/(^|\/)\.config(\/|$)/,
	/(^|\/)\.git\/(hooks(\/|$)|config$)/,
	/(^|\/)\.pimini_state(\/|$)/,
	/(^|\/)\.(bashrc|zshrc|profile|bash_profile|zprofile|gitconfig|netrc|npmrc|pypirc|env(\..+)?)$/,
	/(^|\/)Launch(Agents|Daemons)(\/|$)/,
	/(^|\/)(etc|private\/etc|System|Library\/LaunchAgents|Library\/LaunchDaemons)(\/|$)/,
	/(^|\/)cron(tab|\.d|\.daily|\.hourly)?(\/|$)/,
	/\.(pem|key|p12|pfx|kdbx)$/i,
];

const PIPE_OR_ENCODED_EXEC: readonly RegExp[] = [
	/\bbase64\s+(-d|--decode|-D)\b/,
	/\bxxd\s+-r\b/,
	/\bfind\b[^|;\n]*\s(-delete|-exec|-execdir|-ok|-okdir|-fprint0?|-fprintf)\b/,
	/\b(os\.remove|os\.unlink|shutil\.rmtree|Path\([^)]*\)\.unlink|socket\.|urllib\.|http\.client|requests\.|smtplib|subprocess\.|fetch\()/,
];

// Patterns that still require human approval inside auto mode (inline destructive/network/shell-escape execution).
const AUTO_INLINE_DANGEROUS_PATTERNS: readonly RegExp[] = [
	/\bfind\b[^|;\n]*\s(-delete|-exec|-execdir|-ok|-okdir)\b/,
	/\b(os\.remove|os\.unlink|os\.rmdir|os\.system|shutil\.rmtree|Path\([^)]*\)\.unlink|fs\.(rm|rmSync|unlink|unlinkSync|rmdir|rmdirSync)|child_process|subprocess\.(run|Popen|call|check_call|check_output)|socket\.|urllib\.|http\.client|requests\.|httpx\.|aiohttp\.|smtplib|fetch\()/,
	/\b(?:base64\s+(?:-d|--decode|-D)|xxd\s+-r)\b[^|;\n]*\|\s*(?:sh|bash|zsh|dash|python[0-9.]*|node)\b/,
];

const AWK_UNSAFE_RE = /(\bsystem\s*\(|\bgetline\b|[>]{1,2}\s*"|\|\s*")/i;
const SED_UNSAFE_RE = /(?:^|[;\s/])[gip0-9]*[wW]\s+\S|(?:^|[;\s/])[gip0-9]*e(?:\s|;|$)/;

export function splitShellSegments(
	cmd: string,
	options?: { allowRedirects?: boolean },
): {
	segments: string[] | null;
	redirects: string[];
	parseErr: string | null;
	hasSubst: boolean;
} {
	const segments: string[] = [];
	const redirects: string[] = [];
	let buf: string[] = [];
	let inSingle = false;
	let inDouble = false;
	let hasSubst = false;
	let i = 0;
	const n = cmd.length;

	while (i < n) {
		const ch = cmd[i];
		if (inSingle) {
			buf.push(ch);
			if (ch === "'") inSingle = false;
			i += 1;
			continue;
		}
		if (inDouble) {
			if (ch === "\\" && i + 1 < n) {
				buf.push(ch, cmd[i + 1]);
				i += 2;
				continue;
			}
			if (ch === "$" && i + 1 < n && cmd[i + 1] === "(") {
				hasSubst = true;
			} else if (ch === "`") {
				hasSubst = true;
			} else if (ch === '"') {
				inDouble = false;
			}
			buf.push(ch);
			i += 1;
			continue;
		}

		if (ch === "\\" && i + 1 < n) {
			buf.push(ch, cmd[i + 1]);
			i += 2;
			continue;
		}
		if (ch === "'") {
			inSingle = true;
			buf.push(ch);
			i += 1;
			continue;
		}
		if (ch === '"') {
			inDouble = true;
			buf.push(ch);
			i += 1;
			continue;
		}
		if (ch === "$" && i + 1 < n && cmd[i + 1] === "(") {
			hasSubst = true;
		}
		if (ch === "`") {
			hasSubst = true;
		}

		if (ch === ";" || ch === "\n") {
			const seg = buf.join("").trim();
			if (seg) segments.push(seg);
			buf = [];
			i += 1;
			continue;
		}
		if (ch === "|" && i + 1 < n && cmd[i + 1] === "|") {
			const seg = buf.join("").trim();
			if (seg) segments.push(seg);
			buf = [];
			i += 2;
			continue;
		}
		if (ch === "|") {
			const seg = buf.join("").trim();
			if (seg) segments.push(seg);
			buf = [];
			i += 1;
			continue;
		}
		if (ch === "&" && i + 1 < n && cmd[i + 1] === "&") {
			const seg = buf.join("").trim();
			if (seg) segments.push(seg);
			buf = [];
			i += 2;
			continue;
		}

		if (ch === ">" || (ch === "<" && i + 1 < n && cmd[i + 1] === ">")) {
			while (buf.length > 0 && /^\d$/.test(buf[buf.length - 1])) {
				buf.pop();
			}
			const two = i + 1 < n ? cmd.slice(i, i + 2) : "";
			const opLen = two === ">>" || two === "<>" || two === ">|" ? 2 : 1;
			let j = i + opLen;
			while (j < n && (cmd[j] === " " || cmd[j] === "\t")) j += 1;
			const tStart = j;
			let qChar: string | null = null;
			while (j < n) {
				const c = cmd[j];
				if (qChar) {
					if (c === qChar) qChar = null;
					j += 1;
					continue;
				}
				if (c === "'" || c === '"') {
					qChar = c;
					j += 1;
					continue;
				}
				if ([" ", "\t", ";", "|", "&", "\n"].includes(c)) break;
				j += 1;
			}
			const target = cmd.slice(tStart, j).replace(/^['"]|['"]$/g, "");
			if (target !== "/dev/null" && target !== "&1" && target !== "&2") {
				if (!options?.allowRedirects) {
					return {
						segments: null,
						redirects,
						parseErr: `shell redirection writes to ${target || "(empty)"}`,
						hasSubst,
					};
				}
				redirects.push(target);
			}
			i = j;
			continue;
		}

		buf.push(ch);
		i += 1;
	}

	if (inSingle || inDouble) {
		return { segments: null, redirects, parseErr: "unparseable_shell", hasSubst };
	}
	const tail = buf.join("").trim();
	if (tail) segments.push(tail);
	return { segments, redirects, parseErr: null, hasSubst };
}

export function shlexSplit(seg: string): string[] | null {
	const tokens: string[] = [];
	let cur = "";
	let hasToken = false;
	let inSingle = false;
	let inDouble = false;
	let i = 0;

	while (i < seg.length) {
		const ch = seg[i];
		if (inSingle) {
			if (ch === "'") {
				inSingle = false;
			} else {
				cur += ch;
			}
			i += 1;
			continue;
		}
		if (inDouble) {
			if (ch === "\\" && i + 1 < seg.length) {
				const next = seg[i + 1];
				if (['"', "\\", "$", "`", "\n"].includes(next)) {
					cur += next;
				} else {
					cur += `\\${next}`;
				}
				i += 2;
				continue;
			}
			if (ch === '"') {
				inDouble = false;
			} else {
				cur += ch;
			}
			i += 1;
			continue;
		}
		if (ch === "\\" && i + 1 < seg.length) {
			cur += seg[i + 1];
			hasToken = true;
			i += 2;
			continue;
		}
		if (ch === "'") {
			inSingle = true;
			hasToken = true;
			i += 1;
			continue;
		}
		if (ch === '"') {
			inDouble = true;
			hasToken = true;
			i += 1;
			continue;
		}
		if (/\s/.test(ch)) {
			if (hasToken) {
				tokens.push(cur);
				cur = "";
				hasToken = false;
			}
			i += 1;
			continue;
		}
		cur += ch;
		hasToken = true;
		i += 1;
	}
	if (inSingle || inDouble) return null;
	if (hasToken) tokens.push(cur);
	return tokens;
}

export function isSensitivePath(pathStr: string): boolean {
	const normalized = pathStr.replace(/\\/g, "/");
	if (normalized.startsWith("~/") || normalized.includes("$HOME") || normalized.includes("${HOME}")) {
		return true;
	}
	return SENSITIVE_PATH_PATTERNS.some((pat) => pat.test(normalized));
}

function isInsideStateDir(candidatePath: string, stateDir?: string): boolean {
	if (!stateDir) return false;
	try {
		return isSubpath(candidatePath, stateDir);
	} catch {
		return false;
	}
}

function extractCommandSubstitutions(cmd: string): string[] | null {
	const found: string[] = [];
	let inSingle = false;
	let i = 0;
	const n = cmd.length;
	while (i < n) {
		const ch = cmd[i];
		if (inSingle) {
			if (ch === "'") inSingle = false;
			i += 1;
			continue;
		}
		if (ch === "\\" && i + 1 < n) {
			i += 2;
			continue;
		}
		if (ch === "'") {
			inSingle = true;
			i += 1;
			continue;
		}
		if (ch === "$" && i + 1 < n && cmd[i + 1] === "(") {
			// Skip arithmetic $(( ... )) which cannot execute external binaries.
			if (i + 2 < n && cmd[i + 2] === "(") {
				i += 3;
				continue;
			}
			let depth = 1;
			let j = i + 2;
			let subSingle = false;
			let subDouble = false;
			while (j < n && depth > 0) {
				const c = cmd[j];
				if (subSingle) {
					if (c === "'") subSingle = false;
				} else if (subDouble) {
					if (c === "\\" && j + 1 < n) {
						j += 2;
						continue;
					}
					if (c === '"') subDouble = false;
				} else {
					if (c === "\\" && j + 1 < n) {
						j += 2;
						continue;
					}
					if (c === "'") subSingle = true;
					else if (c === '"') subDouble = true;
					else if (c === "(") depth += 1;
					else if (c === ")") depth -= 1;
				}
				j += 1;
			}
			if (depth !== 0) return null;
			found.push(cmd.slice(i + 2, j - 1));
			i = j;
			continue;
		}
		if (ch === "`") {
			let j = i + 1;
			while (j < n && cmd[j] !== "`") {
				if (cmd[j] === "\\" && j + 1 < n) {
					j += 2;
					continue;
				}
				j += 1;
			}
			if (j >= n) return null;
			found.push(cmd.slice(i + 1, j));
			i = j + 1;
			continue;
		}
		i += 1;
	}
	return found;
}

function isDestructiveAutoMv(args: string[], wsReal: string): { destructive: boolean; reason: string } {
	const positional: string[] = [];
	for (const tok of args) {
		if (tok === "--") continue;
		if (tok.startsWith("-")) {
			if (tok.includes("f") || tok === "--force") {
				return { destructive: true, reason: "forced mv (-f) may overwrite files and requires approval" };
			}
			continue;
		}
		positional.push(tok);
	}
	if (positional.length < 2) {
		return { destructive: true, reason: "ambiguous mv invocation requires approval" };
	}
	const destRaw = positional[positional.length - 1];
	if (/[*?[\]$]/.test(destRaw) || positional.some((p) => /[*?[\]$]/.test(p))) {
		return { destructive: true, reason: "mv with glob/variable expansion requires approval" };
	}
	let destResolved: string;
	try {
		destResolved = resolveContainedPath(wsReal, destRaw);
	} catch {
		return { destructive: true, reason: `mv target escapes workspace: ${destRaw}` };
	}
	if (existsSync(destResolved)) {
		// Moving into an existing file overwrites; moving into an existing dir may overwrite same-basename targets.
		return { destructive: true, reason: `mv destination '${destRaw}' already exists (potential overwrite)` };
	}
	return { destructive: false, reason: "non-overwriting rename inside workspace" };
}

export function classifyPathMutation(
	pathStr: string,
	workspaceDir: string,
	operation = "write",
	mode: ApprovalMode = "queue",
	stateDir?: string,
): RiskAssessment {
	const cleaned = pathStr.trim().replace(/^@/, "");
	const normalizedRaw = cleaned.replace(/\\/g, "/");
	if (normalizedRaw.startsWith("~/") || normalizedRaw.includes("$HOME") || normalizedRaw.includes("${HOME}")) {
		return {
			allowed: false,
			riskCategory: "sensitive_path_mutation",
			reason: `${operation} targets host home path outside workspace: ${pathStr}`,
			confirmable: false,
		};
	}
	let resolved: string;
	try {
		resolved = resolveContainedPath(workspaceDir, cleaned);
	} catch (err) {
		return {
			allowed: false,
			riskCategory: isSensitivePath(cleaned) ? "sensitive_path_mutation" : "workspace_escape",
			reason: err instanceof Error ? err.message : String(err),
			confirmable: false,
		};
	}

	if (isInsideStateDir(resolved, stateDir) || /(^|\/)\.pimini_state(\/|$)/.test(resolved.replace(/\\/g, "/"))) {
		return {
			allowed: false,
			riskCategory: "pimini_state_mutation",
			reason: `${operation} targets protected PiMini state directory: ${pathStr}`,
			confirmable: false,
		};
	}

	const relPosix = toRelativePosix(workspaceDir, resolved);
	const isGitInternal = relPosix === ".git" || relPosix.startsWith(".git/");
	if (isSensitivePath(cleaned) || isSensitivePath(resolved) || isGitInternal) {
		return {
			allowed: false,
			riskCategory: "sensitive_path_mutation",
			reason: `${operation} targets sensitive path: ${pathStr}`,
			confirmable: true,
		};
	}

	const base = basename(cleaned);
	if (base.startsWith(".")) {
		if (mode === "auto") {
			return {
				allowed: true,
				riskCategory: "safe_auto_write",
				reason: "benign workspace dotfile auto-allowed with undo snapshot",
				confirmable: true,
			};
		}
		return {
			allowed: false,
			riskCategory: "dotfile_mutation",
			reason: `${operation} targets dotfile: ${pathStr}`,
			confirmable: true,
		};
	}

	if (mode === "auto") {
		return {
			allowed: true,
			riskCategory: "safe_auto_write",
			reason: "contained workspace write auto-allowed with undo snapshot",
			confirmable: true,
		};
	}
	return {
		allowed: true,
		riskCategory: "safe_staged_write",
		reason: "contained inside workspace staging",
		confirmable: true,
	};
}

function validateWorkspacePathToken(
	tok: string,
	wsReal: string,
	stateDir?: string,
): RiskAssessment | null {
	if (isSensitivePath(tok)) {
		return {
			allowed: false,
			riskCategory: "sensitive_path_access",
			reason: `command references sensitive path: ${tok}`,
		};
	}
	if (tok.split(/[\\/]/).includes("..")) {
		try {
			const r = resolveContainedPath(wsReal, tok);
			if (isInsideStateDir(r, stateDir)) {
				return {
					allowed: false,
					riskCategory: "sensitive_path_access",
					reason: `command references protected state path: ${tok}`,
				};
			}
		} catch {
			return {
				allowed: false,
				riskCategory: "workspace_escape",
				reason: `path traversal outside workspace: ${tok}`,
			};
		}
	}
	if (tok.startsWith("/") && !tok.startsWith("/dev/null")) {
		const tokReal = canonicalPath(tok);
		if (isInsideStateDir(tokReal, stateDir)) {
			return {
				allowed: false,
				riskCategory: "sensitive_path_access",
				reason: `command references protected state path: ${tok}`,
			};
		}
		if (!isSubpath(tokReal, wsReal)) {
			return {
				allowed: false,
				riskCategory: "outside_workspace_path",
				reason: `absolute path outside workspace: ${tok}`,
			};
		}
	} else if (stateDir && canonicalPath(stateDir) !== wsReal) {
		try {
			const cand = canonicalPath(join(wsReal, tok));
			if (isInsideStateDir(cand, stateDir)) {
				return {
					allowed: false,
					riskCategory: "sensitive_path_access",
					reason: `command references protected state path: ${tok}`,
				};
			}
		} catch {
			// ignore non-path tokens
		}
	}
	return null;
}

function classifyAutoBashCommand(
	cmd: string,
	wsReal: string,
	stateDir?: string,
	depth = 0,
): RiskAssessment {
	if (depth > 4) {
		return {
			allowed: false,
			riskCategory: "subshell_dangerous_cmd",
			reason: "deeply nested shell command requires approval",
		};
	}
	const { segments, redirects, parseErr, hasSubst } = splitShellSegments(cmd, { allowRedirects: true });
	if (parseErr !== null || segments === null) {
		return {
			allowed: false,
			riskCategory: "unparseable_shell",
			reason: "malformed shell quoting requires human review",
		};
	}

	if (hasSubst) {
		const subs = extractCommandSubstitutions(cmd);
		if (subs === null) {
			return {
				allowed: false,
				riskCategory: "unparseable_shell",
				reason: "unclosed command substitution requires human review",
			};
		}
		for (const inner of subs) {
			if (!inner.trim()) continue;
			const innerRisk = classifyAutoBashCommand(inner.trim(), wsReal, stateDir, depth + 1);
			if (!innerRisk.allowed) {
				return innerRisk;
			}
		}
	}

	if (AUTO_INLINE_DANGEROUS_PATTERNS.some((pat) => pat.test(cmd))) {
		const isNet = /\b(socket\.|urllib\.|http\.client|requests\.|httpx\.|aiohttp\.|smtplib|fetch\()/.test(cmd);
		return {
			allowed: false,
			riskCategory: isNet ? "external_network_or_messaging" : "destructive_file_op",
			reason: `inline destructive/network pattern requires approval: ${cmd.slice(0, 120)}`,
		};
	}

	for (const redir of redirects) {
		if (!redir) {
			return {
				allowed: false,
				riskCategory: "shell_file_redirection",
				reason: "empty shell redirection target requires approval",
			};
		}
		const redirRisk = validateWorkspacePathToken(redir, wsReal, stateDir);
		if (redirRisk) return redirRisk;
		try {
			const resolvedRedir = resolveContainedPath(wsReal, redir);
			if (isSensitivePath(resolvedRedir) || isInsideStateDir(resolvedRedir, stateDir)) {
				return {
					allowed: false,
					riskCategory: "sensitive_path_mutation",
					reason: `redirection targets sensitive path: ${redir}`,
				};
			}
		} catch {
			return {
				allowed: false,
				riskCategory: "workspace_escape",
				reason: `redirection escapes workspace: ${redir}`,
			};
		}
	}

	for (const seg of segments) {
		const tokens = shlexSplit(seg);
		if (tokens === null) {
			return {
				allowed: false,
				riskCategory: "unparseable_shell",
				reason: "malformed shell quoting requires human review",
			};
		}
		if (tokens.length === 0) continue;

		let idx = 0;
		while (idx < tokens.length && /^[A-Za-z_][A-Za-z0-9_]*=/.test(tokens[idx])) {
			idx += 1;
		}
		if (idx >= tokens.length) continue;

		// Unwrap `env [flags] [K=V] <cmd>` so inner command is inspected honestly.
		if (basename(tokens[idx]) === "env") {
			idx += 1;
			while (
				idx < tokens.length &&
				(tokens[idx].startsWith("-") || /^[A-Za-z_][A-Za-z0-9_]*=/.test(tokens[idx]))
			) {
				idx += 1;
			}
			if (idx >= tokens.length) continue;
		}

		const rawHead = tokens[idx];
		const head = basename(rawHead);
		const argsAfterHead = tokens.slice(idx + 1);

		if (AUTO_ALWAYS_DESTRUCTIVE_BINS.has(head)) {
			return {
				allowed: false,
				riskCategory: "destructive_file_op",
				reason: `destructive command '${head}' requires approval`,
			};
		}
		if (head === "mv") {
			const mvCheck = isDestructiveAutoMv(argsAfterHead, wsReal);
			if (mvCheck.destructive) {
				return {
					allowed: false,
					riskCategory: "destructive_file_op",
					reason: mvCheck.reason,
				};
			}
		}
		if (PRIV_BINS.has(head)) {
			return {
				allowed: false,
				riskCategory: "privilege_or_persistence_op",
				reason: `privileged/system command '${head}' requires approval`,
			};
		}
		if (NETWORK_BINS.has(head)) {
			return {
				allowed: false,
				riskCategory: "external_network_or_messaging",
				reason: `network/messaging command '${head}' requires approval`,
			};
		}
		if (head === "eval" || head === "exec") {
			return {
				allowed: false,
				riskCategory: "obfuscated_or_mutating_exec",
				reason: `dynamic shell '${head}' requires approval`,
			};
		}

		// Inspect `sh/bash/zsh -c "..."` recursively so `sh -c "rm -rf ."` cannot bypass Decision 1.
		if (["sh", "bash", "zsh", "dash"].includes(head)) {
			const cIdx = argsAfterHead.findIndex((t) => t === "-c" || /^-[a-zA-Z]*c$/.test(t));
			if (cIdx !== -1 && cIdx + 1 < argsAfterHead.length) {
				const innerRisk = classifyAutoBashCommand(argsAfterHead[cIdx + 1], wsReal, stateDir, depth + 1);
				if (!innerRisk.allowed) return innerRisk;
			}
		}

		// Inspect `xargs <subcmd>` so `xargs rm` or `xargs curl` still requires approval.
		if (head === "xargs") {
			const subCmdTok = argsAfterHead.find((t) => !t.startsWith("-"));
			if (subCmdTok) {
				const subBin = basename(subCmdTok);
				if (
					AUTO_ALWAYS_DESTRUCTIVE_BINS.has(subBin) ||
					subBin === "mv" ||
					PRIV_BINS.has(subBin) ||
					NETWORK_BINS.has(subBin)
				) {
					return {
						allowed: false,
						riskCategory: NETWORK_BINS.has(subBin)
							? "external_network_or_messaging"
							: PRIV_BINS.has(subBin)
								? "privilege_or_persistence_op"
								: "destructive_file_op",
						reason: `xargs invoking '${subBin}' requires approval`,
					};
				}
			}
		}

		// Direct path executable: allow safe system/Homebrew bin dirs OR scripts strictly inside workspaceDir.
		if (rawHead.includes("/")) {
			const parentDir = dirname(rawHead);
			if (!AUTO_SAFE_SYS_BIN_DIRS.has(parentDir)) {
				try {
					const resolvedBin = resolveContainedPath(wsReal, rawHead);
					if (isSensitivePath(resolvedBin) || isInsideStateDir(resolvedBin, stateDir)) {
						return {
							allowed: false,
							riskCategory: "sensitive_path_access",
							reason: `executable path is sensitive: ${rawHead}`,
						};
					}
				} catch {
					return {
						allowed: false,
						riskCategory: "outside_workspace_path",
						reason: `executable outside workspace/toolchain dirs requires approval: ${rawHead}`,
					};
				}
			}
		}

		if (head === "git") {
			const hasDashC = argsAfterHead.some((t) => t === "-c" || t.startsWith("-c=") || t === "--config-env");
			if (hasDashC) {
				return {
					allowed: false,
					riskCategory: "privilege_or_persistence_op",
					reason: "git -c config override requires approval",
				};
			}
			const subIdx = argsAfterHead.findIndex((t) => !t.startsWith("-"));
			const subcmd = subIdx >= 0 ? argsAfterHead[subIdx] : "";
			const subArgs = subIdx >= 0 ? argsAfterHead.slice(subIdx + 1) : [];
			if (!AUTO_SAFE_GIT_SUBCOMMANDS.has(subcmd)) {
				const isNetGit = ["push", "fetch", "pull", "clone", "ls-remote", "submodule"].includes(subcmd);
				return {
					allowed: false,
					riskCategory: isNetGit ? "external_network_or_messaging" : "destructive_file_op",
					reason: `git subcommand '${subcmd || "(none)"}' requires approval`,
				};
			}
			if (subcmd === "branch" && subArgs.some((t) => t === "-D" || t === "--delete" || t === "-d")) {
				return {
					allowed: false,
					riskCategory: "destructive_file_op",
					reason: "git branch deletion requires approval",
				};
			}
			if (subcmd === "tag" && subArgs.some((t) => t === "-d" || t === "--delete")) {
				return {
					allowed: false,
					riskCategory: "destructive_file_op",
					reason: "git tag deletion requires approval",
				};
			}
			if (subcmd === "stash" && subArgs.some((t) => t === "drop" || t === "clear")) {
				return {
					allowed: false,
					riskCategory: "destructive_file_op",
					reason: "git stash drop/clear requires approval",
				};
			}
			if (subcmd === "checkout" && subArgs.some((t) => t === "-f" || t === "--force")) {
				return {
					allowed: false,
					riskCategory: "destructive_file_op",
					reason: "git checkout --force requires approval",
				};
			}
		}

		const isSearchCmd = ["grep", "egrep", "fgrep", "rg", "ag"].includes(head);
		let seenSearchPattern = false;
		let skipNextOptVal = false;
		for (let rawTok of argsAfterHead) {
			if (skipNextOptVal) {
				skipNextOptVal = false;
				continue;
			}
			let tok = rawTok;
			if (tok.startsWith("-")) {
				if (isSearchCmd) {
					if (tok === "-f" || tok === "--file") {
						seenSearchPattern = true;
						continue;
					}
					if (tok.startsWith("--file=") || tok.startsWith("--exclude-from=")) {
						seenSearchPattern = true;
						tok = tok.slice(tok.indexOf("=") + 1);
					} else if (tok.startsWith("-f") && tok.length > 2) {
						seenSearchPattern = true;
						tok = tok.slice(2);
					} else if (["-e", "-m", "-A", "-B", "-C", "--include", "--exclude"].includes(tok)) {
						if (tok === "-e") seenSearchPattern = true;
						skipNextOptVal = true;
						continue;
					} else {
						continue;
					}
				} else {
					continue;
				}
			}
			if (isSearchCmd && !seenSearchPattern) {
				seenSearchPattern = true;
				if (!tok.includes("/") && !tok.includes("~") && !tok.includes("$HOME")) {
					continue;
				}
			}
			const tokRisk = validateWorkspacePathToken(tok, wsReal, stateDir);
			if (tokRisk) return tokRisk;
		}
	}

	return {
		allowed: true,
		riskCategory: "safe_auto_sandboxed",
		reason: "offline workspace-write Seatbelt command",
		allowWorkspaceWrite: true,
	};
}

export function classifyBashCommand(
	command: string,
	workspaceDir: string,
	mode: ApprovalMode = "queue",
	stateDir?: string,
): RiskAssessment {
	const cmd = command.trim();
	if (!cmd) {
		return { allowed: false, riskCategory: "empty_command", reason: "empty shell command" };
	}

	const wsReal = canonicalPath(workspaceDir);
	if (mode === "auto") {
		return classifyAutoBashCommand(cmd, wsReal, stateDir);
	}

	const { segments, parseErr, hasSubst } = splitShellSegments(cmd);
	if (parseErr !== null || segments === null) {
		if (parseErr === "unparseable_shell") {
			return {
				allowed: false,
				riskCategory: "unparseable_shell",
				reason: "malformed shell quoting requires human review",
			};
		}
		return {
			allowed: false,
			riskCategory: "shell_file_redirection",
			reason: parseErr || "blocked shell redirection",
		};
	}

	if (hasSubst) {
		return {
			allowed: false,
			riskCategory: "subshell_dangerous_cmd",
			reason: "command substitution ($() / backticks) requires approval",
		};
	}

	if (PIPE_OR_ENCODED_EXEC.some((pat) => pat.test(cmd))) {
		return {
			allowed: false,
			riskCategory: "obfuscated_or_mutating_exec",
			reason: `blocked shell pattern in command: ${cmd.slice(0, 120)}`,
		};
	}

	for (const seg of segments) {
		const tokens = shlexSplit(seg);
		if (tokens === null) {
			return {
				allowed: false,
				riskCategory: "unparseable_shell",
				reason: "malformed shell quoting requires human review",
			};
		}
		if (tokens.length === 0) continue;

		let idx = 0;
		while (idx < tokens.length && /^[A-Za-z_][A-Za-z0-9_]*=/.test(tokens[idx])) {
			idx += 1;
		}
		if (idx >= tokens.length) continue;

		const rawHead = tokens[idx];
		const head = basename(rawHead);
		const headLower = head.toLowerCase();

		if (DESTRUCTIVE_BINS.has(head)) {
			return {
				allowed: false,
				riskCategory: "destructive_file_op",
				reason: `destructive command '${head}' requires approval`,
			};
		}
		if (PRIV_BINS.has(head)) {
			return {
				allowed: false,
				riskCategory: "privilege_or_persistence_op",
				reason: `privileged/system command '${head}' requires approval`,
			};
		}
		if (NETWORK_BINS.has(head)) {
			return {
				allowed: false,
				riskCategory: "external_network_or_messaging",
				reason: `network/messaging command '${head}' requires approval`,
			};
		}
		if (MUTATING_BINS.has(head)) {
			return {
				allowed: false,
				riskCategory: "direct_workspace_mutation",
				reason: `mutating command '${head}' requires staging/approval`,
			};
		}
		if (INTERPRETER_OR_SHELL_BINS.has(headLower) || /^python[0-9.]*$/.test(headLower)) {
			return {
				allowed: false,
				riskCategory: "opaque_script_or_interpreter_exec",
				reason: `shell/interpreter command '${rawHead}' cannot be statically verified as read-only`,
			};
		}
		if (rawHead.includes("/")) {
			const parentDir = dirname(rawHead);
			if (!SAFE_SYS_BIN_DIRS.has(parentDir) || !SAFE_READONLY_BINS.has(head)) {
				return {
					allowed: false,
					riskCategory: "opaque_script_or_interpreter_exec",
					reason: `direct script or non-system executable '${rawHead}' requires approval`,
				};
			}
		}

		const argsAfterHead = tokens.slice(idx + 1);
		if (head === "git") {
			const subcmd = argsAfterHead.find((t) => !t.startsWith("-")) ?? "";
			if (argsAfterHead.includes("-c") || !SAFE_GIT_SUBCOMMANDS.has(subcmd)) {
				return {
					allowed: false,
					riskCategory: "direct_workspace_mutation",
					reason: `git subcommand '${subcmd}' requires approval`,
				};
			}
		} else if (!SAFE_READONLY_BINS.has(head)) {
			return {
				allowed: false,
				riskCategory: "opaque_script_or_interpreter_exec",
				reason: `command '${rawHead}' is not in read-only allowlist and requires approval`,
			};
		}

		if (head === "sed") {
			for (const t of argsAfterHead) {
				if (t === "-i" || t.startsWith("-i") || t === "--in-place") {
					return {
						allowed: false,
						riskCategory: "obfuscated_or_mutating_exec",
						reason: "in-place sed -i requires approval",
					};
				}
				if (!t.startsWith("-") && SED_UNSAFE_RE.test(t)) {
					return {
						allowed: false,
						riskCategory: "obfuscated_or_mutating_exec",
						reason: "sed write/exec command requires approval",
					};
				}
			}
		}
		if (head === "awk") {
			for (const t of argsAfterHead) {
				if (!t.startsWith("-") && AWK_UNSAFE_RE.test(t)) {
					return {
						allowed: false,
						riskCategory: "obfuscated_or_mutating_exec",
						reason: "awk system/file-write expression requires approval",
					};
				}
			}
		}

		const isSearchCmd = ["grep", "egrep", "fgrep", "rg", "ag"].includes(head);
		let seenSearchPattern = false;
		let skipNextOptVal = false;
		for (let rawTok of argsAfterHead) {
			if (skipNextOptVal) {
				skipNextOptVal = false;
				continue;
			}
			let tok = rawTok;
			if (tok.startsWith("-")) {
				if (isSearchCmd) {
					if (tok === "-f" || tok === "--file") {
						seenSearchPattern = true;
						continue;
					}
					if (tok.startsWith("--file=") || tok.startsWith("--exclude-from=")) {
						seenSearchPattern = true;
						tok = tok.slice(tok.indexOf("=") + 1);
					} else if (tok.startsWith("-f") && tok.length > 2) {
						seenSearchPattern = true;
						tok = tok.slice(2);
					} else if (["-e", "-m", "-A", "-B", "-C", "--include", "--exclude"].includes(tok)) {
						if (tok === "-e") seenSearchPattern = true;
						skipNextOptVal = true;
						continue;
					} else {
						continue;
					}
				} else {
					continue;
				}
			}
			if (isSearchCmd && !seenSearchPattern) {
				seenSearchPattern = true;
				if (!tok.includes("/") && !tok.includes("~") && !tok.includes("$HOME")) {
					continue;
				}
			}
			if (isSensitivePath(tok)) {
				return {
					allowed: false,
					riskCategory: "sensitive_path_access",
					reason: `command references sensitive path: ${tok}`,
				};
			}
			if (tok.split(/[\\/]/).includes("..")) {
				try {
					resolveContainedPath(wsReal, tok);
				} catch {
					return {
						allowed: false,
						riskCategory: "workspace_escape",
						reason: `path traversal outside workspace: ${tok}`,
					};
				}
			}
			if (tok.startsWith("/") && !tok.startsWith("/dev/null")) {
				const tokReal = canonicalPath(tok);
				if (!isSubpath(tokReal, wsReal)) {
					return {
						allowed: false,
						riskCategory: "outside_workspace_path",
						reason: `absolute path outside workspace: ${tok}`,
					};
				}
			}
		}
	}

	return {
		allowed: true,
		riskCategory: "safe_readonly_cmd",
		reason: "read-only workspace command",
	};
}

const NETWORK_EXPR_RE =
	/(?:https?:\/\/|\b(?:curl|wget|nc|ncat|netcat|socat|ssh|scp|sftp|rsync|dig|nslookup|ping|socket\.|urllib\.|http\.client|requests\.|smtplib|fetch\())/i;

export function assessApprovedCapabilities(command: string, risk: RiskAssessment): ApprovedCapabilities {
	if (risk.allowed) {
		return { allowWorkspaceWrite: Boolean(risk.allowWorkspaceWrite), allowNetwork: false };
	}
	let needsNetwork = risk.riskCategory === "external_network_or_messaging" || NETWORK_EXPR_RE.test(command);
	if (!needsNetwork) {
		const { segments } = splitShellSegments(command);
		if (segments) {
			for (const seg of segments) {
				const toks = shlexSplit(seg);
				if (!toks || toks.length === 0) continue;
				const head = basename(toks[0]);
				if (NETWORK_BINS.has(head)) {
					needsNetwork = true;
					break;
				}
			}
		}
	}
	return {
		allowWorkspaceWrite: true,
		allowNetwork: needsNetwork,
	};
}

function sha256Hex(data: string | Buffer): string {
	return createHash("sha256").update(data).digest("hex");
}

function makeSimpleUnifiedDiff(relPath: string, before: string, after: string): string {
	const oldLines = before.length ? before.split("\n") : [];
	const newLines = after.length ? after.split("\n") : [];
	const header = [`--- a/${relPath}`, `+++ b/${relPath}`, `@@ -1,${oldLines.length} +1,${newLines.length} @@`];
	const body: string[] = [];
	const maxLen = Math.max(oldLines.length, newLines.length);
	for (let i = 0; i < maxLen; i += 1) {
		const a = oldLines[i];
		const b = newLines[i];
		if (a === b) {
			if (a !== undefined) body.push(` ${a}`);
		} else {
			if (a !== undefined) body.push(`-${a}`);
			if (b !== undefined) body.push(`+${b}`);
		}
	}
	return [...header, ...body].join("\n");
}

export class StagingArea {
	readonly workspaceDir: string;
	readonly stagingDir: string;

	constructor(workspaceDir: string, stagingDir: string) {
		this.workspaceDir = canonicalPath(workspaceDir);
		this.stagingDir = canonicalPath(stagingDir);
		mkdirSync(this.stagingDir, { recursive: true });
	}

	private readCurrent(relPath: string): { text: string; origSha: string | null } {
		const staged = join(this.stagingDir, relPath);
		const orig = join(this.workspaceDir, relPath);
		const origSha = existsSync(orig) ? sha256Hex(readFileSync(orig)) : null;
		if (existsSync(staged)) {
			return { text: readFileSync(staged, "utf8"), origSha };
		}
		if (existsSync(orig)) {
			return { text: readFileSync(orig, "utf8"), origSha };
		}
		return { text: "", origSha: null };
	}

	stageWrite(rawPath: string, content: string): StagedChange {
		const target = resolveContainedPath(this.workspaceDir, rawPath);
		const relPath = toRelativePosix(this.workspaceDir, target);
		const { text: before, origSha } = this.readCurrent(relPath);
		const stagedPath = join(this.stagingDir, relPath);
		mkdirSync(dirname(stagedPath), { recursive: true });
		writeFileSync(stagedPath, content, "utf8");
		return {
			relPath,
			stagedPath,
			unifiedDiff: makeSimpleUnifiedDiff(relPath, before, content),
			originalSha256: origSha,
			stagedSha256: sha256Hex(content),
		};
	}

	stageEdits(rawPath: string, edits: Array<{ oldText: string; newText: string }>): StagedChange {
		if (!Array.isArray(edits) || edits.length === 0) {
			throw new Error("edits must be a non-empty list");
		}
		const target = resolveContainedPath(this.workspaceDir, rawPath);
		const relPath = toRelativePosix(this.workspaceDir, target);
		const { text: current, origSha } = this.readCurrent(relPath);
		if (!current && origSha === null) {
			throw new Error(`file does not exist: ${relPath}`);
		}

		// Match pi 1.8.0 non-overlapping multi-edit semantics against original snapshot.
		const spans: Array<{ start: number; end: number; newText: string }> = [];
		for (let idx = 0; idx < edits.length; idx += 1) {
			const { oldText, newText } = edits[idx];
			if (!oldText) {
				throw new Error(`edit[${idx}].oldText must be non-empty`);
			}
			const first = current.indexOf(oldText);
			if (first === -1) {
				throw new Error(`edit[${idx}].oldText not found in ${relPath}`);
			}
			if (current.indexOf(oldText, first + 1) !== -1) {
				throw new Error(`edit[${idx}].oldText is not unique in ${relPath}`);
			}
			spans.push({ start: first, end: first + oldText.length, newText });
		}

		spans.sort((a, b) => a.start - b.start);
		for (let i = 1; i < spans.length; i += 1) {
			if (spans[i].start < spans[i - 1].end) {
				throw new Error(`overlapping edits in ${relPath}`);
			}
		}

		let updated = "";
		let cursor = 0;
		for (const sp of spans) {
			updated += current.slice(cursor, sp.start) + sp.newText;
			cursor = sp.end;
		}
		updated += current.slice(cursor);

		const stagedPath = join(this.stagingDir, relPath);
		mkdirSync(dirname(stagedPath), { recursive: true });
		writeFileSync(stagedPath, updated, "utf8");
		return {
			relPath,
			stagedPath,
			unifiedDiff: makeSimpleUnifiedDiff(relPath, current, updated),
			originalSha256: origSha,
			stagedSha256: sha256Hex(updated),
		};
	}

	promoteStaged(relPath: string): string {
		const target = resolveContainedPath(this.workspaceDir, relPath);
		const cleanRel = toRelativePosix(this.workspaceDir, target);
		const stagedPath = join(this.stagingDir, cleanRel);
		if (!existsSync(stagedPath)) {
			throw new Error(`no staged file for ${cleanRel}`);
		}
		mkdirSync(dirname(target), { recursive: true });
		const data = readFileSync(stagedPath);
		writeFileSync(target, data);
		// Clear promoted staging copy so subsequent edits read live workspace disk state (incl. shell changes).
		rmSync(stagedPath, { force: true });
		return target;
	}

	discardStaged(relPath: string): void {
		const target = resolveContainedPath(this.workspaceDir, relPath);
		const cleanRel = toRelativePosix(this.workspaceDir, target);
		const stagedPath = join(this.stagingDir, cleanRel);
		rmSync(stagedPath, { force: true });
	}
}

export class ApprovalQueue {
	readonly stateDir: string;
	readonly ledgerPath: string;
	private readonly secret: Buffer;

	constructor(stateDir: string) {
		this.stateDir = canonicalPath(stateDir);
		mkdirSync(this.stateDir, { recursive: true });
		this.ledgerPath = join(this.stateDir, "pi_approvals.jsonl");
		const keyPath = join(this.stateDir, ".approval_hmac.key");
		if (existsSync(keyPath)) {
			this.secret = readFileSync(keyPath);
		} else {
			this.secret = randomBytes(32);
			writeFileSync(keyPath, this.secret);
			try {
				chmodSync(keyPath, 0o600);
			} catch {
				// best-effort on non-POSIX filesystems
			}
		}
	}

	private sign(fields: Omit<ApprovalRecord, "hmac_sha256">): string {
		const canonical = JSON.stringify(fields, Object.keys(fields).sort());
		return createHmac("sha256", this.secret).update(canonical, "utf8").digest("hex");
	}

	createPending(params: {
		taskId: string;
		actionType: string;
		riskCategory: string;
		summary: string;
		payload: Record<string, unknown>;
		unifiedDiff?: string;
		status?: string;
	}): ApprovalRecord {
		const approvalId = `apr_${randomBytes(6).toString("hex")}`;
		const unifiedDiff = params.unifiedDiff ?? "";
		const planBasis = JSON.stringify({
			action_type: params.actionType,
			risk_category: params.riskCategory,
			payload: params.payload,
			unified_diff: unifiedDiff,
		});
		const planSha = sha256Hex(planBasis);
		const idempotencyKey = sha256Hex(`${params.taskId}:${planSha}`).slice(0, 24);
		const base: Omit<ApprovalRecord, "hmac_sha256"> = {
			approval_id: approvalId,
			task_id: params.taskId,
			action_type: params.actionType,
			risk_category: params.riskCategory,
			summary: params.summary,
			payload: params.payload,
			unified_diff: unifiedDiff,
			plan_sha256: planSha,
			idempotency_key: idempotencyKey,
			status: params.status ?? "PENDING_APPROVAL",
			created_at_cst: isoCst(),
		};
		const record: ApprovalRecord = {
			...base,
			hmac_sha256: this.sign(base),
		};
		appendFileSync(this.ledgerPath, `${JSON.stringify(record)}\n`, "utf8");
		return record;
	}

	recordInteractiveDecision(params: {
		taskId: string;
		actionType: string;
		riskCategory: string;
		summary: string;
		payload: Record<string, unknown>;
		unifiedDiff?: string;
		approved: boolean;
	}): ApprovalRecord {
		return this.createPending({
			...params,
			status: params.approved ? "APPROVED_INTERACTIVE" : "DENIED_INTERACTIVE",
		});
	}

	verify(record: ApprovalRecord): boolean {
		const { hmac_sha256: sig, ...rest } = record;
		const expected = this.sign(rest);
		const a = Buffer.from(sig, "utf8");
		const b = Buffer.from(expected, "utf8");
		return a.length === b.length && timingSafeEqual(a, b);
	}
}

export interface UndoEntry {
	seq: number;
	op: "edit" | "write";
	rel_path: string;
	existed_before: boolean;
	backup_file: string | null;
	before_sha256: string | null;
	after_sha256: string;
	ts_cst: string;
}

export interface UndoManifest {
	version: number;
	task_id: string;
	workspace_dir: string;
	created_at_cst: string;
	updated_at_cst: string;
	entries: UndoEntry[];
	rolled_back_at_cst: string | null;
}

export class UndoManager {
	readonly workspaceDir: string;
	readonly stateDir: string;
	readonly taskId: string;
	readonly undoRoot: string;
	readonly taskDir: string;
	readonly manifestPath: string;
	private indexed = false;

	constructor(workspaceDir: string, stateDir: string, taskId: string) {
		this.workspaceDir = canonicalPath(workspaceDir);
		this.stateDir = canonicalPath(stateDir);
		this.taskId = taskId;
		this.undoRoot = join(this.stateDir, "undo");
		this.taskDir = join(this.undoRoot, taskId);
		this.manifestPath = join(this.taskDir, "manifest.json");
	}

	private loadManifest(): UndoManifest {
		if (existsSync(this.manifestPath)) {
			return JSON.parse(readFileSync(this.manifestPath, "utf8")) as UndoManifest;
		}
		const now = isoCst();
		return {
			version: 1,
			task_id: this.taskId,
			workspace_dir: this.workspaceDir,
			created_at_cst: now,
			updated_at_cst: now,
			entries: [],
			rolled_back_at_cst: null,
		};
	}

	snapshotBeforeMutation(rawPath: string, op: "edit" | "write", afterContent: string | Buffer): UndoEntry {
		const target = resolveContainedPath(this.workspaceDir, rawPath);
		const relPath = toRelativePosix(this.workspaceDir, target);
		mkdirSync(join(this.taskDir, "files"), { recursive: true });

		const manifest = this.loadManifest();
		const seq = manifest.entries.length + 1;
		const existedBefore = existsSync(target);
		let backupFile: string | null = null;
		let beforeSha: string | null = null;

		if (existedBefore) {
			const beforeBytes = readFileSync(target);
			beforeSha = sha256Hex(beforeBytes);
			const fname = `${String(seq).padStart(4, "0")}_${beforeSha.slice(0, 12)}.bak`;
			backupFile = `files/${fname}`;
			writeFileSync(join(this.taskDir, backupFile), beforeBytes);
		}

		const now = isoCst();
		const entry: UndoEntry = {
			seq,
			op,
			rel_path: relPath,
			existed_before: existedBefore,
			backup_file: backupFile,
			before_sha256: beforeSha,
			after_sha256: sha256Hex(afterContent),
			ts_cst: now,
		};
		manifest.entries.push(entry);
		manifest.updated_at_cst = now;
		// Clear rolled_back marker if new mutations happen in the same task after an earlier undo.
		manifest.rolled_back_at_cst = null;
		writeFileSync(this.manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");

		if (!this.indexed) {
			appendFileSync(
				join(this.undoRoot, "index.jsonl"),
				`${JSON.stringify({ task_id: this.taskId, workspace_dir: this.workspaceDir, created_at_cst: now })}\n`,
				"utf8",
			);
			this.indexed = true;
		}
		return entry;
	}
}
