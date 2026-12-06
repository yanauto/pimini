import { existsSync, lstatSync, readdirSync, readFileSync, statSync } from "node:fs";
import { basename, dirname, join } from "node:path";

import { isExternalSource, sanitizeUntrustedText, type SanitizeFinding } from "./grounding.ts";
import {
	canonicalPath,
	isSeatbeltAvailable,
	resolveContainedPath,
	runSandboxed,
	toRelativePosix,
	type SandboxPolicy,
} from "./seatbelt.ts";

const SKIP_DIRS = new Set([".git", ".venv", "__pycache__", "node_modules", ".pimini"]);
const MAX_SNIPPET_CHARS = 200;
const MAX_FILE_BYTES = 512 * 1024;

export interface SearchResult {
	output: string;
	matchCount: number;
	filenameMatchCount: number;
	truncated: boolean;
	quarantineEvents: Array<{ source_uri: string; findings: SanitizeFinding[] }>;
	engine: "rg_seatbelt" | "node";
}

function escapeRegExp(s: string): string {
	return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function globToRegExp(glob: string): RegExp {
	let out = "^";
	for (let i = 0; i < glob.length; i += 1) {
		const ch = glob[i];
		if (ch === "*") {
			if (glob[i + 1] === "*") {
				out += ".*";
				i += 1;
			} else {
				out += "[^/]*";
			}
		} else if (ch === "?") {
			out += "[^/]";
		} else {
			out += escapeRegExp(ch);
		}
	}
	return new RegExp(`${out}$`);
}

function buildPatternRegex(pattern: string, ignoreCase: boolean, literal: boolean): RegExp {
	const flags = ignoreCase ? "i" : "";
	if (literal) {
		return new RegExp(escapeRegExp(pattern), flags);
	}
	try {
		return new RegExp(pattern, flags);
	} catch {
		return new RegExp(escapeRegExp(pattern), flags);
	}
}

function trimSnippet(line: string): string {
	const clean = line.replace(/\r?\n$/, "");
	if (clean.length <= MAX_SNIPPET_CHARS) return clean;
	return `${clean.slice(0, MAX_SNIPPET_CHARS - 3)}...`;
}

function findRgBinary(): string | null {
	const candidates = [
		...(process.env.PATH ? process.env.PATH.split(":").map((d) => join(d, "rg")) : []),
		"/opt/homebrew/bin/rg",
		"/usr/local/bin/rg",
		"/usr/bin/rg",
	];
	for (const p of candidates) {
		try {
			if (existsSync(p) && statSync(p).isFile()) {
				return p;
			}
		} catch {
			continue;
		}
	}
	return null;
}

function walkFiles(
	wsReal: string,
	searchRoot: string,
	globRx: RegExp | null,
): Array<{ absPath: string; relPath: string }> {
	const results: Array<{ absPath: string; relPath: string }> = [];
	const rootStat = lstatSync(searchRoot);
	if (rootStat.isFile()) {
		results.push({ absPath: searchRoot, relPath: toRelativePosix(wsReal, searchRoot) });
		return results;
	}
	const stack: string[] = [searchRoot];
	while (stack.length > 0) {
		const dir = stack.pop()!;
		let entries: string[];
		try {
			entries = readdirSync(dir).sort();
		} catch {
			continue;
		}
		const subDirs: string[] = [];
		for (const name of entries) {
			const full = join(dir, name);
			let st;
			try {
				st = lstatSync(full);
			} catch {
				continue;
			}
			if (st.isSymbolicLink()) continue;
			if (st.isDirectory()) {
				if (!SKIP_DIRS.has(name)) {
					subDirs.push(full);
				}
			} else if (st.isFile()) {
				const rel = toRelativePosix(wsReal, full);
				if (globRx && !globRx.test(basename(full)) && !globRx.test(rel)) {
					continue;
				}
				results.push({ absPath: full, relPath: rel });
			}
		}
		for (let i = subDirs.length - 1; i >= 0; i -= 1) {
			stack.push(subDirs[i]);
		}
	}
	return results;
}

async function searchViaRgSeatbelt(
	wsReal: string,
	searchRoot: string,
	pattern: string,
	options: {
		globFilter?: string;
		ignoreCase: boolean;
		literal: boolean;
		limit: number;
		policy: SandboxPolicy;
		signal?: AbortSignal;
	},
): Promise<{ hits: Array<[string, number, string]>; truncated: boolean } | null> {
	const rgBin = findRgBinary();
	if (!rgBin) return null;

	const relTarget = searchRoot === wsReal ? "." : toRelativePosix(wsReal, searchRoot);
	const argv = [
		rgBin,
		"--no-heading",
		"--line-number",
		"--with-filename",
		"--color=never",
		"--max-filesize=512K",
		"--sort=path",
	];
	if (options.ignoreCase) argv.push("--ignore-case");
	if (options.literal) argv.push("--fixed-strings");
	if (options.globFilter) argv.push("--glob", options.globFilter);
	argv.push("--", pattern, relTarget);

	const rgRoot = canonicalPath(dirname(dirname(canonicalPath(rgBin))));
	const extraRoRoots = rgRoot !== "/" ? [rgRoot] : [];
	const res = await runSandboxed(options.policy, argv, {
		cwd: wsReal,
		extraRoRoots,
		signal: options.signal,
	});
	if (res.exitCode !== 0 && res.exitCode !== 1) {
		return null;
	}

	const hits: Array<[string, number, string]> = [];
	let truncated = res.truncated;
	for (const raw of res.stdout.split(/\r?\n/)) {
		if (!raw) continue;
		const first = raw.indexOf(":");
		if (first <= 0) continue;
		const second = raw.indexOf(":", first + 1);
		if (second <= first + 1) continue;
		const pRaw = raw.slice(0, first);
		const lnRaw = raw.slice(first + 1, second);
		if (!/^\d+$/.test(lnRaw)) continue;
		const snippet = raw.slice(second + 1);
		const rel = pRaw.startsWith("./") ? pRaw.slice(2) : pRaw;
		hits.push([rel, Number(lnRaw), snippet]);
		if (hits.length >= options.limit) {
			truncated = true;
			break;
		}
	}
	return { hits, truncated };
}

function searchNode(
	files: Array<{ absPath: string; relPath: string }>,
	rx: RegExp,
	limit: number,
): { hits: Array<[string, number, string]>; truncated: boolean } {
	const hits: Array<[string, number, string]> = [];
	for (const { absPath, relPath } of files) {
		let raw: Buffer;
		try {
			if (statSync(absPath).size > MAX_FILE_BYTES) continue;
			raw = readFileSync(absPath);
		} catch {
			continue;
		}
		if (raw.subarray(0, 4096).includes(0)) continue;
		const lines = raw.toString("utf8").split(/\r?\n/);
		for (let i = 0; i < lines.length; i += 1) {
			if (rx.test(lines[i])) {
				hits.push([relPath, i + 1, lines[i]]);
				if (hits.length >= limit) {
					return { hits, truncated: true };
				}
			}
		}
	}
	return { hits, truncated: false };
}

export async function searchWorkspace(
	workspaceDir: string,
	pattern: string,
	options?: {
		subpath?: string;
		globFilter?: string;
		ignoreCase?: boolean;
		literal?: boolean;
		limit?: number;
		policy?: SandboxPolicy;
		signal?: AbortSignal;
	},
): Promise<SearchResult> {
	const wsReal = canonicalPath(workspaceDir);
	const cappedLimit = Math.max(1, Math.min(100, Math.floor(options?.limit ?? 30)));
	const ignoreCase = options?.ignoreCase ?? true;
	const literal = options?.literal ?? false;
	const searchRoot = resolveContainedPath(wsReal, options?.subpath || ".");
	if (!existsSync(searchRoot)) {
		throw new Error(`search path not found: ${options?.subpath || "."}`);
	}

	const globRx = options?.globFilter ? globToRegExp(options.globFilter) : null;
	const rx = buildPatternRegex(pattern, ignoreCase, literal);

	let engine: "rg_seatbelt" | "node" = "node";
	let rawHits: Array<[string, number, string]> | null = null;
	let truncated = false;

	if (options?.policy && options.policy.mode === "seatbelt" && isSeatbeltAvailable()) {
		const rgRes = await searchViaRgSeatbelt(wsReal, searchRoot, pattern, {
			globFilter: options.globFilter,
			ignoreCase,
			literal,
			limit: cappedLimit,
			policy: options.policy,
			signal: options.signal,
		});
		if (rgRes !== null) {
			rawHits = rgRes.hits;
			truncated = rgRes.truncated;
			engine = "rg_seatbelt";
		}
	}

	let walkedFiles: Array<{ absPath: string; relPath: string }> | null = null;
	if (rawHits === null) {
		walkedFiles = walkFiles(wsReal, searchRoot, globRx);
		const nodeRes = searchNode(walkedFiles, rx, cappedLimit);
		rawHits = nodeRes.hits;
		truncated = nodeRes.truncated;
	}

	const quarantineEvents: Array<{ source_uri: string; findings: SanitizeFinding[] }> = [];
	const formattedLines: string[] = [];
	for (const [rel, lnNo, snippet] of rawHits) {
		let safeSnippet = snippet;
		if (isExternalSource(rel)) {
			const res = sanitizeUntrustedText(snippet);
			if (res.findings.length > 0) {
				quarantineEvents.push({ source_uri: rel, findings: res.findings });
			}
			safeSnippet = res.text;
		}
		formattedLines.push(`${rel}:${lnNo}: ${trimSnippet(safeSnippet)}`);
	}

	const fnMatches: string[] = [];
	if (formattedLines.length < cappedLimit) {
		const files = walkedFiles ?? walkFiles(wsReal, searchRoot, globRx);
		const seen = new Set(rawHits.map(([rel]) => rel));
		const maxFn = Math.min(15, cappedLimit);
		for (const { relPath } of files) {
			if (seen.has(relPath)) continue;
			if (rx.test(relPath)) {
				fnMatches.push(relPath);
				if (fnMatches.length >= maxFn) break;
			}
		}
	}

	const sections: string[] = [];
	if (formattedLines.length > 0) sections.push(formattedLines.join("\n"));
	if (fnMatches.length > 0) sections.push(`[FILENAME_MATCHES]\n${fnMatches.join("\n")}`);

	let output: string;
	if (sections.length === 0) {
		output = "(no matches)";
	} else {
		output = sections.join("\n");
		if (truncated) {
			output += `\n[TRUNCATED at limit=${cappedLimit}; refine pattern or subpath]`;
		}
	}

	return {
		output,
		matchCount: formattedLines.length,
		filenameMatchCount: fnMatches.length,
		truncated,
		quarantineEvents,
		engine,
	};
}
