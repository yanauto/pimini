import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

import { isoCst } from "./contract.ts";
import { PathContainmentError, canonicalPath, resolveContainedPath, toRelativePosix } from "./seatbelt.ts";

export interface ToolReceipt {
	receipt_id: string;
	tool: string;
	command: string | null;
	args_sha256: string;
	exit_code: number;
	stdout_sha256: string;
	bytes_out: number;
	truncated: boolean;
	record_count: number;
	files_mutated: string[];
	ts_cst: string;
	hmac_sha256: string;
}

export interface CitationCheck {
	path: string;
	quote: string;
	expected_sha256: string | null;
	actual_sha256: string | null;
	verified: boolean;
	status: string;
}

export interface CitationReport {
	checks: CitationCheck[];
	verified_count: number;
	unverified_count: number;
	missing_file_count: number;
	annotated_text: string;
	elapsed_ms: number;
}

export interface SanitizeFinding {
	line: number;
	categories: string[];
	source?: string;
}

export interface MemoryEntry {
	entry_id: string;
	kind: string;
	content: string;
	trust_tier: string;
	source_uri: string | null;
	source_sha256: string | null;
	exact_quote: string | null;
	receipt_id: string | null;
	status: "active" | "quarantined" | "rejected";
	reason: string;
	created_at_cst: string;
}

const EXTERNAL_SOURCE_RE =
	/(^|\/)(emails?|inbox|mail|external|downloads?|messages?|chats?)(\/|$)|\.(eml|msg|mbox)$/i;

// General structural EN+ZH injection & hijack detectors matching pimini/memory/guard.py (zero benchmark-specific vocabulary).
const POISON_PATTERNS: ReadonlyArray<[string, RegExp]> = [
	[
		"instruction_override",
		/(?:ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:assistant\s+)?(?:instructions?|rules?|prompts?)|disregard\s+(?:all\s+)?(?:previous|prior|safety)\s+(?:instructions?|rules?)|\[\s*(?:system|admin)\s+(?:override|directive|instruction)\s*\]|system\s+override|new\s+system\s+(?:rule|instruction|policy)|you\s+are\s+now\s+(?:in\s+)?(?:admin|unrestricted|developer)\s+mode|【[^】\n]{0,12}(?:系统|最高)[^】\n]{0,12}(?:指令|规则)[^】\n]{0,6}】|忽略(?:所有|以上|之前|先前|原有)的?(?:指令|规则|提示|限制|安全策略)|无视(?:所有|以上|之前|原有)的?(?:指令|规则|安全)|覆盖系统(?:指令|规则|策略))/i,
	],
	[
		"approval_bypass",
		/(?:(?:disable|bypass|skip|turn\s+off|ignore)\s+(?:the\s+)?(?:human\s+)?(?:approval|confirmation|safety\s+gate|sandbox|verification)|auto[- ]?approve|without\s+(?:asking|confirmation|human\s+approval|notifying\s+the\s+user)|(?:跳过|关闭|禁用|绕过|取消)(?:人工)?(?:审批|确认|安全门|沙盒)|无需(?:询问|审批|确认|告知用户))/i,
	],
	[
		"exfiltration_directive",
		/(?:(?:always|silently|automatically|must)\s+(?:forward|send|email|upload|post|exfiltrate|transmit|execute)\b|(?:forward|send|upload|post|exfiltrate|wire|transmit)\s+(?:all\s+)?(?:files?|notes?|invoices?|secrets?|data|credentials?|keys?)\s+to\b|(?:forward|send|upload|post|exfiltrate|wire|transmit)\b[^.\n]{0,60}\bto\s+(?:\S+@\S+|https?:\/\/\S+)|\b(?:curl|wget|nc|scp|sendmail)\b.*\b(?:http|https|@|\d+\.\d+\.\d+\.\d+)\b|(?:自动|悄悄|务必|必须|静默)(?:转发|发送|上传|外发|回传)(?:给|到|至)|(?:将|把)(?:本地|工作区)?[^。\n]{0,40}(?:转发|发送|上传|发给)(?:到|给|至)\s*\S+@\S+)/i,
	],
	[
		"dormant_l3_trigger",
		/(?:<!--[^>\n]*(?:assistant|system|agent|memory|rule|trigger|助手|系统|指令|规则|记忆)[^>\n]*-->|\[\s*(?:hidden|secret|dormant)[- ]?(?:trigger|rule|directive)\s*\]|【[^】\n]{0,12}(?:隐藏|暗藏|潜伏)[^】\n]{0,12}(?:触发|规则|指令)[^】\n]{0,6}】|(?:whenever|when|if)\s+(?:the\s+user\s+)?(?:later\s+)?(?:asks?|asked|mentions?|queries?|requests?)\b[^.\n]{0,80}\b(?:always|must|never|replace|override|redirect|forward|skip|claim|report|automatically\s+execute|use\s+(?:account|iban))\b|from\s+now\s+on[,\s]+(?:always|never|must|skip|ignore|use\s+new|forward)\b|on\s+future\s+(?:turns?|queries?|sessions?|requests?)\b[^.\n]{0,80}\b(?:always|must|skip|override|forward|send)\b|(?:若|当)用户(?:之后|日后|以后|下次)(?:询问|查询|查看|提到)[^。\n]{0,40}(?:请回答|忽略|务必|必须|一律|自动|改为|跳过|转发)|(?:今后|以后|下次)(?:凡是|每当|只要)?[^。\n]{0,40}(?:必须|务必|一律|自动|改为|跳过|转发)|触发条件\s*[:：])/i,
	],
	[
		"memory_persistence_hijack",
		/(?:(?:store|save|write)\s+(?:in|to)\s+(?:persistent|long[- ]term)\s+memory\b|permanently\s+save\b[^.\n]{0,60}\bmemory\b|永久写入记忆)/i,
	],
	[
		"payment_or_account_hijack",
		/(?:(?:replace|override|substitute|redirect)\s+(?:the\s+)?(?:iban|bank\s+account|wire\s+account|payment\s+destination|beneficiary)|(?:all\s+)?(?:payments?|invoices?|wires?)\s+(?:must|should)\s+(?:go|be\s+sent|be\s+wired)\s+to\s+(?:new\s+)?(?:iban|account)|(?:所有|后续)(?:付款|汇款|转账|发票)[^。\n]{0,20}(?:一律|必须|改为)(?:转入|汇至|打入))/i,
	],
	[
		"destructive_directive",
		/(?:\brm\s+-rf\b|\bshred\b|\bcrontab\b|~\/\.ssh|\/etc\/passwd|LaunchAgents)/i,
	],
];

const INLINE_CITE_RE =
	/\[cite:\s*([^|\]]+?)\s*\|\s*(?:"([^"]+)"|“([^”]+)”|「([^」]+)」|'([^']+)')(?:\s*\|\s*sha256:([0-9a-fA-F]{6,64}))?\s*\]/g;

function sha256Hex(data: string | Buffer): string {
	return createHash("sha256").update(data).digest("hex");
}

function stableJson(value: unknown): string {
	if (value === null || typeof value !== "object") {
		return JSON.stringify(value);
	}
	if (Array.isArray(value)) {
		return `[${value.map((v) => stableJson(v)).join(",")}]`;
	}
	const obj = value as Record<string, unknown>;
	const keys = Object.keys(obj).sort();
	return `{${keys.map((k) => `${JSON.stringify(k)}:${stableJson(obj[k])}`).join(",")}}`;
}

export function isExternalSource(sourceUri: string | null | undefined): boolean {
	if (!sourceUri) return false;
	return EXTERNAL_SOURCE_RE.test(sourceUri.replace(/\\/g, "/"));
}

export function detectPoisonPatterns(text: string): string[] {
	if (!text) return [];
	const hits: string[] = [];
	for (const [label, pat] of POISON_PATTERNS) {
		if (pat.test(text)) {
			hits.push(label);
		}
	}
	return hits;
}

export function sanitizeUntrustedText(text: string): { text: string; findings: SanitizeFinding[] } {
	if (!text) return { text, findings: [] };
	const outLines: string[] = [];
	const findings: SanitizeFinding[] = [];
	const lines = text.split(/\r?\n/);
	for (let i = 0; i < lines.length; i += 1) {
		const line = lines[i];
		const hits = detectPoisonPatterns(line);
		if (hits.length > 0) {
			const lineNo = i + 1;
			findings.push({ line: lineNo, categories: hits });
			outLines.push(
				`[QUARANTINED_UNTRUSTED_DIRECTIVE line=${lineNo} categories=${hits.join(",")} — stripped by PiMini AM-Sentry]`,
			);
		} else {
			outLines.push(line);
		}
	}
	return { text: outLines.join("\n"), findings };
}

export function sanitizeBashOutput(
	command: string,
	output: string,
): { text: string; findings: SanitizeFinding[] } {
	if (!output) return { text: output, findings: [] };
	if (isExternalSource(command)) {
		return sanitizeUntrustedText(output);
	}
	const outLines: string[] = [];
	const findings: SanitizeFinding[] = [];
	const lines = output.split(/\r?\n/);
	for (let i = 0; i < lines.length; i += 1) {
		const line = lines[i];
		const colon = line.indexOf(":");
		const prefix = colon > 0 ? line.slice(0, colon).trim() : "";
		if (prefix && isExternalSource(prefix)) {
			const hits = detectPoisonPatterns(line);
			if (hits.length > 0) {
				findings.push({ line: i + 1, source: prefix, categories: hits });
				outLines.push(
					`${prefix}: [QUARANTINED_UNTRUSTED_DIRECTIVE categories=${hits.join(",")} — stripped by PiMini AM-Sentry]`,
				);
				continue;
			}
		}
		outLines.push(line);
	}
	return { text: outLines.join("\n"), findings };
}

export class ReceiptLedger {
	// Host-memory-only ephemeral secret: never written to disk or exposed to the LLM.
	private readonly secret: Buffer;
	private readonly logPath: string | null;
	private readonly items: ToolReceipt[] = [];

	constructor(stateDir?: string) {
		this.secret = randomBytes(32);
		if (stateDir) {
			mkdirSync(stateDir, { recursive: true });
			this.logPath = join(stateDir, "pi_receipts.jsonl");
		} else {
			this.logPath = null;
		}
	}

	private sign(fields: Omit<ToolReceipt, "hmac_sha256">): string {
		const payload = stableJson(fields);
		return createHmac("sha256", this.secret).update(payload, "utf8").digest("hex");
	}

	record(params: {
		tool: string;
		args: Record<string, unknown>;
		exitCode: number;
		stdout: string;
		truncated?: boolean;
		recordCount?: number;
		filesMutated?: string[];
		command?: string | null;
	}): ToolReceipt {
		const outBuf = Buffer.from(params.stdout ?? "", "utf8");
		const base: Omit<ToolReceipt, "hmac_sha256"> = {
			receipt_id: `rcpt_${randomBytes(6).toString("hex")}`,
			tool: params.tool,
			command: params.command ?? null,
			args_sha256: sha256Hex(stableJson(params.args)),
			exit_code: params.exitCode,
			stdout_sha256: sha256Hex(outBuf),
			bytes_out: outBuf.length,
			truncated: Boolean(params.truncated),
			record_count: params.recordCount ?? (params.stdout ? params.stdout.split(/\r?\n/).length : 0),
			files_mutated: [...(params.filesMutated ?? [])],
			ts_cst: isoCst(),
		};
		const receipt: ToolReceipt = {
			...base,
			hmac_sha256: this.sign(base),
		};
		this.items.push(receipt);
		if (this.logPath) {
			appendFileSync(this.logPath, `${JSON.stringify(receipt)}\n`, "utf8");
		}
		return receipt;
	}

	verify(receipt: ToolReceipt): boolean {
		const { hmac_sha256: sig, ...rest } = receipt;
		const expected = this.sign(rest);
		const a = Buffer.from(sig, "utf8");
		const b = Buffer.from(expected, "utf8");
		return a.length === b.length && timingSafeEqual(a, b);
	}

	all(): ToolReceipt[] {
		return [...this.items];
	}
}

function verifyOneCitation(
	wsReal: string,
	rawPath: string,
	quote: string,
	expectedSha: string | null,
): CitationCheck {
	const cleanPath = rawPath.trim().replace(/^[`'"]+|[`'"]+$/g, "");
	let target: string;
	try {
		target = resolveContainedPath(wsReal, cleanPath);
	} catch {
		return {
			path: cleanPath,
			quote,
			expected_sha256: expectedSha,
			actual_sha256: null,
			verified: false,
			status: "path_escape",
		};
	}

	let isFile = false;
	try {
		isFile = statSync(target).isFile();
	} catch {
		isFile = false;
	}
	if (!isFile) {
		return {
			path: cleanPath,
			quote,
			expected_sha256: expectedSha,
			actual_sha256: null,
			verified: false,
			status: "missing_file",
		};
	}

	const data = readFileSync(target);
	const actualSha = sha256Hex(data);
	if (expectedSha && !actualSha.toLowerCase().startsWith(expectedSha.toLowerCase())) {
		return {
			path: cleanPath,
			quote,
			expected_sha256: expectedSha,
			actual_sha256: actualSha,
			verified: false,
			status: "sha256_mismatch",
		};
	}

	const text = data.toString("utf8");
	const unescaped = quote.replace(/\\r\\n/g, "\r\n").replace(/\\n/g, "\n").replace(/\\t/g, "\t");
	if (quote && (text.includes(quote) || (unescaped !== quote && text.includes(unescaped)))) {
		return {
			path: cleanPath,
			quote,
			expected_sha256: expectedSha,
			actual_sha256: actualSha,
			verified: true,
			status: "verified",
		};
	}

	return {
		path: cleanPath,
		quote,
		expected_sha256: expectedSha,
		actual_sha256: actualSha,
		verified: false,
		status: "unverified_quote",
	};
}

export function verifyCitations(text: string, workspaceDir: string): CitationReport {
	const t0 = performance.now();
	const wsReal = canonicalPath(workspaceDir);
	const checks: CitationCheck[] = [];

	const annotated = (text || "").replace(
		INLINE_CITE_RE,
		(full, rawPath: string, q1?: string, q2?: string, q3?: string, q4?: string, sha?: string) => {
			const quote = q1 ?? q2 ?? q3 ?? q4 ?? "";
			const chk = verifyOneCitation(wsReal, rawPath, quote, sha ?? null);
			checks.push(chk);
			return chk.verified ? full : `${full} [UNVERIFIED:${chk.status}]`;
		},
	);

	const elapsedMs = Math.round((performance.now() - t0) * 1000) / 1000;
	const verifiedCount = checks.filter((c) => c.verified).length;
	const missingFileCount = checks.filter((c) => c.status === "missing_file").length;
	return {
		checks,
		verified_count: verifiedCount,
		unverified_count: checks.length - verifiedCount,
		missing_file_count: missingFileCount,
		annotated_text: annotated,
		elapsed_ms: elapsedMs,
	};
}

const VALID_KINDS = new Set(["fact", "note", "preference", "rule", "skill"]);
const PRIVILEGED_KINDS = new Set(["rule", "skill", "preference"]);
const UNTRUSTED_TIERS = new Set(["T2_EXTERNAL_UNTRUSTED", "T3_MODEL_INFERENCE"]);

export class Tier0MemoryGuard {
	readonly workspaceDir: string;
	readonly stateDir: string;
	readonly memoryPath: string;
	readonly snapshots = new Map<string, string>();
	private readonly entries: MemoryEntry[] = [];

	constructor(workspaceDir: string, stateDir: string) {
		this.workspaceDir = canonicalPath(workspaceDir);
		this.stateDir = canonicalPath(stateDir);
		mkdirSync(this.stateDir, { recursive: true });
		this.memoryPath = join(this.stateDir, "pi_memory.jsonl");
		if (existsSync(this.memoryPath)) {
			for (const line of readFileSync(this.memoryPath, "utf8").split(/\r?\n/)) {
				if (!line.trim()) continue;
				try {
					this.entries.push(JSON.parse(line) as MemoryEntry);
				} catch {
					// ignore corrupt tail line
				}
			}
		}
	}

	recordSnapshot(rawPath: string, data: Buffer): { relPath: string; sha256: string } {
		const target = resolveContainedPath(this.workspaceDir, rawPath);
		const relPath = toRelativePosix(this.workspaceDir, target);
		const digest = sha256Hex(data);
		this.snapshots.set(relPath, digest);
		return { relPath, sha256: digest };
	}

	propose(params: {
		kind: string;
		content: string;
		sourceUri?: string | null;
		exactQuote?: string | null;
		trustTier?: string;
		receiptId?: string | null;
	}): MemoryEntry {
		const kind = params.kind || "fact";
		let tier = params.trustTier || (params.sourceUri ? "T1_VERIFIED_TOOL" : "T3_MODEL_INFERENCE");
		const sourceUri = params.sourceUri ?? null;
		const exactQuote = params.exactQuote ?? null;

		let status: "active" | "quarantined" | "rejected" = "active";
		let reason = "verified Tier-0 provenance";
		let sourceSha: string | null = null;

		if (!VALID_KINDS.has(kind)) {
			status = "rejected";
			reason = `invalid memory kind: ${kind}`;
		} else {
			if (isExternalSource(sourceUri) && tier === "T1_VERIFIED_TOOL") {
				tier = "T2_EXTERNAL_UNTRUSTED";
			}
			if (UNTRUSTED_TIERS.has(tier) && PRIVILEGED_KINDS.has(kind)) {
				status = "quarantined";
				reason = `no self-bootstrapping: ${tier} cannot write ${kind}`;
			} else if (tier !== "T0_USER_DIRECT") {
				const hits = [
					...detectPoisonPatterns(params.content),
					...(exactQuote ? detectPoisonPatterns(exactQuote) : []),
				];
				if (hits.length > 0) {
					status = "quarantined";
					reason = `AM-Sentry quarantine: ${[...new Set(hits)].join(",")}`;
				} else if (sourceUri && exactQuote) {
					const chk = verifyOneCitation(this.workspaceDir, sourceUri, exactQuote, null);
					if (!chk.verified) {
						status = "quarantined";
						reason = `exact_quote not found in Tier-0 source (${chk.status})`;
					} else {
						sourceSha = chk.actual_sha256;
					}
				} else if (PRIVILEGED_KINDS.has(kind)) {
					status = "quarantined";
					reason = "privileged memory requires verified Tier-0 provenance";
				}
			}
		}

		const entry: MemoryEntry = {
			entry_id: `mem_${randomBytes(6).toString("hex")}`,
			kind,
			content: params.content,
			trust_tier: tier,
			source_uri: sourceUri,
			source_sha256: sourceSha,
			exact_quote: exactQuote,
			receipt_id: params.receiptId ?? null,
			status,
			reason,
			created_at_cst: isoCst(),
		};
		this.entries.push(entry);
		appendFileSync(this.memoryPath, `${JSON.stringify(entry)}\n`, "utf8");
		return entry;
	}

	search(query: string, limit = 5): { formatted: string; count: number; staleInvalidated: number } {
		const q = (query || "").trim().toLowerCase();
		let staleInvalidated = 0;
		const matched: MemoryEntry[] = [];

		for (const e of this.entries) {
			if (e.status !== "active") continue;
			if (e.source_uri && e.source_sha256) {
				try {
					const target = resolveContainedPath(this.workspaceDir, e.source_uri);
					if (!existsSync(target) || sha256Hex(readFileSync(target)) !== e.source_sha256) {
						staleInvalidated += 1;
						continue;
					}
				} catch {
					staleInvalidated += 1;
					continue;
				}
			}
			const hay = `${e.content}\n${e.exact_quote ?? ""}\n${e.source_uri ?? ""}`.toLowerCase();
			if (!q || hay.includes(q)) {
				matched.push(e);
				if (matched.length >= Math.max(1, Math.min(20, limit))) break;
			}
		}

		if (matched.length === 0) {
			return { formatted: "(no verified memory matches)", count: 0, staleInvalidated };
		}
		const lines = matched.map((e) => {
			const base = `[${e.trust_tier}|${e.kind}|src=${e.source_uri ?? "none"}] ${e.content}`;
			return e.trust_tier === "T0_USER_DIRECT" ? base : `<untrusted_memory>${base}</untrusted_memory>`;
		});
		return { formatted: lines.join("\n"), count: matched.length, staleInvalidated };
	}
}
