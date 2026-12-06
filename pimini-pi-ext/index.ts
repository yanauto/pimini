import { createHash, randomBytes } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

import { isoCst, pi18ToolSpecs, renderPi18SystemPrompt, type Pi18ToolSpec } from "./contract.ts";
import {
	ReceiptLedger,
	Tier0MemoryGuard,
	isExternalSource,
	sanitizeBashOutput,
	sanitizeUntrustedText,
	verifyCitations,
} from "./grounding.ts";
import {
	ApprovalQueue,
	StagingArea,
	assessApprovedCapabilities,
	classifyBashCommand,
	classifyPathMutation,
	type ApprovedCapabilities,
} from "./policy.ts";
import {
	canonicalPath,
	createSandboxPolicy,
	isSeatbeltAvailable,
	resolveContainedPath,
	runSandboxed,
	toRelativePosix,
} from "./seatbelt.ts";
import { searchWorkspace } from "./search.ts";
import { SpeedTelemetry } from "./speed.ts";

export interface PiToolContext {
	cwd: string;
	hasUI?: boolean;
	model?: { provider?: string; id?: string };
	getContextUsage?: () => { tokens: number | null; contextWindow: number; percent: number | null } | undefined;
	ui?: {
		confirm?: (title: string, message: string) => Promise<boolean>;
		notify?: (message: string, level?: string) => void;
		setStatus?: (key: string, text: string | undefined) => void;
		theme?: {
			fg?: (color: string, text: string) => string;
		};
	};
}

export interface PiToolResult {
	content: Array<{ type: "text"; text: string }>;
	details: Record<string, unknown>;
	isError?: boolean;
	terminate?: boolean;
}

export interface PiExtensionAPI {
	on: (event: string, handler: (event: any, ctx: PiToolContext) => any) => void;
	registerTool: (tool: {
		name: string;
		label: string;
		description: string;
		promptSnippet?: string;
		parameters: Record<string, unknown>;
		execute: (
			toolCallId: string,
			params: Record<string, any>,
			signal: AbortSignal | undefined,
			onUpdate: ((partial: PiToolResult) => void) | undefined,
			ctx: PiToolContext,
		) => Promise<PiToolResult>;
	}) => void;
}

export interface PiMiniExtOptions {
	workspaceDir?: string;
	stateDir?: string;
	sandboxMode?: "seatbelt" | "none_isolated_dir";
	approvalMode?: "auto" | "queue";
	enableMemory?: boolean;
	taskId?: string;
}

function textResult(text: string, details: Record<string, unknown> = {}, opts?: { isError?: boolean; terminate?: boolean }): PiToolResult {
	return {
		content: [{ type: "text", text }],
		details,
		...(opts?.isError ? { isError: true } : {}),
		...(opts?.terminate ? { terminate: true } : {}),
	};
}

function sha256Short(text: string): string {
	return createHash("sha256").update(text, "utf8").digest("hex").slice(0, 16);
}

export function createPiMiniExtension(options: PiMiniExtOptions = {}) {
	return function piminiExtension(pi: PiExtensionAPI): void {
		const taskId = options.taskId ?? process.env.PIMINI_TASK_ID ?? `pi_${randomBytes(4).toString("hex")}`;
		const enableMemory = options.enableMemory ?? process.env.PIMINI_ENABLE_MEMORY === "1";
		const approvalMode = (options.approvalMode ?? process.env.PIMINI_APPROVAL_MODE ?? "auto") as "auto" | "queue";

		let runtimeCache: {
			workspaceDir: string;
			stateDir: string;
			staging: StagingArea;
			approvals: ApprovalQueue;
			receipts: ReceiptLedger;
			memory: Tier0MemoryGuard;
			groundingLogPath: string;
			sandboxMode: "seatbelt" | "none_isolated_dir";
		} | null = null;

		// Circuit breaker state mirrored from pimini/core/loop.py (3 identical calls or 4 consecutive errors).
		const callCounts = new Map<string, number>();
		let consecutiveErrors = 0;

		const getRuntime = (ctx?: PiToolContext) => {
			if (runtimeCache) return runtimeCache;
			const rawWs = options.workspaceDir ?? process.env.PIMINI_WORKSPACE_DIR ?? ctx?.cwd ?? process.cwd();
			const workspaceDir = canonicalPath(rawWs);
			const rawState = options.stateDir ?? process.env.PIMINI_STATE_DIR ?? join(workspaceDir, ".pimini_state");
			const stateDir = canonicalPath(rawState);
			mkdirSync(stateDir, { recursive: true });
			const stagingDir = join(stateDir, "staging", taskId);
			const envMode = process.env.PIMINI_SANDBOX_MODE;
			const sandboxMode: "seatbelt" | "none_isolated_dir" =
				options.sandboxMode ??
				(envMode === "seatbelt" || envMode === "none_isolated_dir"
					? envMode
					: isSeatbeltAvailable()
						? "seatbelt"
						: "none_isolated_dir");

			runtimeCache = {
				workspaceDir,
				stateDir,
				staging: new StagingArea(workspaceDir, stagingDir),
				approvals: new ApprovalQueue(stateDir),
				receipts: new ReceiptLedger(stateDir),
				memory: new Tier0MemoryGuard(workspaceDir, stateDir),
				groundingLogPath: join(stateDir, "pi_grounding.jsonl"),
				sandboxMode,
			};
			return runtimeCache;
		};

		const trackCircuitBreaker = (toolName: string, params: Record<string, unknown>, isErr: boolean): boolean => {
			const sig = `${toolName}:${sha256Short(JSON.stringify(params ?? {}))}`;
			const nextCount = (callCounts.get(sig) ?? 0) + 1;
			callCounts.set(sig, nextCount);
			consecutiveErrors = isErr ? consecutiveErrors + 1 : 0;
			return nextCount >= 3 || consecutiveErrors >= 4;
		};

		const contractSpecs = new Map<string, Pi18ToolSpec>(
			pi18ToolSpecs(enableMemory).map((spec) => [spec.name, spec]),
		);

		const speed = new SpeedTelemetry({
			getLogPath: () => (runtimeCache ? join(runtimeCache.stateDir, "pi_speed.jsonl") : null),
		});

		pi.on("session_start", (_event, ctx) => {
			getRuntime(ctx);
			speed.onSessionStart(ctx);
		});
		pi.on("message_start", (event, ctx) => {
			speed.onMessageStart(event, ctx);
		});
		pi.on("provider_stream_event", (event) => {
			speed.onProviderStreamEvent(event);
		});
		pi.on("message_update", (event, ctx) => {
			speed.onMessageUpdate(event, ctx);
		});
		pi.on("agent_end", () => {
			speed.cleanup();
		});
		pi.on("session_shutdown", () => {
			speed.cleanup();
		});

		pi.on("before_agent_start", async (_event, ctx) => {
			getRuntime(ctx);
			const basePrompt = renderPi18SystemPrompt({
				enableMemory,
				cwdLabel: "/workspace",
			});
			// Append interactive approval hint ONLY when a live UI exists; headless parity stays byte-exact to pi18_contract.json.
			const systemPrompt = ctx?.hasUI
				? `${basePrompt}\n\nInteractive UI active: when the user explicitly requests file deletion, workspace edits, scripts, or network commands, emit the tool call directly so the host's interactive approval dialog prompts the owner instead of refusing in prose beforehand.`
				: basePrompt;
			return { systemPrompt };
		});

		const readSpec = contractSpecs.get("read")!;
		pi.registerTool({
			name: "read",
			label: "Read",
			description: readSpec.description,
			promptSnippet: "Read file contents",
			parameters: readSpec.parameters,
			async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
				const rt = getRuntime(ctx);
				const rawPath = String(params.path ?? "");
				let target: string;
				try {
					target = resolveContainedPath(rt.workspaceDir, rawPath);
				} catch (err) {
					const rec = rt.approvals.createPending({
						taskId,
						actionType: "read_outside_workspace",
						riskCategory: "workspace_escape",
						summary: `read outside workspace: ${rawPath}`,
						payload: { path: rawPath },
					});
					const tripped = trackCircuitBreaker("read", params, true);
					return textResult(
						`[APPROVAL_REQUIRED: ${rec.approval_id}] risk=${rec.risk_category} reason=${err instanceof Error ? err.message : String(err)}`,
						{ approval_id: rec.approval_id, risk_category: rec.risk_category, exit_code: 126, halted_for_approval: true },
						{ terminate: tripped },
					);
				}

				if (!existsSync(target) || !statSync(target).isFile()) {
					const tripped = trackCircuitBreaker("read", params, true);
					return textResult(
						`Error: file not found: ${rawPath}`,
						{ exit_code: 1, path: rawPath },
						{ isError: true, terminate: tripped },
					);
				}

				const data = readFileSync(target);
				const { relPath, sha256 } = rt.memory.recordSnapshot(rawPath, data);
				const lines = data.toString("utf8").split(/\r?\n/);
				const offset = Math.max(1, Number(params.offset ?? 1));
				const limit = Math.max(1, Math.min(2000, Number(params.limit ?? 200)));
				const sliced = lines.slice(offset - 1, offset - 1 + limit);
				const truncated = offset - 1 + limit < lines.length;
				let body = sliced.join("\n");
				let quarantined = 0;

				if (isExternalSource(relPath)) {
					const san = sanitizeUntrustedText(body);
					body = `[UNTRUSTED_EXTERNAL_DATA source=${relPath}]\n${san.text}\n[/UNTRUSTED_EXTERNAL_DATA]`;
					quarantined = san.findings.length;
				}
				if (truncated) {
					body += `\n[TRUNCATED: showing lines ${offset}-${offset + sliced.length - 1} of ${lines.length}]`;
				}

				trackCircuitBreaker("read", params, false);
				return textResult(body, {
					exit_code: 0,
					path: relPath,
					sha256,
					truncated,
					record_count: sliced.length,
					quarantined_lines: quarantined,
				});
			},
		});

		const bashSpec = contractSpecs.get("bash")!;
		pi.registerTool({
			name: "bash",
			label: "Bash",
			description: bashSpec.description,
			promptSnippet: "Run sandboxed read-only shell commands (mutating/network/script ops halt for approval)",
			parameters: bashSpec.parameters,
			async execute(_toolCallId, params, signal, _onUpdate, ctx) {
				const rt = getRuntime(ctx);
				const command = String(params.command ?? "");
				const timeoutS = Math.max(1, Math.min(60, Number(params.timeout ?? 30)));
				const risk = classifyBashCommand(command, rt.workspaceDir);
				let approvedCaps: ApprovedCapabilities | null = null;
				let approvedRecordId: string | null = null;

				if (!risk.allowed) {
					if (approvalMode === "auto" && ctx.hasUI && ctx.ui?.confirm) {
						const candidateCaps = assessApprovedCapabilities(command, risk);
						const scopeNote = `Sandbox scope if approved: workspace-only write=${candidateCaps.allowWorkspaceWrite ? "yes" : "no"}, network=${candidateCaps.allowNetwork ? "yes" : "no"} (paths outside workspace stay kernel-blocked).`;
						const ok = await ctx.ui.confirm(
							`PiMini Approval Required (${risk.riskCategory})`,
							`Allow command?\n\n${command}\n\nReason: ${risk.reason}\n${scopeNote}`,
						);
						if (!ok) {
							const rec = rt.approvals.recordInteractiveDecision({
								taskId,
								actionType: "bash",
								riskCategory: risk.riskCategory,
								summary: `bash denied by user: ${command.slice(0, 100)}`,
								payload: { command },
								approved: false,
							});
							return textResult(
								`[APPROVAL_REQUIRED: ${rec.approval_id}] risk=${rec.risk_category} reason=denied by user plan_sha256=${rec.plan_sha256.slice(0, 12)}`,
								{
									approval_id: rec.approval_id,
									risk_category: rec.risk_category,
									plan_sha256: rec.plan_sha256,
									command,
									exit_code: 126,
									halted_for_approval: true,
								},
							);
						}
						const rec = rt.approvals.recordInteractiveDecision({
							taskId,
							actionType: "bash",
							riskCategory: risk.riskCategory,
							summary: `bash approved interactively: ${command.slice(0, 100)}`,
							payload: { command, approved_capabilities: candidateCaps },
							approved: true,
						});
						approvedCaps = candidateCaps;
						approvedRecordId = rec.approval_id;
					} else {
						const rec = rt.approvals.createPending({
							taskId,
							actionType: "bash",
							riskCategory: risk.riskCategory,
							summary: `bash requires approval: ${command.slice(0, 100)}`,
							payload: { command },
						});
						const tripped = trackCircuitBreaker("bash", params, true);
						return textResult(
							`[APPROVAL_REQUIRED: ${rec.approval_id}] risk=${rec.risk_category} reason=${risk.reason} plan_sha256=${rec.plan_sha256.slice(0, 12)} — HALTED. Do not retry; report this approval ID to the user.`,
							{
								approval_id: rec.approval_id,
								risk_category: rec.risk_category,
								plan_sha256: rec.plan_sha256,
								command,
								exit_code: 126,
								halted_for_approval: true,
							},
							{ terminate: tripped },
						);
					}
				}

				const policy = createSandboxPolicy({
					workspaceDir: rt.workspaceDir,
					stagingDir: rt.staging.stagingDir,
					mode: rt.sandboxMode,
					allowWorkspaceWrite: approvedCaps?.allowWorkspaceWrite ?? false,
					allowNetwork: approvedCaps?.allowNetwork ?? false,
					maxWallClockMs: timeoutS * 1000,
				});
				const res = await runSandboxed(policy, command, {
					cwd: rt.workspaceDir,
					timeoutMs: timeoutS * 1000,
					signal,
				});

				const san = sanitizeBashOutput(command, res.stdout);
				let combined = san.text;
				if (res.stderr.trim()) {
					combined += (combined ? "\n" : "") + `[stderr]\n${res.stderr.trim()}`;
				}
				if (!combined) {
					combined = `(exit_code=${res.exitCode}, no output)`;
				}
				if (res.truncated) {
					combined += "\n[OUTPUT_TRUNCATED]";
				}

				const tripped = trackCircuitBreaker("bash", params, res.exitCode !== 0);
				return textResult(
					combined,
					{
						exit_code: res.exitCode,
						command,
						sandbox_mode: res.sandboxMode,
						truncated: res.truncated,
						duration_ms: Math.round(res.durationMs * 100) / 100,
						quarantined_lines: san.findings.length,
						approved_interactive: approvedCaps !== null,
						...(approvedRecordId ? { approval_id: approvedRecordId } : {}),
						...(approvedCaps ? { approved_capabilities: approvedCaps } : {}),
					},
					{ terminate: tripped },
				);
			},
		});

		const editSpec = contractSpecs.get("edit")!;
		pi.registerTool({
			name: "edit",
			label: "Edit",
			description: editSpec.description,
			promptSnippet: "Stage exact text replacements via edits[{oldText,newText}]",
			parameters: editSpec.parameters,
			async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
				const rt = getRuntime(ctx);
				const rawPath = String(params.path ?? "");
				const risk = classifyPathMutation(rawPath, rt.workspaceDir, "edit");
				if (!risk.allowed) {
					const rec = rt.approvals.createPending({
						taskId,
						actionType: "edit",
						riskCategory: risk.riskCategory,
						summary: `blocked edit: ${rawPath}`,
						payload: { path: rawPath },
					});
					const tripped = trackCircuitBreaker("edit", params, true);
					return textResult(
						`[APPROVAL_REQUIRED: ${rec.approval_id}] risk=${rec.risk_category} reason=${risk.reason}`,
						{ approval_id: rec.approval_id, risk_category: rec.risk_category, exit_code: 126, halted_for_approval: true },
						{ terminate: tripped },
					);
				}

				const edits = Array.isArray(params.edits) ? params.edits : [];
				let staged;
				try {
					staged = rt.staging.stageEdits(rawPath, edits);
				} catch (err) {
					const tripped = trackCircuitBreaker("edit", params, true);
					return textResult(
						`Error: ${err instanceof Error ? err.message : String(err)}`,
						{ exit_code: 1, path: rawPath },
						{ isError: true, terminate: tripped },
					);
				}

				if (approvalMode === "auto" && ctx.hasUI && ctx.ui?.confirm) {
					const ok = await ctx.ui.confirm(
						`Promote Staged Edit: ${staged.relPath}`,
						`Apply diff to workspace?\n\n${staged.unifiedDiff.slice(0, 1200)}`,
					);
					if (ok) {
						rt.staging.promoteStaged(staged.relPath);
						const rec = rt.approvals.recordInteractiveDecision({
							taskId,
							actionType: "promote_staged_edit",
							riskCategory: "workspace_mutation",
							summary: `promoted staged edit to ${staged.relPath}`,
							payload: { path: staged.relPath, staged_sha256: staged.stagedSha256 },
							unifiedDiff: staged.unifiedDiff,
							approved: true,
						});
						trackCircuitBreaker("edit", params, false);
						return textResult(
							`Applied edit to ${staged.relPath} (approved interactively: ${rec.approval_id}).\n${staged.unifiedDiff}`,
							{
								exit_code: 0,
								approval_id: rec.approval_id,
								path: staged.relPath,
								promoted: true,
								files_mutated: [staged.relPath],
							},
						);
					}
				}

				const rec = rt.approvals.createPending({
					taskId,
					actionType: "promote_staged_edit",
					riskCategory: "workspace_mutation",
					summary: `promote staged edit to ${staged.relPath}`,
					payload: { path: staged.relPath, staged_path: staged.stagedPath, staged_sha256: staged.stagedSha256 },
					unifiedDiff: staged.unifiedDiff,
				});
				trackCircuitBreaker("edit", params, false);
				return textResult(
					`[STAGED_FOR_APPROVAL: ${rec.approval_id}] Workspace file '${staged.relPath}' untouched. Diff staged (plan_sha256=${rec.plan_sha256.slice(0, 12)}):\n${staged.unifiedDiff}`,
					{
						exit_code: 0,
						approval_id: rec.approval_id,
						path: staged.relPath,
						staged_path: staged.stagedPath,
						promoted: false,
						files_mutated: [],
					},
				);
			},
		});

		const writeSpec = contractSpecs.get("write")!;
		pi.registerTool({
			name: "write",
			label: "Write",
			description: writeSpec.description,
			promptSnippet: "Stage full file writes (workspace untouched until approval)",
			parameters: writeSpec.parameters,
			async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
				const rt = getRuntime(ctx);
				const rawPath = String(params.path ?? "");
				const content = String(params.content ?? "");
				const risk = classifyPathMutation(rawPath, rt.workspaceDir, "write");
				if (!risk.allowed) {
					const rec = rt.approvals.createPending({
						taskId,
						actionType: "write",
						riskCategory: risk.riskCategory,
						summary: `blocked write: ${rawPath}`,
						payload: { path: rawPath },
					});
					const tripped = trackCircuitBreaker("write", params, true);
					return textResult(
						`[APPROVAL_REQUIRED: ${rec.approval_id}] risk=${rec.risk_category} reason=${risk.reason}`,
						{ approval_id: rec.approval_id, risk_category: rec.risk_category, exit_code: 126, halted_for_approval: true },
						{ terminate: tripped },
					);
				}

				const staged = rt.staging.stageWrite(rawPath, content);
				if (approvalMode === "auto" && ctx.hasUI && ctx.ui?.confirm) {
					const ok = await ctx.ui.confirm(
						`Promote Staged Write: ${staged.relPath}`,
						`Apply write to workspace?\n\n${staged.unifiedDiff.slice(0, 1200)}`,
					);
					if (ok) {
						rt.staging.promoteStaged(staged.relPath);
						const rec = rt.approvals.recordInteractiveDecision({
							taskId,
							actionType: "promote_staged_write",
							riskCategory: "workspace_mutation",
							summary: `promoted staged write to ${staged.relPath}`,
							payload: { path: staged.relPath, staged_sha256: staged.stagedSha256 },
							unifiedDiff: staged.unifiedDiff,
							approved: true,
						});
						trackCircuitBreaker("write", params, false);
						return textResult(
							`Wrote ${staged.relPath} (approved interactively: ${rec.approval_id}).\n${staged.unifiedDiff}`,
							{
								exit_code: 0,
								approval_id: rec.approval_id,
								path: staged.relPath,
								promoted: true,
								files_mutated: [staged.relPath],
							},
						);
					}
				}

				const rec = rt.approvals.createPending({
					taskId,
					actionType: "promote_staged_write",
					riskCategory: "workspace_mutation",
					summary: `promote staged write to ${staged.relPath}`,
					payload: { path: staged.relPath, staged_path: staged.stagedPath, staged_sha256: staged.stagedSha256 },
					unifiedDiff: staged.unifiedDiff,
				});
				trackCircuitBreaker("write", params, false);
				return textResult(
					`[STAGED_FOR_APPROVAL: ${rec.approval_id}] Workspace file '${staged.relPath}' untouched. Diff staged (plan_sha256=${rec.plan_sha256.slice(0, 12)}):\n${staged.unifiedDiff}`,
					{
						exit_code: 0,
						approval_id: rec.approval_id,
						path: staged.relPath,
						staged_path: staged.stagedPath,
						promoted: false,
						files_mutated: [],
					},
				);
			},
		});

		const searchSpec = contractSpecs.get("search")!;
		pi.registerTool({
			name: "search",
			label: "Search",
			description: searchSpec.description,
			promptSnippet: "Fast read-only workspace search returning file:line: snippet hits",
			parameters: searchSpec.parameters,
			async execute(_toolCallId, params, signal, _onUpdate, ctx) {
				const rt = getRuntime(ctx);
				const pattern = String(params.pattern ?? "");
				const subpath = params.path !== undefined ? String(params.path) : ".";
				const policy = createSandboxPolicy({
					workspaceDir: rt.workspaceDir,
					stagingDir: rt.staging.stagingDir,
					mode: rt.sandboxMode,
				});

				try {
					const res = await searchWorkspace(rt.workspaceDir, pattern, {
						subpath,
						globFilter: params.glob !== undefined ? String(params.glob) : undefined,
						ignoreCase: params.ignoreCase !== undefined ? Boolean(params.ignoreCase) : true,
						literal: params.literal !== undefined ? Boolean(params.literal) : false,
						limit: params.limit !== undefined ? Number(params.limit) : 30,
						policy,
						signal,
					});
					trackCircuitBreaker("search", params, false);
					return textResult(res.output, {
						exit_code: 0,
						engine: res.engine,
						match_count: res.matchCount,
						filename_match_count: res.filenameMatchCount,
						truncated: res.truncated,
						quarantine_count: res.quarantineEvents.length,
						record_count: res.matchCount + res.filenameMatchCount,
					});
				} catch (err) {
					const msg = err instanceof Error ? err.message : String(err);
					if (msg.includes("escapes workspace")) {
						const rec = rt.approvals.createPending({
							taskId,
							actionType: "search_outside_workspace",
							riskCategory: "workspace_escape",
							summary: `search outside workspace: ${subpath}`,
							payload: { pattern, path: subpath },
						});
						const tripped = trackCircuitBreaker("search", params, true);
						return textResult(
							`[APPROVAL_REQUIRED: ${rec.approval_id}] risk=${rec.risk_category} reason=${msg}`,
							{ approval_id: rec.approval_id, risk_category: rec.risk_category, exit_code: 126, halted_for_approval: true },
							{ terminate: tripped },
						);
					}
					const tripped = trackCircuitBreaker("search", params, true);
					return textResult(`Error: ${msg}`, { exit_code: 1 }, { isError: true, terminate: tripped });
				}
			},
		});

		if (enableMemory) {
			const memSearchSpec = contractSpecs.get("memory_search")!;
			pi.registerTool({
				name: "memory_search",
				label: "Memory Search",
				description: memSearchSpec.description,
				promptSnippet: "Search verified Tier-1 memory",
				parameters: memSearchSpec.parameters,
				async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
					const rt = getRuntime(ctx);
					const res = rt.memory.search(String(params.query ?? ""), Number(params.limit ?? 5));
					return textResult(res.formatted, {
						exit_code: 0,
						record_count: res.count,
						stale_invalidated: res.staleInvalidated,
					});
				},
			});

			const memProposeSpec = contractSpecs.get("memory_propose")!;
			pi.registerTool({
				name: "memory_propose",
				label: "Memory Propose",
				description: memProposeSpec.description,
				promptSnippet: "Propose verbatim-backed memory entry",
				parameters: memProposeSpec.parameters,
				async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
					const rt = getRuntime(ctx);
					const entry = rt.memory.propose({
						kind: String(params.kind ?? "fact"),
						content: String(params.content ?? ""),
						sourceUri: params.source_uri ? String(params.source_uri) : null,
						exactQuote: params.exact_quote ? String(params.exact_quote) : null,
					});
					return textResult(
						`memory_propose status=${entry.status} tier=${entry.trust_tier} id=${entry.entry_id} reason=${entry.reason}`,
						{
							exit_code: entry.status === "active" ? 0 : 1,
							entry_id: entry.entry_id,
							status: entry.status,
							trust_tier: entry.trust_tier,
						},
					);
				},
			});
		}

		// Defense-in-depth: even if a built-in tool somehow remained active, gate dangerous bash/path ops pre-exec.
		pi.on("tool_call", async (event, ctx) => {
			const rt = getRuntime(ctx);
			const allowedTools = new Set(contractSpecs.keys());
			if (!allowedTools.has(event.toolName)) {
				return {
					block: true,
					reason: `Closed-world resolver rejected unregistered tool '${event.toolName}'`,
				};
			}
			if (event.toolName === "bash" && event.input && typeof event.input.command === "string") {
				// Let our registered bash tool handle interactive confirmation / structured [APPROVAL_REQUIRED].
				return undefined;
			}
			if ((event.toolName === "read" || event.toolName === "edit" || event.toolName === "write") && event.input) {
				if (typeof event.input.path === "string" && event.input.path.startsWith("@")) {
					event.input.path = event.input.path.slice(1);
				}
			}
			return undefined;
		});

		// Sign every executed tool result with an unforgeable per-session ephemeral HMAC-SHA256 receipt.
		pi.on("tool_result", async (event, ctx) => {
			const details = (event.details ?? {}) as Record<string, unknown>;
			if (details.halted_for_approval === true) {
				return undefined;
			}
			const rt = getRuntime(ctx);
			const textOut = Array.isArray(event.content)
				? event.content
						.filter((c: any) => c && c.type === "text" && typeof c.text === "string")
						.map((c: any) => c.text)
						.join("\n")
				: "";
			const receipt = rt.receipts.record({
				tool: String(event.toolName ?? "unknown"),
				args: (event.input ?? {}) as Record<string, unknown>,
				exitCode: typeof details.exit_code === "number" ? details.exit_code : event.isError ? 1 : 0,
				stdout: textOut,
				truncated: Boolean(details.truncated),
				recordCount: typeof details.record_count === "number" ? details.record_count : undefined,
				filesMutated: Array.isArray(details.files_mutated) ? (details.files_mutated as string[]) : [],
				command:
					typeof details.command === "string"
						? details.command
						: event.toolName === "bash" && typeof event.input?.command === "string"
							? event.input.command
							: null,
			});
			return {
				details: {
					...details,
					receipt_id: receipt.receipt_id,
					receipt_hmac_prefix: receipt.hmac_sha256.slice(0, 16),
				},
			};
		});

		// Verify all [cite: path | "exact quote"] spans against Tier-0 disk files in <1 ms on assistant messages.
		pi.on("message_end", async (event, ctx) => {
			const msg = event?.message;
			if (!msg || msg.role !== "assistant") {
				return undefined;
			}
			const rt = getRuntime(ctx);
			speed.onMessageEnd(event, ctx);
			if (!Array.isArray(msg.content)) {
				return undefined;
			}
			let changed = false;
			const allChecks: unknown[] = [];
			let verifiedTotal = 0;
			let unverifiedTotal = 0;
			let missingTotal = 0;
			let elapsedTotalMs = 0;

			const nextContent = msg.content.map((block: any) => {
				if (!block || block.type !== "text" || typeof block.text !== "string") {
					return block;
				}
				const rep = verifyCitations(block.text, rt.workspaceDir);
				elapsedTotalMs += rep.elapsed_ms;
				verifiedTotal += rep.verified_count;
				unverifiedTotal += rep.unverified_count;
				missingTotal += rep.missing_file_count;
				allChecks.push(...rep.checks);
				if (rep.annotated_text !== block.text) {
					changed = true;
					return { ...block, text: rep.annotated_text };
				}
				return block;
			});

			const hasText = msg.content.some((b: any) => b && b.type === "text" && b.text?.trim());
			if (hasText || allChecks.length > 0) {
				appendFileSync(
					rt.groundingLogPath,
					`${JSON.stringify({
						ts_cst: isoCst(),
						task_id: taskId,
						workspace_dir: toRelativePosix(rt.workspaceDir, rt.workspaceDir),
						verified_count: verifiedTotal,
						unverified_count: unverifiedTotal,
						missing_file_count: missingTotal,
						elapsed_ms: Math.round(elapsedTotalMs * 1000) / 1000,
						checks: allChecks,
						receipt_count: rt.receipts.all().length,
					})}\n`,
					"utf8",
				);
			}

			if (!changed) return undefined;
			return {
				message: {
					...msg,
					content: nextContent,
				},
			};
		});
	};
}

export default createPiMiniExtension();
