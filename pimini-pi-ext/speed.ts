import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";

import { isoCst } from "./contract.ts";

export const SPEED_STATUS_KEY = "pimini-speed";

const WINDOW_MS = 2000;
const TICK_MS = 500;
const CJK_RE = /[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]/g;

interface Sample {
	t: number;
	tok: number;
}

interface ServerTimings {
	predictedPerSec?: number;
	promptPerSec?: number;
	promptN?: number;
	predictedN?: number;
	promptMs?: number;
	predictedMs?: number;
}

export interface SpeedUIContext {
	hasUI?: boolean;
	model?: { provider?: string; id?: string };
	getContextUsage?: () => { tokens: number | null; contextWindow: number; percent: number | null } | undefined;
	ui?: {
		setStatus?: (key: string, text: string | undefined) => void;
		theme?: {
			fg?: (color: string, text: string) => string;
		};
	};
}

export interface TurnSpeedMetrics {
	turn_index: number;
	ttft_ms: number;
	prefill_tok_s: number | null;
	decode_tok_s: number;
	server_prefill_tok_s: number | null;
	server_decode_tok_s: number | null;
	prompt_tokens: number;
	output_tokens: number;
	context_tokens: number | null;
	context_window: number | null;
	cumulative_prompt_tokens: number;
	cumulative_output_tokens: number;
	cumulative_decode_tok_s: number | null;
	status_text: string;
	ts_cst: string;
}

export interface SpeedExtensionAPI {
	on: (event: string, handler: (event: any, ctx: SpeedUIContext) => any) => void;
}

export function estimateRawTokens(text: string): number {
	if (!text) return 0;
	const cjk = text.match(CJK_RE)?.length ?? 0;
	const other = text.length - cjk;
	return cjk * 0.65 + other * 0.28;
}

export function formatCompactTokens(n: number): string {
	if (n >= 10_000) return `${(n / 1000).toFixed(1)}k`;
	if (n >= 1000) return `${(n / 1000).toFixed(2)}k`;
	return String(Math.round(n));
}

export function formatRate(n: number): string {
	return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : n.toFixed(1);
}

function paint(ctx: SpeedUIContext, color: string, text: string): string {
	return ctx.ui?.theme?.fg ? ctx.ui.theme.fg(color, text) : text;
}

export class SpeedTelemetry {
	private timer: ReturnType<typeof setInterval> | null = null;
	private activeCtx: SpeedUIContext | null = null;
	private reqStartMs = 0;
	private firstTokenMs: number | null = null;
	private rawEstTokens = 0;
	private samples: Sample[] = [];
	private serverTimings: ServerTimings = {};
	private calibByModel = new Map<string, number>();
	private currentModelKey = "default";

	private turns = 0;
	private cumulativePromptTokens = 0;
	private cumulativeOutputTokens = 0;
	private cumulativeDecodeMs = 0;
	private lastContextTokens: number | null = null;
	private lastContextWindow: number | null = null;
	readonly history: TurnSpeedMetrics[] = [];

	private readonly getLogPath: () => string | null;
	private readonly nowFn: () => number;

	constructor(options?: { getLogPath?: () => string | null; nowFn?: () => number }) {
		this.getLogPath = options?.getLogPath ?? (() => null);
		this.nowFn = options?.nowFn ?? (() => Date.now());
	}

	private stopTimer(): void {
		if (this.timer) {
			clearInterval(this.timer);
			this.timer = null;
		}
	}

	private getCalib(): number {
		return this.calibByModel.get(this.currentModelKey) ?? 1.0;
	}

	private readContextUsage(ctx: SpeedUIContext): { tokens: number | null; window: number | null } {
		try {
			const usage = ctx.getContextUsage?.();
			if (usage) {
				const tokens = typeof usage.tokens === "number" ? usage.tokens : this.lastContextTokens;
				const win = typeof usage.contextWindow === "number" && usage.contextWindow > 0 ? usage.contextWindow : this.lastContextWindow;
				return { tokens, window: win };
			}
		} catch {
			// Fall back to tracked token counts if host context usage is unavailable.
		}
		return { tokens: this.lastContextTokens, window: this.lastContextWindow };
	}

	onSessionStart(ctx: SpeedUIContext): void {
		if (!ctx.hasUI || !ctx.ui?.setStatus) return;
		ctx.ui.setStatus(SPEED_STATUS_KEY, paint(ctx, "dim", "⚡ ready"));
	}

	renderStreaming(ctx: SpeedUIContext): string | null {
		if (!ctx.hasUI || !ctx.ui?.setStatus) return null;
		const now = this.nowFn();
		const ctxUsage = this.readContextUsage(ctx);
		const ctxTag = ctxUsage.tokens !== null ? ` · ctx ${formatCompactTokens(ctxUsage.tokens)}` : "";

		if (this.firstTokenMs === null) {
			const waitSec = Math.max(0, (now - this.reqStartMs) / 1000);
			const text = paint(ctx, "dim", `⏳ prefill ${waitSec.toFixed(1)}s${ctxTag}`);
			ctx.ui.setStatus(SPEED_STATUS_KEY, text);
			return text;
		}

		const cutoff = now - WINDOW_MS;
		while (this.samples.length > 0 && this.samples[0].t < cutoff) {
			this.samples.shift();
		}

		const calib = this.getCalib();
		const estTotal = this.rawEstTokens * calib;
		const genSec = Math.max(0.05, (now - this.firstTokenMs) / 1000);

		let liveTps: number;
		if (this.samples.length > 0 && genSec >= 0.4) {
			const winTok = this.samples.reduce((sum, s) => sum + s.tok, 0) * calib;
			const spanSec = Math.max(0.25, Math.min(WINDOW_MS, now - this.firstTokenMs) / 1000);
			liveTps = winTok / spanSec;
		} else {
			liveTps = estTotal / genSec;
		}

		const ttftSec = Math.max(0, (this.firstTokenMs - this.reqStartMs) / 1000);
		const totalOut = this.cumulativeOutputTokens + estTotal;
		const totalSec = Math.max(0.05, this.cumulativeDecodeMs / 1000 + genSec);
		const avgTps = totalOut / totalSec;
		const text =
			paint(ctx, "accent", `⚡ ~${formatRate(liveTps)} tok/s`) +
			paint(ctx, "dim", ` (avg ${formatRate(avgTps)}) · TTFT ${ttftSec.toFixed(1)}s · ~${formatCompactTokens(estTotal)} out${ctxTag}`);
		ctx.ui.setStatus(SPEED_STATUS_KEY, text);
		return text;
	}

	onMessageStart(event: any, ctx: SpeedUIContext): void {
		if (event?.message?.role !== "assistant") return;
		this.stopTimer();
		this.activeCtx = ctx;
		this.reqStartMs = this.nowFn();
		this.firstTokenMs = null;
		this.rawEstTokens = 0;
		this.samples = [];
		this.serverTimings = {};
		this.currentModelKey = ctx.model ? `${ctx.model.provider ?? "local"}/${ctx.model.id ?? "model"}` : "default";

		if (ctx.hasUI && ctx.ui?.setStatus) {
			this.renderStreaming(ctx);
			this.timer = setInterval(() => {
				if (this.activeCtx) this.renderStreaming(this.activeCtx);
			}, TICK_MS);
			if (typeof this.timer.unref === "function") {
				this.timer.unref();
			}
		}
	}

	onProviderStreamEvent(event: any): void {
		const data = event?.data as Record<string, unknown> | null | undefined;
		if (!data || typeof data !== "object") return;
		const timings = data.timings as Record<string, unknown> | undefined;
		if (!timings || typeof timings !== "object") return;
		if (typeof timings.predicted_per_second === "number" && timings.predicted_per_second > 0) {
			this.serverTimings.predictedPerSec = timings.predicted_per_second;
		}
		if (typeof timings.prompt_per_second === "number" && timings.prompt_per_second > 0) {
			this.serverTimings.promptPerSec = timings.prompt_per_second;
		}
		if (typeof timings.prompt_n === "number" && timings.prompt_n >= 0) {
			this.serverTimings.promptN = timings.prompt_n;
		}
		if (typeof timings.predicted_n === "number" && timings.predicted_n >= 0) {
			this.serverTimings.predictedN = timings.predicted_n;
		}
		if (typeof timings.prompt_ms === "number" && timings.prompt_ms > 0) {
			this.serverTimings.promptMs = timings.prompt_ms;
		}
		if (typeof timings.predicted_ms === "number" && timings.predicted_ms > 0) {
			this.serverTimings.predictedMs = timings.predicted_ms;
		}
	}

	onMessageUpdate(event: any, ctx: SpeedUIContext): void {
		const ev = event?.assistantMessageEvent;
		if (!ev) return;

		let delta = "";
		if (ev.type === "text_delta" || ev.type === "thinking_delta" || ev.type === "toolcall_delta") {
			delta = typeof ev.delta === "string" ? ev.delta : "";
		}
		if (!delta) return;

		const now = this.nowFn();
		const justStarted = this.firstTokenMs === null;
		if (justStarted) {
			this.firstTokenMs = now;
		}
		const tok = estimateRawTokens(delta);
		if (tok > 0) {
			this.rawEstTokens += tok;
			this.samples.push({ t: now, tok });
		}
		if (justStarted && ctx.hasUI) {
			this.renderStreaming(ctx);
		}
	}

	onMessageEnd(event: any, ctx: SpeedUIContext): TurnSpeedMetrics | null {
		if (event?.message?.role !== "assistant") return null;
		this.stopTimer();
		this.activeCtx = null;

		const endMs = this.nowFn();
		const msg = event.message;
		const usage = (msg.usage ?? {}) as Record<string, unknown>;
		const usageInput = Number(usage.input ?? 0) || 0;
		const usageCacheRead = Number(usage.cacheRead ?? 0) || 0;
		const usageOutput = Number(usage.output ?? 0) || 0;
		const actualOut = usageOutput > 0 ? usageOutput : (this.serverTimings.predictedN ?? Math.round(this.rawEstTokens * this.getCalib()));
		const promptTokens = usageInput + usageCacheRead > 0 ? usageInput + usageCacheRead : (this.serverTimings.promptN ?? 0);

		if (actualOut >= 20 && this.rawEstTokens >= 20) {
			const ratio = actualOut / this.rawEstTokens;
			const prev = this.getCalib();
			const next = Math.min(2.0, Math.max(0.5, prev * 0.4 + ratio * 0.6));
			this.calibByModel.set(this.currentModelKey, next);
		}

		if (actualOut <= 0) {
			if (ctx.hasUI && ctx.ui?.setStatus) {
				const errTag = msg.stopReason === "error" ? "error" : "idle";
				ctx.ui.setStatus(SPEED_STATUS_KEY, paint(ctx, "dim", `⚡ ${errTag}`));
			}
			return null;
		}

		const ttftMs =
			this.firstTokenMs !== null
				? Math.max(0, this.firstTokenMs - this.reqStartMs)
				: (this.serverTimings.promptMs ?? Math.max(0, endMs - this.reqStartMs));
		const decodeMs =
			this.firstTokenMs !== null
				? Math.max(50, endMs - this.firstTokenMs)
				: (this.serverTimings.predictedMs ?? Math.max(50, endMs - this.reqStartMs));

		const clientDecodeTps = actualOut / (decodeMs / 1000);
		const clientPrefillTps = promptTokens > 0 && ttftMs >= 10 ? promptTokens / (ttftMs / 1000) : null;
		const effectiveDecodeTps = this.serverTimings.predictedPerSec ?? clientDecodeTps;
		const effectivePrefillTps = this.serverTimings.promptPerSec ?? clientPrefillTps;
		const effectiveDecodeMs =
			this.serverTimings.predictedMs ??
			(this.serverTimings.predictedPerSec && this.serverTimings.predictedPerSec > 0
				? (actualOut / this.serverTimings.predictedPerSec) * 1000
				: decodeMs);

		this.turns += 1;
		this.cumulativePromptTokens += promptTokens;
		this.cumulativeOutputTokens += actualOut;
		this.cumulativeDecodeMs += Math.max(1, effectiveDecodeMs);
		const cumDecodeTps = this.cumulativeDecodeMs > 0 ? this.cumulativeOutputTokens / (this.cumulativeDecodeMs / 1000) : effectiveDecodeTps;

		const ctxUsage = this.readContextUsage(ctx);
		const contextTokens = ctxUsage.tokens ?? (promptTokens + actualOut > 0 ? promptTokens + actualOut : null);
		const contextWindow = ctxUsage.window;
		this.lastContextTokens = contextTokens;
		this.lastContextWindow = contextWindow;

		const parts: string[] = [];
		parts.push(`TTFT ${(ttftMs / 1000).toFixed(2)}s`);
		if (effectivePrefillTps !== null) {
			parts.push(`pp ${formatRate(effectivePrefillTps)} tok/s`);
		}
		if (contextTokens !== null) {
			const ctxStr =
				contextWindow !== null
					? `ctx ${formatCompactTokens(contextTokens)}/${formatCompactTokens(contextWindow)}`
					: `ctx ${formatCompactTokens(contextTokens)}`;
			parts.push(ctxStr);
		}
		if (this.turns >= 2) {
			parts.push(`Σ ${this.turns}t ${formatCompactTokens(this.cumulativeOutputTokens)}out`);
		} else {
			parts.push(`${formatCompactTokens(actualOut)} out`);
		}

		const avgLabel = cumDecodeTps !== null ? ` (avg ${formatRate(cumDecodeTps)})` : "";
		const statusText =
			paint(ctx, "success", `✓ ${formatRate(effectiveDecodeTps)} tok/s`) +
			paint(ctx, "dim", `${avgLabel} · ${parts.join(" · ")}`);

		if (ctx.hasUI && ctx.ui?.setStatus) {
			ctx.ui.setStatus(SPEED_STATUS_KEY, statusText);
		}

		const metrics: TurnSpeedMetrics = {
			turn_index: this.turns,
			ttft_ms: Math.round(ttftMs * 10) / 10,
			prefill_tok_s: effectivePrefillTps !== null ? Math.round(effectivePrefillTps * 10) / 10 : null,
			decode_tok_s: Math.round(effectiveDecodeTps * 10) / 10,
			server_prefill_tok_s:
				this.serverTimings.promptPerSec !== undefined ? Math.round(this.serverTimings.promptPerSec * 10) / 10 : null,
			server_decode_tok_s:
				this.serverTimings.predictedPerSec !== undefined
					? Math.round(this.serverTimings.predictedPerSec * 10) / 10
					: null,
			prompt_tokens: promptTokens,
			output_tokens: actualOut,
			context_tokens: contextTokens,
			context_window: contextWindow,
			cumulative_prompt_tokens: this.cumulativePromptTokens,
			cumulative_output_tokens: this.cumulativeOutputTokens,
			cumulative_decode_tok_s: cumDecodeTps !== null ? Math.round(cumDecodeTps * 10) / 10 : null,
			status_text: statusText,
			ts_cst: isoCst(),
		};
		this.history.push(metrics);

		const logPath = this.getLogPath();
		if (logPath) {
			try {
				mkdirSync(dirname(logPath), { recursive: true });
				appendFileSync(logPath, `${JSON.stringify(metrics)}\n`, "utf8");
			} catch {
				// Never fail assistant turn completion due to telemetry logging I/O.
			}
		}
		return metrics;
	}

	cleanup(): void {
		this.stopTimer();
		this.activeCtx = null;
	}
}

export function registerSpeedTelemetry(
	pi: SpeedExtensionAPI,
	options?: { getLogPath?: () => string | null; nowFn?: () => number },
): SpeedTelemetry {
	const tracker = new SpeedTelemetry(options);
	pi.on("session_start", (_event, ctx) => {
		tracker.onSessionStart(ctx);
	});
	pi.on("message_start", (event, ctx) => {
		tracker.onMessageStart(event, ctx);
	});
	pi.on("provider_stream_event", (event) => {
		tracker.onProviderStreamEvent(event);
	});
	pi.on("message_update", (event, ctx) => {
		tracker.onMessageUpdate(event, ctx);
	});
	pi.on("message_end", (event, ctx) => {
		tracker.onMessageEnd(event, ctx);
		return undefined;
	});
	pi.on("agent_end", () => {
		tracker.cleanup();
	});
	pi.on("session_shutdown", () => {
		tracker.cleanup();
	});
	return tracker;
}
