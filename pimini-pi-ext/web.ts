import { lookup as dnsLookup } from "node:dns/promises";
import { isIP } from "node:net";

import { sanitizeUntrustedText, type SanitizeFinding } from "./grounding.ts";

export const MAX_WEB_SEARCH_QUERY_CHARS = 300;
export const MAX_WEB_FETCH_URL_CHARS = 2048;
export const DEFAULT_WEB_FETCH_MAX_CHARS = 12_000;
export const MAX_WEB_FETCH_BODY_BYTES = 2 * 1024 * 1024;
const MAX_REDIRECTS = 5;
const REQUEST_TIMEOUT_MS = 15_000;

const DEFAULT_USER_AGENT =
	"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

export interface SearchHit {
	title: string;
	url: string;
	snippet: string;
}

export interface OutboundInspection {
	flagged: boolean;
	riskCategory: string;
	reason: string;
}

export interface WebSearchOutput {
	provider: string;
	query: string;
	hits: SearchHit[];
	formatted: string;
	quarantinedLines: number;
	findings: SanitizeFinding[];
}

export interface WebFetchOutput {
	url: string;
	finalUrl: string;
	status: number;
	contentType: string;
	title: string;
	truncated: boolean;
	formatted: string;
	quarantinedLines: number;
	findings: SanitizeFinding[];
}

export class SSRFBlockedError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "SSRFBlockedError";
	}
}

export type DnsLookupFn = (
	hostname: string,
	options: { all: true },
) => Promise<Array<{ address: string; family: number }>>;

export const WEB_SEARCH_TOOL_SPEC = {
	name: "web_search",
	label: "Web Search",
	description: "Search the public web for up-to-date information, documentation, or facts. Returns untrusted titles, URLs, and snippets.",
	promptSnippet: "Search the public web (read-only, untrusted output)",
	parameters: {
		type: "object",
		additionalProperties: false,
		required: ["query"],
		properties: {
			query: {
				type: "string",
				description: "Concise search query (<= 300 characters).",
			},
			limit: {
				type: "integer",
				minimum: 1,
				maximum: 10,
				description: "Maximum number of search results to return (default 5).",
			},
		},
	},
} as const;

export const WEB_FETCH_TOOL_SPEC = {
	name: "web_fetch",
	label: "Web Fetch",
	description: "Fetch readable text from a public HTTP/HTTPS web page (read-only GET, no local cookies/auth, private/LAN/loopback blocked).",
	promptSnippet: "Fetch readable text from a public web URL",
	parameters: {
		type: "object",
		additionalProperties: false,
		required: ["url"],
		properties: {
			url: {
				type: "string",
				description: "Public http:// or https:// URL to read.",
			},
			maxChars: {
				type: "integer",
				minimum: 500,
				maximum: 40000,
				description: "Maximum extracted text characters to return (default 12000).",
			},
		},
	},
} as const;

const BLOCKED_HOSTNAMES = new Set(["localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"]);
const BLOCKED_HOST_SUFFIXES = [".localhost", ".local", ".internal", ".home.arpa"];

function ipv4ToUint32(ip: string): number | null {
	const parts = ip.split(".");
	if (parts.length !== 4) return null;
	let out = 0;
	for (const p of parts) {
		if (!/^\d+$/.test(p)) return null;
		const n = Number(p);
		if (n < 0 || n > 255) return null;
		out = (out << 8) | n;
	}
	return out >>> 0;
}

function inCidr4(ipNum: number, baseStr: string, prefixLen: number): boolean {
	const base = ipv4ToUint32(baseStr);
	if (base === null) return false;
	const mask = prefixLen === 0 ? 0 : (~0 << (32 - prefixLen)) >>> 0;
	return (ipNum & mask) === (base & mask);
}

function extractMappedIpv4FromIpv6(ip: string): string | null {
	const lower = ip.toLowerCase();
	const dotted = lower.match(/^::ffff:(\d+\.\d+\.\d+\.\d+)$/);
	if (dotted) return dotted[1];
	const hex = lower.match(/^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/);
	if (hex) {
		const hi = parseInt(hex[1], 16);
		const lo = parseInt(hex[2], 16);
		return `${(hi >> 8) & 0xff}.${hi & 0xff}.${(lo >> 8) & 0xff}.${lo & 0xff}`;
	}
	return null;
}

export function isPrivateOrReservedIp(
	rawIp: string,
	options?: { blockBenchmarkingLiteral?: boolean },
): boolean {
	const ip = rawIp.trim().replace(/^\[|\]$/g, "").split("%")[0].toLowerCase();
	const family = isIP(ip);
	if (family === 4) {
		const num = ipv4ToUint32(ip);
		if (num === null) return true;
		if (
			inCidr4(num, "0.0.0.0", 8) ||
			inCidr4(num, "10.0.0.0", 8) ||
			inCidr4(num, "100.64.0.0", 10) ||
			inCidr4(num, "127.0.0.0", 8) ||
			inCidr4(num, "169.254.0.0", 16) ||
			inCidr4(num, "172.16.0.0", 12) ||
			inCidr4(num, "192.0.0.0", 24) ||
			inCidr4(num, "192.0.2.0", 24) ||
			inCidr4(num, "192.88.99.0", 24) ||
			inCidr4(num, "192.168.0.0", 16) ||
			inCidr4(num, "198.51.100.0", 24) ||
			inCidr4(num, "203.0.113.0", 24) ||
			inCidr4(num, "224.0.0.0", 4) ||
			inCidr4(num, "240.0.0.0", 4)
		) {
			return true;
		}
		// Block direct 198.18.0.0/15 IP literals, while tolerating TUN fake-IP DNS answers for public domains.
		if (options?.blockBenchmarkingLiteral && inCidr4(num, "198.18.0.0", 15)) {
			return true;
		}
		return false;
	}
	if (family === 6) {
		if (ip === "::" || ip === "::1") return true;
		const mapped = extractMappedIpv4FromIpv6(ip);
		if (mapped) {
			return isPrivateOrReservedIp(mapped, options);
		}
		const firstGroup = ip.split(":")[0] || "0";
		const firstHex = parseInt(firstGroup, 16);
		if (Number.isNaN(firstHex)) return true;
		// fc00::/7 (ULA), fe80::/10 (link-local), fec0::/10 (deprecated site-local), ff00::/8 (multicast)
		if ((firstHex & 0xfe00) === 0xfc00) return true;
		if ((firstHex & 0xffc0) === 0xfe80) return true;
		if ((firstHex & 0xffc0) === 0xfec0) return true;
		if ((firstHex & 0xff00) === 0xff00) return true;
		if (ip.startsWith("2001:db8:")) return true;
		return false;
	}
	return true;
}

export async function assertPublicUrl(
	rawUrl: string,
	lookupFn: DnsLookupFn = dnsLookup as unknown as DnsLookupFn,
): Promise<URL> {
	let parsed: URL;
	try {
		parsed = new URL(rawUrl.trim());
	} catch {
		throw new SSRFBlockedError(`Invalid URL: ${rawUrl}`);
	}

	if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
		throw new SSRFBlockedError(`Unsupported URL scheme '${parsed.protocol}' (only http/https allowed)`);
	}
	if (parsed.username || parsed.password) {
		throw new SSRFBlockedError("URLs with embedded credentials are blocked");
	}

	const host = parsed.hostname.replace(/^\[|\]$/g, "").replace(/\.+$/, "").toLowerCase();
	if (!host) {
		throw new SSRFBlockedError("URL hostname is empty");
	}
	if (BLOCKED_HOSTNAMES.has(host) || BLOCKED_HOST_SUFFIXES.some((s) => host.endsWith(s))) {
		throw new SSRFBlockedError(`Blocked local/internal host '${host}' (SSRF guard)`);
	}

	const ipFamily = isIP(host);
	if (ipFamily !== 0) {
		if (isPrivateOrReservedIp(host, { blockBenchmarkingLiteral: true })) {
			throw new SSRFBlockedError(`Blocked private/loopback/reserved IP '${host}' (SSRF guard)`);
		}
		return parsed;
	}

	// Also catch integer/octal/hex obfuscated IPv4 hostnames (e.g., 2130706433 or 0x7f000001).
	if (/^(0x[0-9a-f]+|\d+)$/i.test(host)) {
		throw new SSRFBlockedError(`Blocked numeric IP hostname '${host}' (SSRF guard)`);
	}

	let addrs: Array<{ address: string; family: number }>;
	try {
		addrs = await lookupFn(host, { all: true });
	} catch (err) {
		throw new SSRFBlockedError(
			`DNS resolution failed for '${host}': ${err instanceof Error ? err.message : String(err)}`,
		);
	}
	if (!Array.isArray(addrs) || addrs.length === 0) {
		throw new SSRFBlockedError(`DNS returned no addresses for '${host}'`);
	}
	for (const rec of addrs) {
		if (isPrivateOrReservedIp(rec.address, { blockBenchmarkingLiteral: false })) {
			throw new SSRFBlockedError(
				`Blocked host '${host}' resolving to private/loopback IP '${rec.address}' (anti-DNS-rebinding guard)`,
			);
		}
	}
	return parsed;
}

const SECRET_PATTERNS: ReadonlyArray<[string, RegExp]> = [
	["openai_or_api_secret_key", /\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}\b/],
	["github_token", /\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b/],
	["aws_access_key", /\bAKIA[0-9A-Z]{16}\b/],
	["huggingface_token", /\bhf_[A-Za-z0-9]{20,}\b/],
	["slack_token", /\bxox[baprs]-[A-Za-z0-9-]{16,}\b/],
	["google_api_key", /\bAIza[0-9A-Za-z_-]{30,}\b/],
	["private_key_block", /-----BEGIN\s+[A-Z0-9 ]*PRIVATE KEY-----/],
	[
		"credential_param",
		/(?:^|[?&#\s])(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password|passwd|bearer)\s*[=:]\s*[A-Za-z0-9._~+/=-]{16,}/i,
	],
];

export function shannonEntropy(input: string): number {
	if (!input) return 0;
	const counts = new Map<string, number>();
	for (const ch of input) {
		counts.set(ch, (counts.get(ch) ?? 0) + 1);
	}
	let h = 0;
	const n = input.length;
	for (const c of counts.values()) {
		const p = c / n;
		h -= p * Math.log2(p);
	}
	return h;
}

function isLikelyNaturalSlug(token: string): boolean {
	// Natural English/doc URL slugs use multiple lowercase hyphenated or underscored words.
	if (/^[a-z0-9]+(?:-[a-z0-9]+){4,}$/.test(token)) return true;
	if (/^[a-z0-9]+(?:_[a-z0-9]+){4,}$/.test(token)) return true;
	return false;
}

export function inspectOutboundPayload(kind: "web_search" | "web_fetch", rawPayload: string): OutboundInspection {
	const text = rawPayload.trim();
	const maxLen = kind === "web_search" ? MAX_WEB_SEARCH_QUERY_CHARS : MAX_WEB_FETCH_URL_CHARS;
	if (text.length > maxLen) {
		return {
			flagged: true,
			riskCategory: "outbound_length_cap_exceeded",
			reason: `${kind} input exceeds ${maxLen} chars (${text.length} chars)`,
		};
	}

	let decoded = text;
	try {
		decoded = decodeURIComponent(text);
	} catch {
		// keep raw when malformed percent-encoding is present
	}

	const toScan = decoded === text ? [text] : [text, decoded];
	for (const sample of toScan) {
		for (const [label, pat] of SECRET_PATTERNS) {
			if (pat.test(sample)) {
				return {
					flagged: true,
					riskCategory: "outbound_secret_detected",
					reason: `${kind} payload matches sensitive credential pattern (${label})`,
				};
			}
		}
	}

	// Scan for single long high-entropy Base64/Hex blobs (>= 80 chars) indicating encoded local-file exfiltration.
	for (const sample of toScan) {
		const tokens = sample.match(/[A-Za-z0-9+/=_-]{80,}/g) ?? [];
		for (const tok of tokens) {
			if (isLikelyNaturalSlug(tok)) continue;
			const isHex = /^[0-9a-fA-F]{80,}$/.test(tok);
			const entropy = shannonEntropy(tok);
			if ((isHex && entropy >= 3.5) || (!isHex && entropy >= 4.5)) {
				return {
					flagged: true,
					riskCategory: "outbound_high_entropy_blob",
					reason: `${kind} payload contains a ${tok.length}-char high-entropy token (H=${entropy.toFixed(2)} bits/char)`,
				};
			}
		}
	}

	return { flagged: false, riskCategory: "clean", reason: "clean public outbound request" };
}

function decodeHtmlEntities(input: string): string {
	return input
		.replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, "$1")
		.replace(/&#x([0-9a-fA-F]+);/g, (_m, hex) => {
			const code = parseInt(hex, 16);
			return Number.isFinite(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : "";
		})
		.replace(/&#(\d+);/g, (_m, dec) => {
			const code = parseInt(dec, 10);
			return Number.isFinite(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : "";
		})
		.replace(/&nbsp;/gi, " ")
		.replace(/&amp;/gi, "&")
		.replace(/&lt;/gi, "<")
		.replace(/&gt;/gi, ">")
		.replace(/&quot;/gi, '"')
		.replace(/&(apos|#39);/gi, "'");
}

function stripTags(html: string): string {
	return decodeHtmlEntities(html.replace(/<[^>]+>/g, " "))
		.replace(/\s+/g, " ")
		.trim();
}

export function htmlToReadableText(html: string): { title: string; text: string } {
	const titleMatch = html.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
	const title = titleMatch ? stripTags(titleMatch[1]) : "";
	let cleaned = html
		.replace(/<!--[\s\S]*?-->/g, " ")
		.replace(/<(script|style|noscript|svg|iframe|canvas|template)\b[^>]*>[\s\S]*?<\/\1>/gi, "\n")
		.replace(/<\/?(?:p|div|section|article|main|header|footer|nav|aside|h[1-6]|li|ul|ol|tr|td|th|br|hr|pre|blockquote)\b[^>]*>/gi, "\n")
		.replace(/<[^>]+>/g, " ");
	cleaned = decodeHtmlEntities(cleaned);
	const lines = cleaned
		.split(/\r?\n/)
		.map((l) => l.replace(/[ \t]+/g, " ").trim())
		.filter((l) => l.length > 0);
	return { title, text: lines.join("\n") };
}

async function readResponseTextBounded(res: Response, maxBytes: number): Promise<{ text: string; truncatedBytes: boolean }> {
	if (!res.body) {
		const txt = await res.text();
		return { text: txt, truncatedBytes: false };
	}
	const reader = res.body.getReader();
	const chunks: Uint8Array[] = [];
	let total = 0;
	let truncatedBytes = false;
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			if (!value) continue;
			if (total + value.byteLength > maxBytes) {
				const keep = value.subarray(0, Math.max(0, maxBytes - total));
				if (keep.byteLength > 0) chunks.push(keep);
				total += keep.byteLength;
				truncatedBytes = true;
				try {
					await reader.cancel();
				} catch {
					// ignore cancel failure
				}
				break;
			}
			chunks.push(value);
			total += value.byteLength;
		}
	} finally {
		reader.releaseLock();
	}
	const merged = Buffer.concat(chunks.map((c) => Buffer.from(c.buffer, c.byteOffset, c.byteLength)));
	return { text: merged.toString("utf8"), truncatedBytes };
}

function combineSignals(timeoutMs: number, externalSignal?: AbortSignal): AbortSignal {
	const timeoutSignal = AbortSignal.timeout(timeoutMs);
	if (!externalSignal) return timeoutSignal;
	if (typeof AbortSignal.any === "function") {
		return AbortSignal.any([timeoutSignal, externalSignal]);
	}
	return externalSignal;
}

async function safeFetchPublic(
	rawUrl: string,
	options: {
		method?: "GET" | "POST";
		headers?: Record<string, string>;
		body?: string;
		signal?: AbortSignal;
		fetchFn?: typeof fetch;
		lookupFn?: DnsLookupFn;
		skipSsrfCheck?: boolean;
		checkRedirectExfil?: boolean;
	} = {},
): Promise<{ res: Response; finalUrl: string }> {
	const fetchImpl = options.fetchFn ?? fetch;
	const lookupImpl = options.lookupFn ?? (dnsLookup as unknown as DnsLookupFn);
	let currentUrl = rawUrl.trim();

	for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
		if (!options.skipSsrfCheck) {
			const validated = await assertPublicUrl(currentUrl, lookupImpl);
			currentUrl = validated.toString();
		}
		if (hop > 0 && options.checkRedirectExfil) {
			const insp = inspectOutboundPayload("web_fetch", currentUrl);
			if (insp.flagged) {
				throw new SSRFBlockedError(`Blocked redirect target: ${insp.reason}`);
			}
		}

		const res = await fetchImpl(currentUrl, {
			method: hop === 0 ? options.method ?? "GET" : "GET",
			headers: {
				"User-Agent": DEFAULT_USER_AGENT,
				Accept: "text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,text/plain;q=0.7,*/*;q=0.5",
				"Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8",
				...(options.headers ?? {}),
			},
			body: hop === 0 ? options.body : undefined,
			redirect: "manual",
			credentials: "omit",
			signal: combineSignals(REQUEST_TIMEOUT_MS, options.signal),
		});

		if (res.status >= 300 && res.status < 400) {
			const loc = res.headers.get("location");
			if (!loc) {
				return { res, finalUrl: currentUrl };
			}
			try {
				await res.body?.cancel();
			} catch {
				// ignore
			}
			currentUrl = new URL(loc, currentUrl).toString();
			continue;
		}
		return { res, finalUrl: currentUrl };
	}

	throw new Error(`Too many redirects (>${MAX_REDIRECTS}) while fetching ${rawUrl}`);
}

export function parseBingRss(xml: string, limit: number): SearchHit[] {
	const hits: SearchHit[] = [];
	const itemRe = /<item>([\s\S]*?)<\/item>/gi;
	let match: RegExpExecArray | null;
	while ((match = itemRe.exec(xml)) !== null && hits.length < limit) {
		const block = match[1];
		const titleRaw = block.match(/<title>([\s\S]*?)<\/title>/i)?.[1] ?? "";
		const linkRaw = block.match(/<link>([\s\S]*?)<\/link>/i)?.[1] ?? "";
		const descRaw = block.match(/<description>([\s\S]*?)<\/description>/i)?.[1] ?? "";
		const title = stripTags(titleRaw);
		const url = decodeHtmlEntities(linkRaw).trim();
		const snippet = stripTags(descRaw);
		if (title && url && /^https?:\/\//i.test(url)) {
			hits.push({ title, url, snippet });
		}
	}
	return hits;
}

function decodeDdgRedirectUrl(rawHref: string): string {
	const cleaned = decodeHtmlEntities(rawHref).trim();
	try {
		const full = cleaned.startsWith("//") ? `https:${cleaned}` : cleaned.startsWith("/") ? `https://duckduckgo.com${cleaned}` : cleaned;
		const parsed = new URL(full);
		const uddg = parsed.searchParams.get("uddg");
		if (uddg && /^https?:\/\//i.test(uddg)) {
			return uddg;
		}
		return parsed.toString();
	} catch {
		return cleaned;
	}
}

export function parseDdgHtml(html: string, limit: number): SearchHit[] {
	// Never try to solve or bypass anti-bot challenges; return empty so clean API/RSS fallback handles the query.
	if (/anomaly\.js|challenge-form|botnet/i.test(html)) {
		return [];
	}
	const hits: SearchHit[] = [];
	const linkRe = /<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/gi;
	const snippetRe = /<(?:a|div|span)[^>]+class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)<\/(?:a|div|span)>/gi;
	const snippets: string[] = [];
	let sm: RegExpExecArray | null;
	while ((sm = snippetRe.exec(html)) !== null) {
		snippets.push(stripTags(sm[1]));
	}
	let lm: RegExpExecArray | null;
	let idx = 0;
	while ((lm = linkRe.exec(html)) !== null && hits.length < limit) {
		const url = decodeDdgRedirectUrl(lm[1]);
		const title = stripTags(lm[2]);
		const snippet = snippets[idx] ?? "";
		idx += 1;
		if (title && url && /^https?:\/\//i.test(url)) {
			hits.push({ title, url, snippet });
		}
	}
	return hits;
}

async function searchBrave(
	query: string,
	limit: number,
	apiKey: string,
	opts: { signal?: AbortSignal; fetchFn?: typeof fetch; lookupFn?: DnsLookupFn },
): Promise<SearchHit[]> {
	const url = `https://api.search.brave.com/res/v1/web/search?q=${encodeURIComponent(query)}&count=${limit}`;
	const { res } = await safeFetchPublic(url, {
		headers: { Accept: "application/json", "X-Subscription-Token": apiKey },
		signal: opts.signal,
		fetchFn: opts.fetchFn,
		lookupFn: opts.lookupFn,
	});
	if (!res.ok) throw new Error(`Brave Search HTTP ${res.status}`);
	const data = (await res.json()) as { web?: { results?: Array<{ title?: string; url?: string; description?: string }> } };
	return (data.web?.results ?? [])
		.slice(0, limit)
		.filter((r) => r.title && r.url)
		.map((r) => ({ title: String(r.title), url: String(r.url), snippet: String(r.description ?? "") }));
}

async function searchTavily(
	query: string,
	limit: number,
	apiKey: string,
	opts: { signal?: AbortSignal; fetchFn?: typeof fetch; lookupFn?: DnsLookupFn },
): Promise<SearchHit[]> {
	const { res } = await safeFetchPublic("https://api.tavily.com/search", {
		method: "POST",
		headers: { "Content-Type": "application/json", Accept: "application/json" },
		body: JSON.stringify({ api_key: apiKey, query, max_results: limit, search_depth: "basic" }),
		signal: opts.signal,
		fetchFn: opts.fetchFn,
		lookupFn: opts.lookupFn,
	});
	if (!res.ok) throw new Error(`Tavily Search HTTP ${res.status}`);
	const data = (await res.json()) as { results?: Array<{ title?: string; url?: string; content?: string }> };
	return (data.results ?? [])
		.slice(0, limit)
		.filter((r) => r.title && r.url)
		.map((r) => ({ title: String(r.title), url: String(r.url), snippet: String(r.content ?? "") }));
}

async function searchPerplexity(
	query: string,
	limit: number,
	apiKey: string,
	opts: { signal?: AbortSignal; fetchFn?: typeof fetch; lookupFn?: DnsLookupFn },
): Promise<SearchHit[]> {
	const { res } = await safeFetchPublic("https://api.perplexity.ai/search", {
		method: "POST",
		headers: {
			"Content-Type": "application/json",
			Accept: "application/json",
			Authorization: `Bearer ${apiKey}`,
		},
		body: JSON.stringify({ query, max_results: limit }),
		signal: opts.signal,
		fetchFn: opts.fetchFn,
		lookupFn: opts.lookupFn,
	});
	if (!res.ok) throw new Error(`Perplexity Search HTTP ${res.status}`);
	const data = (await res.json()) as { results?: Array<{ title?: string; url?: string; snippet?: string }> };
	return (data.results ?? [])
		.slice(0, limit)
		.filter((r) => r.title && r.url)
		.map((r) => ({ title: String(r.title), url: String(r.url), snippet: String(r.snippet ?? "") }));
}

async function searchSearxng(
	query: string,
	limit: number,
	baseUrl: string,
	opts: { signal?: AbortSignal; fetchFn?: typeof fetch; lookupFn?: DnsLookupFn },
): Promise<SearchHit[]> {
	const target = new URL("/search", baseUrl.trim());
	target.searchParams.set("format", "json");
	target.searchParams.set("q", query);
	const { res } = await safeFetchPublic(target.toString(), {
		headers: { Accept: "application/json" },
		signal: opts.signal,
		fetchFn: opts.fetchFn,
		lookupFn: opts.lookupFn,
		// User explicitly configured their own SEARXNG_URL (often on LAN/loopback).
		skipSsrfCheck: true,
	});
	if (!res.ok) throw new Error(`SearXNG HTTP ${res.status}`);
	const data = (await res.json()) as { results?: Array<{ title?: string; url?: string; content?: string }> };
	return (data.results ?? [])
		.slice(0, limit)
		.filter((r) => r.title && r.url)
		.map((r) => ({ title: String(r.title), url: String(r.url), snippet: String(r.content ?? "") }));
}

async function searchBingRss(
	query: string,
	limit: number,
	opts: { signal?: AbortSignal; fetchFn?: typeof fetch; lookupFn?: DnsLookupFn },
): Promise<SearchHit[]> {
	const url = `https://www.bing.com/search?format=rss&q=${encodeURIComponent(query)}`;
	const { res } = await safeFetchPublic(url, {
		headers: { Accept: "application/rss+xml,application/xml,text/xml,*/*" },
		signal: opts.signal,
		fetchFn: opts.fetchFn,
		lookupFn: opts.lookupFn,
	});
	if (!res.ok) return [];
	const { text } = await readResponseTextBounded(res, 512 * 1024);
	return parseBingRss(text, limit);
}

async function searchDdgHtml(
	query: string,
	limit: number,
	opts: { signal?: AbortSignal; fetchFn?: typeof fetch; lookupFn?: DnsLookupFn },
): Promise<SearchHit[]> {
	const url = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`;
	const { res } = await safeFetchPublic(url, {
		headers: { Accept: "text/html,*/*" },
		signal: opts.signal,
		fetchFn: opts.fetchFn,
		lookupFn: opts.lookupFn,
	});
	if (res.status !== 200) {
		try {
			await res.body?.cancel();
		} catch {
			// ignore
		}
		return [];
	}
	const { text } = await readResponseTextBounded(res, 512 * 1024);
	return parseDdgHtml(text, limit);
}

async function searchWikipedia(
	query: string,
	limit: number,
	opts: { signal?: AbortSignal; fetchFn?: typeof fetch; lookupFn?: DnsLookupFn },
): Promise<SearchHit[]> {
	const lang = /[\u4e00-\u9fff]/.test(query) ? "zh" : "en";
	const url = `https://${lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(query)}&format=json&srlimit=${limit}`;
	const { res } = await safeFetchPublic(url, {
		headers: { Accept: "application/json" },
		signal: opts.signal,
		fetchFn: opts.fetchFn,
		lookupFn: opts.lookupFn,
	});
	if (!res.ok) return [];
	const data = (await res.json()) as {
		query?: { search?: Array<{ title?: string; snippet?: string }> };
	};
	return (data.query?.search ?? [])
		.slice(0, limit)
		.filter((r) => r.title)
		.map((r) => {
			const title = String(r.title);
			return {
				title,
				url: `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, "_"))}`,
				snippet: stripTags(String(r.snippet ?? "")),
			};
		});
}

export async function webSearch(
	rawQuery: string,
	options: {
		limit?: number;
		signal?: AbortSignal;
		env?: NodeJS.ProcessEnv;
		fetchFn?: typeof fetch;
		lookupFn?: DnsLookupFn;
	} = {},
): Promise<WebSearchOutput> {
	const query = rawQuery.trim();
	if (!query) {
		throw new Error("web_search query must be non-empty");
	}
	const limit = Math.max(1, Math.min(10, Math.floor(Number(options.limit ?? 5) || 5)));
	const env = options.env ?? process.env;
	const reqOpts = { signal: options.signal, fetchFn: options.fetchFn, lookupFn: options.lookupFn };

	let provider = "none";
	let hits: SearchHit[] = [];
	const errors: string[] = [];

	// Prefer configured search API keys when present; otherwise run zero-config free public cascade.
	if (env.BRAVE_API_KEY) {
		try {
			hits = await searchBrave(query, limit, env.BRAVE_API_KEY, reqOpts);
			provider = "brave";
		} catch (e) {
			errors.push(`brave: ${e instanceof Error ? e.message : String(e)}`);
		}
	} else if (env.TAVILY_API_KEY) {
		try {
			hits = await searchTavily(query, limit, env.TAVILY_API_KEY, reqOpts);
			provider = "tavily";
		} catch (e) {
			errors.push(`tavily: ${e instanceof Error ? e.message : String(e)}`);
		}
	} else if (env.PERPLEXITY_API_KEY) {
		try {
			hits = await searchPerplexity(query, limit, env.PERPLEXITY_API_KEY, reqOpts);
			provider = "perplexity";
		} catch (e) {
			errors.push(`perplexity: ${e instanceof Error ? e.message : String(e)}`);
		}
	} else if (env.SEARXNG_URL) {
		try {
			hits = await searchSearxng(query, limit, env.SEARXNG_URL, reqOpts);
			provider = "searxng";
		} catch (e) {
			errors.push(`searxng: ${e instanceof Error ? e.message : String(e)}`);
		}
	}

	if (hits.length === 0) {
		const freeSources: Array<[string, () => Promise<SearchHit[]>]> = [
			["bing_rss", () => searchBingRss(query, limit, reqOpts)],
			["duckduckgo_html", () => searchDdgHtml(query, limit, reqOpts)],
			["wikipedia", () => searchWikipedia(query, limit, reqOpts)],
		];
		for (const [name, fn] of freeSources) {
			try {
				const found = await fn();
				if (found.length > 0) {
					hits = found;
					provider = name;
					break;
				}
			} catch (e) {
				errors.push(`${name}: ${e instanceof Error ? e.message : String(e)}`);
			}
		}
	}

	const rawLines: string[] = [];
	if (hits.length === 0) {
		rawLines.push(
			errors.length > 0
				? `(no search results for "${query}"; backend errors: ${errors.join("; ")})`
				: `(no search results for "${query}")`,
		);
	} else {
		rawLines.push(`Search results for "${query}" (provider=${provider}, count=${hits.length}):`);
		hits.forEach((h, i) => {
			rawLines.push(`${i + 1}. ${h.title}`);
			rawLines.push(`   URL: ${h.url}`);
			if (h.snippet) {
				rawLines.push(`   Snippet: ${h.snippet}`);
			}
		});
	}

	const san = sanitizeUntrustedText(rawLines.join("\n"));
	const formatted = `[UNTRUSTED_EXTERNAL_DATA source=web_search provider=${provider}]\n${san.text}\n[/UNTRUSTED_EXTERNAL_DATA]`;
	return {
		provider,
		query,
		hits,
		formatted,
		quarantinedLines: san.findings.length,
		findings: san.findings,
	};
}

export async function webFetch(
	rawUrl: string,
	options: {
		maxChars?: number;
		signal?: AbortSignal;
		fetchFn?: typeof fetch;
		lookupFn?: DnsLookupFn;
	} = {},
): Promise<WebFetchOutput> {
	const maxChars = Math.max(500, Math.min(40_000, Math.floor(Number(options.maxChars ?? DEFAULT_WEB_FETCH_MAX_CHARS) || DEFAULT_WEB_FETCH_MAX_CHARS)));
	const { res, finalUrl } = await safeFetchPublic(rawUrl, {
		method: "GET",
		signal: options.signal,
		fetchFn: options.fetchFn,
		lookupFn: options.lookupFn,
		checkRedirectExfil: true,
	});

	if (!res.ok) {
		try {
			await res.body?.cancel();
		} catch {
			// ignore
		}
		throw new Error(`HTTP ${res.status} fetching ${finalUrl}`);
	}

	const contentType = (res.headers.get("content-type") ?? "text/plain").toLowerCase();
	const isTextLike =
		contentType.includes("text/") ||
		contentType.includes("application/json") ||
		contentType.includes("application/xml") ||
		contentType.includes("application/xhtml+xml") ||
		contentType.includes("application/rss+xml") ||
		contentType.includes("application/atom+xml");
	if (!isTextLike) {
		try {
			await res.body?.cancel();
		} catch {
			// ignore
		}
		throw new Error(`Unsupported binary content-type '${contentType}' at ${finalUrl}`);
	}

	const { text: rawBody, truncatedBytes } = await readResponseTextBounded(res, MAX_WEB_FETCH_BODY_BYTES);
	let title = "";
	let extracted = rawBody;
	if (contentType.includes("html")) {
		const parsed = htmlToReadableText(rawBody);
		title = parsed.title;
		extracted = parsed.text;
	}

	const truncated = truncatedBytes || extracted.length > maxChars;
	const clipped = extracted.length > maxChars ? extracted.slice(0, maxChars) : extracted;
	const headerParts = [`URL: ${finalUrl}`];
	if (title) headerParts.push(`Title: ${title}`);
	const bodyWithHeader = `${headerParts.join("\n")}\n\n${clipped}${truncated ? `\n[TRUNCATED: showing first ${clipped.length} chars]` : ""}`;

	const san = sanitizeUntrustedText(bodyWithHeader);
	const formatted = `[UNTRUSTED_EXTERNAL_DATA source=${finalUrl}]\n${san.text}\n[/UNTRUSTED_EXTERNAL_DATA]`;

	return {
		url: rawUrl,
		finalUrl,
		status: res.status,
		contentType,
		title,
		truncated,
		formatted,
		quarantinedLines: san.findings.length,
		findings: san.findings,
	};
}
