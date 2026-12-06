import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export interface Pi18ToolSpec {
	name: string;
	description: string;
	parameters: Record<string, unknown>;
}

export interface Pi18Contract {
	contract_version: string;
	protocol_mode: string;
	upstream: {
		repo: string;
		package: string;
		version: string;
		commit: string;
		license: string;
	};
	system_prompt_sections: {
		preamble: string;
		tool_snippets: Record<string, string>;
		rules: string[];
		cwd_label: string;
	};
	core_tools: Pi18ToolSpec[];
	memory_tools: Pi18ToolSpec[];
}

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
export const DEFAULT_CONTRACT_PATH = resolve(THIS_DIR, "..", "pimini", "core", "pi18_contract.json");

let cachedContract: Pi18Contract | null = null;
let cachedPath: string | null = null;

export function loadPi18Contract(contractPath?: string): Pi18Contract {
	const target = contractPath ?? process.env.PIMINI_CONTRACT_PATH ?? DEFAULT_CONTRACT_PATH;
	if (cachedContract && cachedPath === target) {
		return cachedContract;
	}
	const raw = readFileSync(target, "utf8");
	const parsed = JSON.parse(raw) as Pi18Contract;
	cachedContract = parsed;
	cachedPath = target;
	return parsed;
}

export function renderPi18SystemPrompt(options?: {
	enableMemory?: boolean;
	cwdLabel?: string;
	contractPath?: string;
}): string {
	const enableMemory = options?.enableMemory ?? true;
	const contract = loadPi18Contract(options?.contractPath);
	const sec = contract.system_prompt_sections;
	const snippets = sec.tool_snippets;

	const toolNames = contract.core_tools.map((t) => t.name);
	if (enableMemory) {
		for (const mt of contract.memory_tools) {
			toolNames.push(mt.name);
		}
	}

	const toolsBody = toolNames
		.filter((name) => Object.prototype.hasOwnProperty.call(snippets, name))
		.map((name) => `- ${name}: ${snippets[name]}`)
		.join("\n");
	const rulesBody = sec.rules.map((r) => `- ${r}`).join("\n");
	const cwd = (options?.cwdLabel || sec.cwd_label || "/workspace").replace(/\\/g, "/");

	return (
		`${sec.preamble}\n\n` +
		`<tools>\n${toolsBody}\n</tools>\n\n` +
		`<rules>\n${rulesBody}\n</rules>\n\n` +
		`<cwd>\n${cwd}\n</cwd>`
	);
}

export function pi18ToolSpecs(enableMemory = true, contractPath?: string): Pi18ToolSpec[] {
	const contract = loadPi18Contract(contractPath);
	const specs = [...contract.core_tools];
	if (enableMemory) {
		specs.push(...contract.memory_tools);
	}
	return specs;
}

export function isoCst(date = new Date()): string {
	// Format as Beijing time (Asia/Shanghai, UTC+8) without locale drift.
	const cstMs = date.getTime() + 8 * 60 * 60 * 1000;
	const d = new Date(cstMs);
	const pad = (n: number, w = 2) => String(n).padStart(w, "0");
	return (
		`${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}` +
		`T${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}+08:00`
	);
}
