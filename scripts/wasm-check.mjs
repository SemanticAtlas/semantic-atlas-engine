// Helpers of scripts/build-wasm.sh for a WebAssembly module:
//   node scripts/wasm-check.mjs <file.wasm> graph <prefix>   wasm-metadce graph keeping `memory` and
//                                                            the exports starting with <prefix>
//   node scripts/wasm-check.mjs <file.wasm> strip            removes every custom section, in place
//   node scripts/wasm-check.mjs <file.wasm> check <prefix>   fails if the module imports anything,
//                                                            exports anything else, or has custom sections
//   node scripts/wasm-check.mjs <file.wasm>                  prints the exports
import { readFileSync, writeFileSync } from 'node:fs';

/** Sections of a module as [id, start, end] (end excluded), after the 8-byte header. */
function sections(bytes) {
	const out = [];
	let pos = 8;
	while (pos < bytes.length) {
		const start = pos;
		const id = bytes[pos++];
		let size = 0;
		let shift = 0;
		for (;;) {
			const b = bytes[pos++];
			size |= (b & 0x7f) << shift;
			shift += 7;
			if ((b & 0x80) === 0) break;
		}
		pos += size;
		out.push([id, start, pos]);
	}
	return out;
}

const [file, mode, prefix] = process.argv.slice(2);
if (mode === 'strip') {
	const bytes = readFileSync(file);
	const kept = [bytes.subarray(0, 8), ...sections(bytes).filter(([id]) => id !== 0).map(([, a, b]) => bytes.subarray(a, b))];
	writeFileSync(file, Buffer.concat(kept));
	process.exit(0);
}
const module = new WebAssembly.Module(readFileSync(file));
const exports = WebAssembly.Module.exports(module).map((e) => e.name);
const imports = WebAssembly.Module.imports(module);
const keep = (name) => name === 'memory' || name.startsWith(prefix);

if (mode === 'graph') {
	const graph = exports.map((name) => ({ name: `export:${name}`, export: name, ...(keep(name) ? { root: true } : {}) }));
	process.stdout.write(JSON.stringify(graph, null, 1) + '\n');
} else if (mode === 'check') {
	const extra = exports.filter((n) => !keep(n));
	const custom = sections(readFileSync(file)).filter(([id]) => id === 0).length;
	if (imports.length > 0 || extra.length > 0 || custom > 0) {
		console.error(`${file}: ${imports.length} imports (${imports.map((i) => `${i.module}.${i.name}`).join(', ')}), unexpected exports: ${extra.join(', ')}, ${custom} custom sections`);
		process.exit(1);
	}
	console.log(`${file}: no imports, ${exports.length} exports`);
} else {
	console.log(exports.join('\n'));
}
