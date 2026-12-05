/**
 * `bun run wasm`: builds web/wasm (the bridge to the workspace's own engine) for wasm32-wasip1, shrinks it
 * with `wasm-opt -Oz` and writes web/wasm/pkg/engine.wasm, which src/build.ts fingerprints into out/assets/.
 *
 * Why WASI: the engine reads clocks (`std::time::Instant`) and, to load its model, files. On
 * wasm32-wasip1 those are WASI calls, which the page answers with an in-memory filesystem
 * (@bjorn3/browser_wasi_shim); on wasm32-unknown-unknown they would panic.
 *
 * The cargo build goes through RCH (AGENTS.md: never bypass the rch cargo shim), with offload turned off
 * for this one command through RCH's own environment layer: the fleet's workers carry no wasm32-wasip1
 * standard library, so a remote build fails before it starts. The target directory follows AGENTS.md:
 * under ${RCH_TARGET_BASE:-${TMPDIR:-/tmp}}, never a bare /tmp.
 *
 *   bun run wasm            build, optimise, write pkg/engine.wasm
 *   bun run wasm --no-opt   skip wasm-opt (copies the raw module)
 */
import { existsSync, mkdirSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const web = resolve(import.meta.dir, "..");
const crate = join(web, "wasm");
const pkg = join(crate, "pkg");
const out = join(pkg, "engine.wasm");
const base = process.env.RCH_TARGET_BASE || process.env.TMPDIR || tmpdir();
const targetDir = join(base, "frankensearch-web-wasm");
const built = join(targetDir, "wasm32-wasip1", "release", "frankensearch_web.wasm");

const which = (name: string) => Bun.which(name);
const wasmOpt = ["/opt/homebrew/bin/wasm-opt", which("wasm-opt")].find((p): p is string => !!p && existsSync(p));

async function sh(cmd: string[], env: Record<string, string> = {}) {
  console.log("$ " + cmd.join(" "));
  const p = Bun.spawn(cmd, { cwd: crate, env: { ...process.env, ...env }, stdout: "inherit", stderr: "inherit" });
  const code = await p.exited;
  if (code !== 0) throw Error(`${cmd[0]} exited with ${code}`);
}
const kb = (bytes: number) => (bytes / 1024).toFixed(1) + " KB";

const started = Date.now();
const cargo = ["cargo", "build", "-j", "6", "--release", "--target", "wasm32-wasip1"];
if (which("rch")) await sh(["rch", "exec", "--", "env", `CARGO_TARGET_DIR=${targetDir}`, ...cargo], { RCH_ENABLED: "false" });
else await sh(cargo, { CARGO_TARGET_DIR: targetDir });
if (!existsSync(built)) throw Error(`the build reported success but ${built} is missing`);
if (statSync(built).mtimeMs < started - 1000) {
  const newest = (dir: string): number =>
    Math.max(...[...new Bun.Glob("**/*.{rs,toml}").scanSync({ cwd: dir, absolute: true })].map((f) => statSync(f).mtimeMs));
  if (Math.max(newest(join(crate, "src")), statSync(join(crate, "Cargo.toml")).mtimeMs) > statSync(built).mtimeMs)
    throw Error(`${built} is older than the bridge sources; the build did not refresh it`);
  console.log("(cargo had nothing to rebuild)");
}

mkdirSync(pkg, { recursive: true });
const raw = statSync(built).size;
// rustc's wasm32 defaults, every one in all current browsers. Named one by one rather than --all-features,
// so wasm-opt cannot introduce an instruction the input did not already need.
const features = [
  "--enable-bulk-memory",
  "--enable-bulk-memory-opt",
  "--enable-multivalue",
  "--enable-mutable-globals",
  "--enable-nontrapping-float-to-int",
  "--enable-reference-types",
  "--enable-sign-ext",
];
if (wasmOpt && !process.argv.includes("--no-opt")) {
  await sh([wasmOpt, "-Oz", ...features, "--strip-debug", "--strip-producers", built, "-o", out]);
} else {
  if (!process.argv.includes("--no-opt")) console.warn("wasm-opt not found; writing the unoptimised module");
  await Bun.write(out, Bun.file(built));
}
const bytes = await Bun.file(out).arrayBuffer();
const imports = WebAssembly.Module.imports(new WebAssembly.Module(bytes));
const foreign = imports.filter((i) => i.module !== "wasi_snapshot_preview1");
if (foreign.length) throw Error("the engine may import only WASI, but imports " + JSON.stringify(foreign));
const gz = Bun.gzipSync(new Uint8Array(bytes)).length;
console.log(`engine.wasm: ${kb(raw)} raw, ${kb(bytes.byteLength)} after wasm-opt, ${kb(gz)} gzipped -> ${out}`);
