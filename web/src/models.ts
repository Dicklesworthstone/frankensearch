/**
 * The meaning model the live demo loads: the registered `potion-base-8M`, exactly as frankensearch pins it.
 * Its files, sizes, hashes and download URLs are read from `ModelManifest::potion_base_8m` in
 * crates/frankensearch-embed/src/model_manifest.rs, so the site cannot drift from what the engine admits.
 *
 * Downloads land once in web/.models (ignored by git) and are checked against the pinned SHA-256. The
 * build serves them under /models/, cutting the 30 MB matrix into parts that fit Cloudflare's 25 MiB
 * per-file limit; the page joins them before the engine reads, and the engine checks the hashes again.
 */
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const web = resolve(import.meta.dir, "..");
const cache = join(web, ".models");
const PART = 16 * 1024 * 1024;

export interface ModelFile {
  name: string;
  sha256: string;
  size: number;
  url: string;
}
export interface Model {
  id: string;
  repo: string;
  revision: string;
  files: ModelFile[];
}

/** The `potion_base_8m` block of the Rust manifest, parsed. */
export function manifest(): Model {
  const source = readFileSync(join(web, "../crates/frankensearch-embed/src/model_manifest.rs"), "utf8");
  const start = source.indexOf("pub fn potion_base_8m() -> Self");
  if (start < 0) throw new Error("model_manifest.rs no longer defines ModelManifest::potion_base_8m");
  const block = source.slice(start, source.indexOf("\n    }\n", start));
  const one = (re: RegExp) => {
    const m = block.match(re);
    if (!m) throw new Error(`potion_base_8m manifest: no match for ${re}`);
    return m[1]!;
  };
  const files = [...block.matchAll(/name: "([^"]+)"[\s\S]*?sha256: "([0-9a-f]{64})"[\s\S]*?size: ([\d_]+)[\s\S]*?"(https:[^"]+)"/g)].map(
    ([, name, sha256, size, url]) => ({ name: name!, sha256: sha256!, size: Number(size!.replaceAll("_", "")), url: url! }),
  );
  if (files.length !== 2) throw new Error(`potion_base_8m manifest: expected 2 files, found ${files.length}`);
  return { id: one(/id: "([^"]+)"/), repo: one(/const REPO: &str = "([^"]+)"/), revision: one(/const REVISION: &str = "([0-9a-f]+)"/), files };
}

const sha256 = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");

/** The model's files, downloaded and verified on first use. */
export async function fetchModel(model = manifest()) {
  const dir = join(cache, `${model.id}-${model.revision.slice(0, 7)}`);
  mkdirSync(dir, { recursive: true });
  const out: { file: ModelFile; bytes: Uint8Array }[] = [];
  for (const file of model.files) {
    const path = join(dir, file.name);
    let bytes = existsSync(path) ? new Uint8Array(readFileSync(path)) : null;
    if (!bytes || sha256(bytes) !== file.sha256) {
      console.log(`Downloading ${file.name} (${(file.size / 1e6).toFixed(1)} MB) from ${model.repo}@${model.revision.slice(0, 7)}`);
      const res = await fetch(file.url, { headers: { "user-agent": "frankensearch-site-build (+https://github.com/Dicklesworthstone/frankensearch)" } });
      if (!res.ok) throw new Error(`${file.url}: HTTP ${res.status}`);
      bytes = new Uint8Array(await res.arrayBuffer());
      if (sha256(bytes) !== file.sha256) throw new Error(`${file.name} does not match the pinned SHA-256`);
      writeFileSync(path, bytes);
    }
    out.push({ file, bytes });
  }
  return { model, files: out };
}

/** How the page fetches the model: a directory per pinned revision, each file in one or more parts. */
export interface Served {
  id: string;
  revision: string;
  bytes: number;
  files: { name: string; size: number; parts: string[] }[];
}

/** Writes the model under `out/models/` and returns what the page needs to fetch it. */
export async function serveModel(emit: (path: string, data: Uint8Array) => void): Promise<Served> {
  const { model, files } = await fetchModel();
  const base = `/models/${model.id}-${model.revision.slice(0, 7)}`;
  const served = files.map(({ file, bytes }) => {
    const parts: string[] = [];
    for (let at = 0, n = 0; at < bytes.length; at += PART, n++) {
      const path = bytes.length > PART ? `${base}/${file.name}.${n}` : `${base}/${file.name}`;
      emit(path, bytes.subarray(at, at + PART));
      parts.push(path);
    }
    return { name: file.name, size: file.size, parts };
  });
  return { id: model.id, revision: model.revision, bytes: files.reduce((n, f) => n + f.file.size, 0), files: served };
}
