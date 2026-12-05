/**
 * The live demo runs frankensearch's own engine on the page. These tests run that same engine.wasm, through
 * the same WASI shim the page uses, over the same corpus and model, and hold the page's examples to it.
 */
import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { ConsoleStdout, File, OpenFile, PreopenDirectory, WASI } from "@bjorn3/browser_wasi_shim";
import { corpus } from "./corpus";
import { manifest } from "./models";

const web = resolve(import.meta.dir, "..");
const items = corpus();
const model = manifest();
const modelDir = join(web, ".models", `${model.id}-${model.revision.slice(0, 7)}`);

describe("the corpus", () => {
  test("is a real slice of the source: every item points at its own line", () => {
    expect(items.length).toBeGreaterThan(1500);
    for (const it of items) {
      const line = readFileSync(join(web, "..", it.path), "utf8").split("\n")[it.line - 1]!;
      expect(line).toContain(it.title.split(" ")[1]!);
    }
  });
});

describe("the model", () => {
  test("is read from the Rust manifest: two pinned files", () => {
    expect(model.id).toBe("potion-base-8m");
    expect(model.files.map((f) => f.name).sort()).toEqual(["model.safetensors", "tokenizer.json"]);
  });
});

describe("the engine", () => {
  const contents = new Map();
  const wasi = new WASI([], [], [new OpenFile(new File([])), ConsoleStdout.lineBuffered(() => {}), ConsoleStdout.lineBuffered(() => {}), new PreopenDirectory("/model", contents)], { debug: false });
  const instance = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(join(web, "wasm/pkg/engine.wasm"))), { wasi_snapshot_preview1: wasi.wasiImport });
  wasi.initialize(instance as never);
  const x = instance.exports as Record<string, (n: number) => number> & { memory: WebAssembly.Memory };
  const call = (name: string, text = "") => {
    const bytes = new TextEncoder().encode(text);
    // Size the input first: it may grow memory, which detaches any view taken before.
    const at = x.fs_input!(bytes.length);
    new Uint8Array(x.memory.buffer, at, bytes.length).set(bytes);
    const status = x[name]!(0);
    const reply = JSON.parse(new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.fs_output_ptr!(0), x.fs_output_len!(0))));
    if (status !== 0) throw new Error(reply.error);
    return reply;
  };
  const title = (id: string) => items[Number(id)]!.title;
  call("fs_index", JSON.stringify({ docs: items.map((it, i) => ({ id: String(i), title: it.title, text: it.text })) }));

  test("indexes the corpus and finds a name by keyword", () => {
    const r = call("fs_search", JSON.stringify({ q: "rrf_fuse", limit: 6 }));
    expect(r.class).toBe("Identifier");
    expect(title(r.lexical[0].id)).toStartWith("fn rrf_fuse");
  });

  test.skipIf(!existsSync(join(modelDir, "model.safetensors")))(
    "admits the registered model and finds intent that keyword search does not return",
    () => {
      for (const f of model.files) {
        const bytes = readFileSync(join(modelDir, f.name));
        expect(createHash("sha256").update(bytes).digest("hex")).toBe(f.sha256);
        contents.set(f.name, new File(bytes, { readonly: true }));
      }
      expect(call("fs_load_model", "/model").id).toBe("potion-base-8m");
      call("fs_embed_all");
      const r = call("fs_search", JSON.stringify({ q: "stop work when the caller cancels", limit: 6 }));
      expect(r.class).toBe("NaturalLanguage");
      const top = r.fused[0];
      expect(title(top.id)).toBe("fn with_cancellation");
      expect(r.fused.some((h: { lexicalRank: number | null }) => h.lexicalRank === null)).toBe(true);
    },
  );
});
