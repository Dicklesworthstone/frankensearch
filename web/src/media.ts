/** Build-time addresses for files under media/, with a content hash so a new picture is never served stale. */
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const hash = (data: Uint8Array) => Bun.hash(data).toString(16).padStart(16, "0").slice(0, 10);

/** `/media/<name>?v=<hash>`, or null while `bun run stills` has not drawn it yet. */
export function media(name: string) {
  const disk = join(root, "media", name);
  return existsSync(disk) ? `/media/${name}?v=${hash(readFileSync(disk))}` : null;
}
