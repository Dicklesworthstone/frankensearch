/** Build-time addresses for files under media/, with a content hash so a new picture is never served stale. */
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const hash = (data: Uint8Array) => Bun.hash(data).toString(16).padStart(16, "0").slice(0, 10);

/** The files handed out with a hash so far, by path: browsers may keep these for good (see _headers in build.ts). */
export const hashed = new Set<string>();

/** `/media/<name>?v=<hash>`, or null while `bun run stills` has not drawn it yet. */
export function media(name: string) {
  const disk = join(root, "media", name);
  if (!existsSync(disk)) return null;
  hashed.add(`/media/${name}`);
  return `/media/${name}?v=${hash(readFileSync(disk))}`;
}
