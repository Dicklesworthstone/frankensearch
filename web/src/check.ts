/** After a build: every page has one title and a share card, and every internal link and anchor resolves. */
import { readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import assert from "node:assert/strict";
import { host, origin } from "./layout";

const root = resolve(import.meta.dir, "..");
const out = join(root, "out");

const pages = new Map<string, { links: Set<string>; ids: Set<string> }>();
let indexed = 0;
for (const path of new Bun.Glob("**/*.html").scanSync({ cwd: out })) {
  if (path.startsWith("pagefind/")) continue;
  const url = "/" + path.replace(/index\.html$/, "");
  const links = new Set<string>();
  const ids = new Set<string>();
  const cards = new Map<string, string>();
  let titles = 0;
  const page = new HTMLRewriter()
    .on("[id]", {
      element(el) {
        const id = el.getAttribute("id")!;
        assert(!ids.has(id), url + " repeats #" + id);
        ids.add(id);
      },
    })
    .on("[href], [src]", {
      element(el) {
        links.add((el.getAttribute("href") ?? el.getAttribute("src"))!);
      },
    })
    .on("[srcset]", {
      element(el) {
        for (const candidate of el.getAttribute("srcset")!.split(",")) links.add(candidate.trim().split(/\s+/)[0]!);
      },
    })
    .on("meta[property], meta[name]", {
      element(el) {
        cards.set((el.getAttribute("property") ?? el.getAttribute("name"))!, el.getAttribute("content") ?? "");
      },
    })
    .on("h1", {
      element() {
        titles++;
      },
    })
    .on("[data-pagefind-body]", {
      element() {
        indexed++;
      },
    })
    .transform(new Response(Bun.file(join(out, path))));
  await page.text();
  assert.equal(titles, 1, url + " needs one document title.");
  for (const key of ["og:image", "twitter:image"]) {
    const card = cards.get(key) ?? "";
    assert(card.startsWith(host + "/media/share/") && /\?v=\w+$/.test(card), url + " has no " + key);
    const bytes = readFileSync(join(out, new URL(card).pathname));
    assert(bytes.length > 20_000 && bytes[0] === 0xff && bytes[1] === 0xd8, card + " is not a JPEG");
    assert(cards.get(key + ":alt"), url + " does not describe " + key);
  }
  pages.set(url, { links, ids });
}

// The single files _headers tells browsers to keep for a year: each must be linked only by its hashed address.
const kept = new Set(
  readFileSync(join(out, "_headers"), "utf8")
    .split(/\n(?=\S)/)
    .filter((rule) => rule.includes("immutable"))
    .map((rule) => rule.split("\n")[0]!)
    .filter((path) => !path.includes("*")),
);
let checked = 0;
for (const [from, { links }] of pages) {
  for (const link of links) {
    const dest = new URL(link, origin + from);
    if (dest.origin !== origin) continue;
    assert(!kept.has(dest.pathname) || /^\?v=\w+$/.test(dest.search), `${from} links to ${link} without its hash, and browsers keep that file for a year`);
    // The canonical on 404.html names the error route, which returns this same page.
    if (from === "/404.html" && dest.pathname === "/404/") continue;
    const found = pages.get(dest.pathname);
    if (found && dest.hash) {
      assert(found.ids.has(decodeURIComponent(dest.hash.slice(1))), from + " links to missing " + dest.href);
    } else if (!found) {
      assert(
        statSync(join(out, decodeURIComponent(dest.pathname)), { throwIfNoEntry: false })?.isFile(),
        from + " links to missing " + dest.href,
      );
    }
    checked++;
  }
}
const search = JSON.parse(readFileSync(join(out, "pagefind/pagefind-entry.json"), "utf8"));
assert.equal(search.languages.en.page_count, indexed, "Search missed a page.");
console.log(`Checked ${pages.size} pages and ${checked} internal references; ${indexed} page(s) indexed for search.`);
