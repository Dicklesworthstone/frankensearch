import { expect, test } from "bun:test";
import worker from "../worker.js";

const modified = "Tue, 01 Dec 2026 12:00:00 GMT";
const headers = {
  "Content-Type": "text/html; charset=utf-8",
  "Cache-Control": "public, max-age=0, must-revalidate",
  "Last-Modified": modified,
  "ETag": '"abcd"',
  "Vary": "Accept-Encoding",
  "Content-Length": "6",
};

function serve(conditions, { method = "GET", status = 200, assetHeaders = headers } = {}) {
  const request = new Request("https://frankensearch.com/docs/?from=home", { method, headers: conditions });
  const asset = new Response(method === "HEAD" || status === 304 ? null : "manual", { status, headers: assetHeaders });
  return worker.fetch(request, { ASSETS: { fetch: () => asset } });
}

for (const method of ["GET", "HEAD"]) {
  test(`${method} revalidates HTML with weak comparison and no response body`, async () => {
    for (const condition of ['"abcd"', 'W/"abcd"', '"old,tag", W/"abcd", "other"', "*"]) {
      const result = await serve({ "If-None-Match": condition }, { method });
      expect(result.status).toBe(304);
      expect(result.body).toBeNull();
      expect(result.headers.get("Content-Length")).toBeNull();
      for (const name of ["Cache-Control", "Last-Modified", "ETag", "Vary"]) {
        expect(result.headers.get(name)).toBe(headers[name]);
      }
    }
  });

  test(`${method} can revalidate by date when the edge strips the tag`, async () => {
    const assetHeaders = new Headers(headers);
    assetHeaders.delete("ETag");
    const result = await serve({ "If-Modified-Since": modified }, { method, assetHeaders });
    expect(result.status).toBe(304);
    expect(result.headers.get("Last-Modified")).toBe(modified);
    expect(result.headers.has("ETag")).toBe(false);
  });
}

test("changed content and rollbacks send the page, and a stale tag takes precedence over the date", async () => {
  for (const conditions of [
    {},
    { "If-Modified-Since": "Mon, 30 Nov 2026 12:00:00 GMT" },
    { "If-Modified-Since": "Wed, 02 Dec 2026 12:00:00 GMT" },
    { "If-None-Match": '"old"', "If-Modified-Since": modified },
    { "If-None-Match": '"ABCD"' },
    { "If-None-Match": '"abcd,other"' },
    { "If-None-Match": "abcd" },
  ]) {
    const result = await serve(conditions);
    expect(result.status).toBe(200);
    expect(await result.text()).toBe("manual");
  }
});

test("leave asset responses, native 304s, redirects, errors and non-read requests alone", async () => {
  const conditions = { "If-None-Match": "*" };
  for (const status of [206, 301, 304, 404, 500]) {
    expect((await serve(conditions, { status })).status).toBe(status);
  }
  const assetHeaders = { ...headers, "Content-Type": "font/woff2", "Cache-Control": "public, immutable" };
  expect((await serve(conditions, { assetHeaders })).status).toBe(200);
  expect((await serve(conditions, { method: "POST" })).status).toBe(200);
});

test("www redirects before touching static assets", async () => {
  const result = await worker.fetch(new Request("https://www.frankensearch.com/docs/?q=abc"), {});
  expect(result.status).toBe(308);
  expect(result.headers.get("Location")).toBe("https://frankensearch.com/docs/?q=abc");
});
