function unchanged(request, asset) {
  const tags = request.headers.get("If-None-Match");
  if (tags !== null) {
    if (tags === "*") return true;
    const current = asset.headers.get("ETag")?.replace(/^W\//, "");
    // Asset tags are quoted hashes. Compare weakly and keep quoted commas
    // inside other validators in the list.
    return current !== undefined && [...tags.matchAll(/(?:^|,)[ \t]*(?:W\/)?("[^"]*")[ \t]*(?=,|$)/g)]
      .some(([, tag]) => tag === current);
  }

  // A rollback can serve an older build. Only reuse the exact build date.
  const since = request.headers.get("If-Modified-Since");
  return since !== null && since === asset.headers.get("Last-Modified");
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === "www.frankensearch.com") {
      url.hostname = "frankensearch.com";
      return Response.redirect(url.href, 308);
    }
    const asset = await env.ASSETS.fetch(request);
    if (asset.status !== 200 || (request.method !== "GET" && request.method !== "HEAD") ||
        !/^text\/html(?:;|$)/i.test(asset.headers.get("Content-Type") ?? "") ||
        !unchanged(request, asset)) {
      return asset;
    }

    await asset.body?.cancel();
    const headers = new Headers(asset.headers);
    headers.delete("Content-Length");
    headers.delete("Content-Encoding");
    return new Response(null, { status: 304, headers });
  },
};
