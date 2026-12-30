import { identityFrom } from "@lpfchan/gateway-identity";

export interface Env {
  ASSETS: Fetcher;
  MEDIA: R2Bucket;
}

const HTML_SECURITY_HEADERS: Record<string, string> = {
  "X-Frame-Options": "DENY",
  "Content-Security-Policy":
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; font-src 'self' https://cdn.jsdelivr.net; media-src 'self' blob:; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
  "Referrer-Policy": "no-referrer",
  "X-Content-Type-Options": "nosniff",
};

function withSecurityHeaders(res: Response, isHtml: boolean, noStore: boolean): Response {
  const headers = new Headers(res.headers);
  if (isHtml) {
    for (const [k, v] of Object.entries(HTML_SECURITY_HEADERS)) {
      headers.set(k, v);
    }
  }
  if (noStore) {
    headers.set("Cache-Control", "no-store");
  }
  return new Response(res.body, {
    status: res.status,
    statusText: res.statusText,
    headers,
  });
}

function parseRange(rangeHeader: string | null, size: number): { offset: number; length: number } | null {
  if (!rangeHeader) return null;
  const m = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
  if (!m) return null;
  const startStr = m[1];
  const endStr = m[2];
  let start = startStr ? parseInt(startStr, 10) : 0;
  let end = endStr ? parseInt(endStr, 10) : size - 1;
  if (!startStr && endStr) {
    const suffix = parseInt(endStr, 10);
    if (Number.isNaN(suffix) || suffix <= 0) return null;
    start = Math.max(0, size - suffix);
    end = size - 1;
  }
  if (Number.isNaN(start) || Number.isNaN(end) || start < 0 || start >= size || end < start) {
    return null;
  }
  end = Math.min(end, size - 1);
  return { offset: start, length: end - start + 1 };
}

async function serveR2(
  bucket: R2Bucket,
  key: string,
  request: Request,
  fallbackType: string,
  cacheControl: string
): Promise<Response> {
  const rangeHeader = request.headers.get("Range");
  if (request.method === "HEAD") {
    const head = await bucket.head(key);
    if (!head) return new Response("Not found", { status: 404 });
    return new Response(null, {
      status: 200,
      headers: {
        "Content-Type": head.httpMetadata?.contentType || fallbackType,
        "Content-Length": String(head.size),
        "Accept-Ranges": "bytes",
        "Cache-Control": cacheControl,
        ETag: head.httpEtag,
      },
    });
  }

  if (rangeHeader) {
    const head = await bucket.head(key);
    if (!head) return new Response("Not found", { status: 404 });
    const range = parseRange(rangeHeader, head.size);
    if (!range) {
      return new Response("Range Not Satisfiable", {
        status: 416,
        headers: { "Content-Range": `bytes */${head.size}` },
      });
    }
    const obj = await bucket.get(key, { range });
    if (!obj) return new Response("Not found", { status: 404 });
    const end = range.offset + range.length - 1;
    return new Response(obj.body, {
      status: 206,
      headers: {
        "Content-Type": obj.httpMetadata?.contentType || fallbackType,
        "Content-Length": String(range.length),
        "Content-Range": `bytes ${range.offset}-${end}/${head.size}`,
        "Accept-Ranges": "bytes",
        "Cache-Control": cacheControl,
        ETag: obj.httpEtag,
      },
    });
  }

  const obj = await bucket.get(key);
  if (!obj) return new Response("Not found", { status: 404 });
  return new Response(obj.body, {
    status: 200,
    headers: {
      "Content-Type": obj.httpMetadata?.contentType || fallbackType,
      "Content-Length": String(obj.size),
      "Accept-Ranges": "bytes",
      "Cache-Control": cacheControl,
      ETag: obj.httpEtag,
    },
  });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const path = url.pathname;

    if (path === "/healthz") {
      return new Response("ok\n", { headers: { "Content-Type": "text/plain" } });
    }

    // All routes behind Common Auth gateway must carry verified administrator identity.
    const identity = identityFrom(request.headers, {
      maxNameLength: 80,
      roles: ["administrator"],
    });
    if (!identity) {
      return new Response("Forbidden", { status: 403 });
    }

    if (path === "/api/me") {
      return Response.json(
        { sub: identity.sub, email: identity.email, name: identity.name, role: identity.role },
        { headers: { "Cache-Control": "no-store" } }
      );
    }

    if (path === "/api/manifest") {
      return serveR2(env.MEDIA, "data/manifest.json", request, "application/json; charset=utf-8", "private, max-age=60");
    }

    const traceMatch = /^\/api\/trace\/([a-z0-9._-]+)$/.exec(path);
    if (traceMatch) {
      return serveR2(
        env.MEDIA,
        `data/traces/${traceMatch[1]}.json`,
        request,
        "application/json; charset=utf-8",
        "private, max-age=300"
      );
    }

    const mediaMatch = /^\/media\/([a-z0-9._-]+\.mp4)$/.exec(path);
    if (mediaMatch) {
      return serveR2(env.MEDIA, `media/${mediaMatch[1]}`, request, "video/mp4", "private, max-age=3600");
    }

    if (path === "/api/waveform") {
      return serveR2(env.MEDIA, "data/waveform.json", request, "application/json", "private, max-age=3600");
    }

    const waveMatch = /^\/api\/waveform\/([a-z0-9._-]+)$/.exec(path);
    if (waveMatch) {
      return serveR2(
        env.MEDIA,
        `data/waveforms/${waveMatch[1]}.json`,
        request,
        "application/json",
        "private, max-age=3600"
      );
    }

    const assetRes = await env.ASSETS.fetch(request);
    const contentType = assetRes.headers.get("Content-Type") || "";
    const isHtml = contentType.includes("text/html") || path === "/" || path.endsWith(".html");
    const noStore = isHtml || path.endsWith(".js") || path.endsWith(".css");
    return withSecurityHeaders(assetRes, isHtml, noStore);
  },
};
