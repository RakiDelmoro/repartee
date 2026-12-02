const ROOT = import.meta.dir;
const PYTHON_API = process.env.REPARTEE_API_URL ?? "http://127.0.0.1:8787";
const PORT = Number(process.env.REPARTEE_WEB_PORT ?? "3000");

let cachedBundle: { at: number; code: string } | null = null;

async function appBundle(): Promise<string> {
  const entry = `${ROOT}/web/src/main.ts`;
  const stat = await Bun.file(entry).stat();
  if (cachedBundle && cachedBundle.at >= stat.mtimeMs) {
    return cachedBundle.code;
  }
  const result = await Bun.build({
    entrypoints: [entry],
    target: "browser",
    format: "esm",
    minify: false,
    sourcemap: "inline",
  });
  if (!result.success) {
    const message = result.logs.map((line) => String(line)).join("\n");
    return `document.body.innerHTML = ${JSON.stringify(
      `<pre style="padding:24px;color:#ff6b8b">Build failed\n\n${message}</pre>`,
    )};`;
  }
  const code = await result.outputs[0].text();
  cachedBundle = { at: stat.mtimeMs, code };
  return code;
}

async function proxy(request: Request, pathname: string): Promise<Response> {
  const upstream = new URL(pathname, PYTHON_API);
  const headers = new Headers(request.headers);
  headers.delete("host");
  const body =
    request.method === "GET" || request.method === "HEAD"
      ? undefined
      : await request.arrayBuffer();
  try {
    const response = await fetch(upstream, {
      method: request.method,
      headers,
      body,
    });
    const outHeaders = new Headers(response.headers);
    outHeaders.set("cache-control", "no-store");
    return new Response(response.body, {
      status: response.status,
      headers: outHeaders,
    });
  } catch (error) {
    return Response.json(
      { error: `Python search API unavailable: ${String(error)}` },
      { status: 502 },
    );
  }
}

export function startServer() {
  const server = Bun.serve({
  port: PORT,
  hostname: process.env.REPARTEE_WEB_HOST ?? "127.0.0.1",
  development: process.env.NODE_ENV !== "production",
  async fetch(request) {
    const url = new URL(request.url);
    if (
      url.pathname.startsWith("/api/") ||
      url.pathname === "/health" ||
      url.pathname === "/api/health"
    ) {
      return proxy(request, url.pathname);
    }
    if (url.pathname === "/" || url.pathname === "/index.html") {
      return new Response(Bun.file(`${ROOT}/web/index.html`), {
        headers: { "content-type": "text/html; charset=utf-8" },
      });
    }
    if (url.pathname === "/style.css") {
      return new Response(Bun.file(`${ROOT}/web/style.css`), {
        headers: { "content-type": "text/css; charset=utf-8" },
      });
    }
    if (url.pathname === "/app.js") {
      return new Response(await appBundle(), {
        headers: { "content-type": "text/javascript; charset=utf-8" },
      });
    }
    return new Response("not found", { status: 404 });
  },
});

  console.log(`repartee web on http://${server.hostname}:${server.port}`);
  return server;
}

if (import.meta.main) {
  startServer();
}
