// The static server tests/demo/browser.test.mjs drives: it serves a demo bundle on a free
// loopback port under the shared CSP in scripts/csp.json, the one scripts/ui_instance.py sends.
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import { CSP } from "../../scripts/csp.mjs";

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json" };

export async function startStaticServer(bundle) {
  const server = createServer((req, res) => {
    const path = req.url.split("?")[0]; // like any static host, a query names no other file
    const name = path === "/" ? "index.html" : normalize(decodeURIComponent(path.slice(1))).replace(/^(\.\.[/\\])+/, "");
    if (name === "stalled-body.json") {
      res.writeHead(200, { "content-type": "application/json" });
      res.write("{"); // Headers arrive, but the synthetic JSON body never ends.
      return;
    }
    try {
      const body = readFileSync(join(bundle, name));
      res.writeHead(200, { "content-type": TYPES[extname(name)] ?? "application/octet-stream", "content-security-policy": CSP });
      res.end(body);
    } catch {
      res.writeHead(404);
      res.end();
    }
  });
  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  return { server, base: `http://127.0.0.1:${server.address().port}/` };
}
