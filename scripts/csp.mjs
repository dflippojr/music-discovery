// The Content-Security-Policy both demo test servers send: tests/demo/static-server.mjs
// (npm run test:browser) and scripts/ui_instance.py (npm run test:ui). Its one source is
// scripts/csp.json; tests/test_ui_instance.py fails when the two servers send different values.
import { readFileSync } from "node:fs";

export const CSP = JSON.parse(readFileSync(new URL("./csp.json", import.meta.url), "utf8")).policy;
