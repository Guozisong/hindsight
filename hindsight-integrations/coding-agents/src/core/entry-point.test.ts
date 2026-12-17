import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { isEntryPoint } from "./entry-point";

// Mirrors a real launch: node sets import.meta.url to the resolved file, argv[1] to the path typed.
describe("isEntryPoint", () => {
  let dir: string;
  let file: string;
  let url: string;
  beforeEach(() => {
    dir = realpathSync(mkdtempSync(join(tmpdir(), "entry-point-")));
    mkdirSync(join(dir, "real"));
    file = join(dir, "real", "mcp-server.js");
    writeFileSync(file, "");
    url = pathToFileURL(file).href;
  });
  afterEach(() => rmSync(dir, { recursive: true, force: true }));

  it("matches when argv[1] is the file itself", () => {
    expect(isEntryPoint(url, file)).toBe(true);
  });

  it("matches when argv[1] runs through a symlinked directory (#7028)", () => {
    symlinkSync(join(dir, "real"), join(dir, "link"), "dir");
    expect(isEntryPoint(url, join(dir, "link", "mcp-server.js"))).toBe(true);
  });

  it("matches when argv[1] is a symlink to the file, like an npm bin link", () => {
    symlinkSync(file, join(dir, "hindsight-bin"));
    expect(isEntryPoint(url, join(dir, "hindsight-bin"))).toBe(true);
  });

  it("does not match another file, a missing file, or no argv[1]", () => {
    writeFileSync(join(dir, "real", "other.js"), "");
    expect(isEntryPoint(url, join(dir, "real", "other.js"))).toBe(false);
    expect(isEntryPoint(url, join(dir, "missing.js"))).toBe(false);
    expect(isEntryPoint(url, undefined)).toBe(false);
  });
});
