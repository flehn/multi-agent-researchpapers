import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fetchVisualAssetBlobUrl, UnauthorizedError } from "../api";
import {
  clearSession,
  storeAccessToken,
  subscribeSessionExpired,
} from "../auth";

function makeJwt(expOffsetSeconds: number): string {
  const header = btoa(JSON.stringify({ alg: "RS256", typ: "JWT" }))
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
  const payload = btoa(
    JSON.stringify({
      sub: "user-123",
      exp: Math.floor(Date.now() / 1000) + expOffsetSeconds,
    })
  )
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
  return `${header}.${payload}.sig`;
}

function createMemoryStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key: string) {
      return map.has(key) ? map.get(key)! : null;
    },
    key(index: number) {
      return Array.from(map.keys())[index] ?? null;
    },
    removeItem(key: string) {
      map.delete(key);
    },
    setItem(key: string, value: string) {
      map.set(key, String(value));
    },
  };
}

describe("fetchVisualAssetBlobUrl auth & 401 session safety", () => {
  const origFetch = globalThis.fetch;
  const origCreateObjectURL = URL.createObjectURL;

  beforeEach(() => {
    vi.stubGlobal("localStorage", createMemoryStorage());
    vi.stubGlobal("sessionStorage", createMemoryStorage());
    clearSession();
    URL.createObjectURL = vi.fn(() => "blob:mock-visual");
  });

  afterEach(() => {
    globalThis.fetch = origFetch;
    URL.createObjectURL = origCreateObjectURL;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("falls back to stored access token when caller omits token", async () => {
    const token = makeJwt(3600);
    storeAccessToken(token, "refresh-tok");

    const fetchMock = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      expect(headers.get("Authorization")).toBe(`Bearer ${token}`);
      return new Response(new Blob(["png-bytes"], { type: "image/png" }), { status: 200 });
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const blobUrl = await fetchVisualAssetBlobUrl("/api/papers/p1/visuals/fig1", null);
    expect(blobUrl).toBe("blob:mock-visual");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("does not expire or wipe session on 401 when request had no Authorization header", async () => {
    const expiredListener = vi.fn();
    const unsub = subscribeSessionExpired(expiredListener);

    const fetchMock = vi.fn(async () => new Response("Unauthorized", { status: 401 }));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(
      fetchVisualAssetBlobUrl("/api/papers/p1/visuals/fig1", null)
    ).rejects.toBeInstanceOf(UnauthorizedError);

    expect(expiredListener).not.toHaveBeenCalled();
    unsub();
  });
});
