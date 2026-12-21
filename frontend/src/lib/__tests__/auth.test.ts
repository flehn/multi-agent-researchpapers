import { describe, expect, it } from "vitest";
import { getTokenExpirationMs, getTokenSubject, isTokenExpired } from "../auth";

function jwt(payload: Record<string, unknown>): string {
  const enc = (o: unknown) =>
    btoa(JSON.stringify(o)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  return `${enc({ alg: "RS256" })}.${enc(payload)}.sig`;
}

describe("JWT helpers", () => {
  it("reads sub and exp from a base64url payload", () => {
    const token = jwt({ sub: " user-1 ", exp: 2_000_000_000 });
    expect(getTokenSubject(token)).toBe("user-1");
    expect(getTokenExpirationMs(token)).toBe(2_000_000_000_000);
  });

  it("returns null for malformed tokens", () => {
    expect(getTokenSubject("not-a-jwt")).toBeNull();
    expect(getTokenExpirationMs(null)).toBeNull();
  });

  it("treats tokens inside the skew window as expired", () => {
    const nowSec = Math.floor(Date.now() / 1000);
    expect(isTokenExpired(jwt({ exp: nowSec + 10 }), 60)).toBe(true);
    expect(isTokenExpired(jwt({ exp: nowSec + 3600 }), 60)).toBe(false);
    expect(isTokenExpired(null)).toBe(true);
  });
});
