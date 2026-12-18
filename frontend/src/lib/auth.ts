/**
 * Production Amazon Cognito OAuth 2.0 Authorization Code + PKCE client
 * using native Web Crypto API.
 */

export interface AuthConfig {
  region: string;
  userPoolId: string;
  clientId: string;
  domain: string;
}

const TOKEN_KEY = "paper_qa_access_token";
const PKCE_VERIFIER_KEY = "paper_qa_pkce_verifier";
const DEFAULT_EXPIRY_SKEW_SECONDS = 30;
const MAX_TIMEOUT_MS = 2_147_483_647;

type SessionExpiredListener = (reason: string) => void;
const sessionExpiredListeners = new Set<SessionExpiredListener>();
let sessionExpiryNotified = false;

export function getAuthConfig(): AuthConfig {
  return {
    region: import.meta.env.VITE_COGNITO_REGION ?? "us-east-1",
    userPoolId: import.meta.env.VITE_COGNITO_USER_POOL_ID ?? "",
    clientId: import.meta.env.VITE_COGNITO_CLIENT_ID ?? "",
    domain: import.meta.env.VITE_COGNITO_DOMAIN ?? "",
  };
}

export function isCognitoConfigured(): boolean {
  const cfg = getAuthConfig();
  return Boolean(cfg.userPoolId && cfg.clientId && cfg.domain);
}

export function isDirectCognitoConfigured(): boolean {
  const cfg = getAuthConfig();
  return Boolean(cfg.userPoolId && cfg.clientId);
}

function parseJwtPayload(token: string): Record<string, unknown> | null {
  const parts = token.split(".");
  if (parts.length !== 3) return null;
  try {
    const base64 = parts[1].replace(/-/g, "+").replace(/_/g, "/");
    const padded = base64.padEnd(Math.ceil(base64.length / 4) * 4, "=");
    const json = atob(padded);
    const parsed: unknown = JSON.parse(json);
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

export function getTokenExpirationMs(token: string | null): number | null {
  if (!token) return null;
  const payload = parseJwtPayload(token);
  const exp = payload?.exp;
  if (typeof exp === "number" && Number.isFinite(exp)) {
    return exp * 1000;
  }
  return null;
}

export function isTokenExpired(
  token: string | null,
  skewSeconds = DEFAULT_EXPIRY_SKEW_SECONDS
): boolean {
  if (!token) return true;
  const expMs = getTokenExpirationMs(token);
  if (expMs === null) return false;
  return Date.now() >= expMs - skewSeconds * 1000;
}

export function getStoredAccessToken(): string | null {
  const token = sessionStorage.getItem(TOKEN_KEY);
  if (!token) return null;
  if (isTokenExpired(token)) {
    clearSession();
    return null;
  }
  return token;
}

export function storeAccessToken(token: string): void {
  sessionStorage.setItem(TOKEN_KEY, token);
  sessionStorage.removeItem(PKCE_VERIFIER_KEY);
  sessionExpiryNotified = false;
}

export function clearSession(): void {
  sessionStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem(PKCE_VERIFIER_KEY);
}

export function subscribeSessionExpired(listener: SessionExpiredListener): () => void {
  sessionExpiredListeners.add(listener);
  return () => {
    sessionExpiredListeners.delete(listener);
  };
}

export function expireSession(
  reason = "Your session has expired. Please sign in again."
): void {
  const hadToken = Boolean(sessionStorage.getItem(TOKEN_KEY));
  clearSession();
  if (!hadToken && sessionExpiryNotified) return;
  sessionExpiryNotified = true;
  sessionExpiredListeners.forEach((listener) => listener(reason));
}

export function scheduleTokenExpiration(
  token: string | null,
  onExpire: () => void,
  skewSeconds = DEFAULT_EXPIRY_SKEW_SECONDS
): () => void {
  if (!token) return () => {};
  const expMs = getTokenExpirationMs(token);
  if (expMs === null) return () => {};

  let fired = false;
  const triggerIfExpired = () => {
    if (fired) return;
    if (isTokenExpired(token, skewSeconds)) {
      fired = true;
      onExpire();
    }
  };

  const delayMs = expMs - Date.now() - skewSeconds * 1000;
  if (delayMs <= 0) {
    fired = true;
    onExpire();
    return () => {};
  }

  const timer = window.setTimeout(triggerIfExpired, Math.min(delayMs, MAX_TIMEOUT_MS));
  const onVisibilityOrFocus = () => {
    if (document.visibilityState === "visible") {
      triggerIfExpired();
    }
  };
  document.addEventListener("visibilitychange", onVisibilityOrFocus);
  window.addEventListener("focus", onVisibilityOrFocus);

  return () => {
    window.clearTimeout(timer);
    document.removeEventListener("visibilitychange", onVisibilityOrFocus);
    window.removeEventListener("focus", onVisibilityOrFocus);
  };
}

function base64UrlEncode(buffer: Uint8Array): string {
  let binary = "";
  for (const byte of buffer) {
    binary += String.fromCharCode(byte);
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

async function createPkcePair(): Promise<{ verifier: string; challenge: string }> {
  const bytes = new Uint8Array(32);
  crypto.getRandomValues(bytes);
  const verifier = base64UrlEncode(bytes);
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  const challenge = base64UrlEncode(new Uint8Array(digest));
  return { verifier, challenge };
}

async function startCognitoFlow(path: "oauth2/authorize" | "signup"): Promise<void> {
  const cfg = getAuthConfig();
  if (!isCognitoConfigured()) {
    throw new Error("Cognito environment variables are not configured.");
  }

  const { verifier, challenge } = await createPkcePair();
  sessionStorage.setItem(PKCE_VERIFIER_KEY, verifier);

  const params = new URLSearchParams({
    client_id: cfg.clientId,
    response_type: "code",
    scope: "openid email profile aws.cognito.signin.user.admin",
    redirect_uri: window.location.origin,
    code_challenge_method: "S256",
    code_challenge: challenge,
  });

  window.location.assign(
    `https://${cfg.domain}.auth.${cfg.region}.amazoncognito.com/${path}?${params.toString()}`
  );
}

export async function startCognitoLogin(): Promise<void> {
  await startCognitoFlow("oauth2/authorize");
}

export async function startCognitoSignup(): Promise<void> {
  await startCognitoFlow("signup");
}

export async function handleOAuthCallback(): Promise<string | null> {
  const params = new URLSearchParams(window.location.search);
  const code = params.get("code");
  if (!code || !isCognitoConfigured()) {
    return getStoredAccessToken();
  }

  const verifier = sessionStorage.getItem(PKCE_VERIFIER_KEY);
  if (!verifier) {
    return null;
  }

  const cfg = getAuthConfig();
  const body = new URLSearchParams({
    grant_type: "authorization_code",
    client_id: cfg.clientId,
    code,
    redirect_uri: window.location.origin,
    code_verifier: verifier,
  });

  const res = await fetch(
    `https://${cfg.domain}.auth.${cfg.region}.amazoncognito.com/oauth2/token`,
    {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body,
    }
  );

  if (!res.ok) {
    throw new Error(`Cognito token exchange failed (${res.status}).`);
  }

  const tokens = (await res.json()) as { access_token: string };
  sessionStorage.setItem(TOKEN_KEY, tokens.access_token);
  sessionStorage.removeItem(PKCE_VERIFIER_KEY);
  sessionExpiryNotified = false;

  window.history.replaceState({}, document.title, window.location.pathname);
  return tokens.access_token;
}

export function startCognitoLogout(): void {
  const cfg = getAuthConfig();
  clearSession();
  if (!isCognitoConfigured()) return;

  const params = new URLSearchParams({
    client_id: cfg.clientId,
    logout_uri: window.location.origin,
  });
  window.location.assign(
    `https://${cfg.domain}.auth.${cfg.region}.amazoncognito.com/logout?${params.toString()}`
  );
}
