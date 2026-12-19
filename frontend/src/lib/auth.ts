/**
 * Production Amazon Cognito OAuth 2.0 Authorization Code + PKCE client
 * using native Web Crypto API.
 */

import { CognitoError, cognitoRefreshSession } from "./cognitoIdp";

export interface AuthConfig {
  region: string;
  userPoolId: string;
  clientId: string;
  domain: string;
}

const TOKEN_KEY = "paper_qa_access_token";
const REFRESH_TOKEN_KEY = "paper_qa_refresh_token";
const SESSION_EXPIRES_AT_KEY = "paper_qa_session_expires_at";
const PKCE_VERIFIER_KEY = "paper_qa_pkce_verifier";

// Match Cognito WebAppClient refresh_token_validity (7 days).
export const SESSION_DURATION_MS = 7 * 24 * 60 * 60 * 1000;
const DEFAULT_EXPIRY_SKEW_SECONDS = 30;
const PROACTIVE_REFRESH_SKEW_SECONDS = 120;
const MAX_TIMEOUT_MS = 2_147_483_647;

const FATAL_REFRESH_ERROR_CODES = new Set([
  "NotAuthorizedException",
  "UserNotFoundException",
  "UserNotConfirmedException",
  "PasswordResetRequiredException",
  "InvalidParameterException",
  "ResourceNotFoundException",
]);

type SessionExpiredListener = (reason: string) => void;
type TokenRefreshedListener = (token: string | null) => void;
const sessionExpiredListeners = new Set<SessionExpiredListener>();
const tokenRefreshedListeners = new Set<TokenRefreshedListener>();
let sessionExpiryNotified = false;
let inFlightRefresh: Promise<string | null> | null = null;

function notifyTokenRefreshed(token: string | null): void {
  tokenRefreshedListeners.forEach((listener) => listener(token));
}

function readSessionExpiresAt(): number | null {
  try {
    const raw = localStorage.getItem(SESSION_EXPIRES_AT_KEY);
    if (!raw) return null;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function isPersistentSessionExpired(): boolean {
  const expiresAt = readSessionExpiresAt();
  return expiresAt !== null && Date.now() >= expiresAt;
}

function readStoredRefreshToken(): string | null {
  try {
    if (isPersistentSessionExpired()) {
      clearSession();
      return null;
    }
    return localStorage.getItem(REFRESH_TOKEN_KEY) || null;
  } catch {
    return null;
  }
}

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

export function getTokenSubject(token: string | null): string | null {
  if (!token) return null;
  const payload = parseJwtPayload(token);
  const sub = payload?.sub;
  return typeof sub === "string" && sub.trim() ? sub.trim() : null;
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

export function hasValidRefreshSession(): boolean {
  return Boolean(readStoredRefreshToken() && isDirectCognitoConfigured());
}

export function getStoredAccessToken(): string | null {
  if (isPersistentSessionExpired()) {
    clearSession();
    return null;
  }

  let token: string | null = null;
  try {
    token = localStorage.getItem(TOKEN_KEY);
    // Seamlessly migrate any legacy sessionStorage token on first read.
    if (!token) {
      const legacyToken = sessionStorage.getItem(TOKEN_KEY);
      if (legacyToken) {
        localStorage.setItem(TOKEN_KEY, legacyToken);
        sessionStorage.removeItem(TOKEN_KEY);
        token = legacyToken;
      }
    }
  } catch {
    token = sessionStorage.getItem(TOKEN_KEY);
  }

  if (!token) return null;
  if (isTokenExpired(token)) {
    // Keep any valid refresh token intact so ensureValidAccessToken / refreshAccessToken can renew.
    try {
      localStorage.removeItem(TOKEN_KEY);
      sessionStorage.removeItem(TOKEN_KEY);
    } catch {
      // Ignore storage errors
    }
    return null;
  }
  return token;
}

export function storeAccessToken(token: string, refreshToken?: string): void {
  try {
    localStorage.setItem(TOKEN_KEY, token);
    if (refreshToken) {
      localStorage.setItem(REFRESH_TOKEN_KEY, refreshToken);
      localStorage.setItem(SESSION_EXPIRES_AT_KEY, String(Date.now() + SESSION_DURATION_MS));
    } else if (!localStorage.getItem(SESSION_EXPIRES_AT_KEY)) {
      localStorage.setItem(SESSION_EXPIRES_AT_KEY, String(Date.now() + SESSION_DURATION_MS));
    }
  } catch {
    sessionStorage.setItem(TOKEN_KEY, token);
  }
  try {
    sessionStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(PKCE_VERIFIER_KEY);
  } catch {
    // Ignore storage errors
  }
  sessionExpiryNotified = false;
}

export function clearSession(): void {
  try {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(REFRESH_TOKEN_KEY);
    localStorage.removeItem(SESSION_EXPIRES_AT_KEY);
  } catch {
    // Ignore storage errors
  }
  try {
    sessionStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(PKCE_VERIFIER_KEY);
  } catch {
    // Ignore storage errors
  }
}

export function subscribeSessionExpired(listener: SessionExpiredListener): () => void {
  sessionExpiredListeners.add(listener);
  return () => {
    sessionExpiredListeners.delete(listener);
  };
}

export function subscribeTokenRefreshed(listener: TokenRefreshedListener): () => void {
  tokenRefreshedListeners.add(listener);
  return () => {
    tokenRefreshedListeners.delete(listener);
  };
}

export function subscribeSessionStorageSync(
  onTokenChange: (token: string | null) => void
): () => void {
  const onStorage = (event: StorageEvent) => {
    if (
      event.key !== TOKEN_KEY &&
      event.key !== REFRESH_TOKEN_KEY &&
      event.key !== SESSION_EXPIRES_AT_KEY &&
      event.key !== null
    ) {
      return;
    }
    onTokenChange(getStoredAccessToken());
  };
  window.addEventListener("storage", onStorage);
  return () => {
    window.removeEventListener("storage", onStorage);
  };
}

export function expireSession(
  reason = "Your session has expired. Please sign in again."
): void {
  let hadSession = false;
  try {
    hadSession = Boolean(
      localStorage.getItem(TOKEN_KEY) ||
        localStorage.getItem(REFRESH_TOKEN_KEY) ||
        sessionStorage.getItem(TOKEN_KEY)
    );
  } catch {
    hadSession = false;
  }
  clearSession();
  if (!hadSession && sessionExpiryNotified) return;
  sessionExpiryNotified = true;
  sessionExpiredListeners.forEach((listener) => listener(reason));
}

export async function refreshAccessToken(): Promise<string | null> {
  if (inFlightRefresh) {
    return inFlightRefresh;
  }

  const refreshToken = readStoredRefreshToken();
  if (!refreshToken || !isDirectCognitoConfigured()) {
    return null;
  }

  const cfg = getAuthConfig();
  inFlightRefresh = (async () => {
    try {
      const refreshed = await cognitoRefreshSession(cfg, refreshToken);
      storeAccessToken(refreshed.accessToken);
      notifyTokenRefreshed(refreshed.accessToken);
      return refreshed.accessToken;
    } catch (err) {
      if (err instanceof CognitoError && FATAL_REFRESH_ERROR_CODES.has(err.code)) {
        clearSession();
        return null;
      }
      // Preserve the refresh token on transient network/offline errors so the user stays signed in.
      return null;
    } finally {
      inFlightRefresh = null;
    }
  })();

  return inFlightRefresh;
}

export async function ensureValidAccessToken(): Promise<string | null> {
  const existing = getStoredAccessToken();
  if (existing) {
    return existing;
  }
  if (hasValidRefreshSession()) {
    return refreshAccessToken();
  }
  return null;
}

export function scheduleTokenExpiration(
  token: string | null,
  onExpire: () => void,
  skewSeconds = DEFAULT_EXPIRY_SKEW_SECONDS,
  onRefreshed?: (freshToken: string) => void
): () => void {
  if (!token) return () => {};
  const expMs = getTokenExpirationMs(token);
  if (expMs === null) return () => {};

  let disposed = false;
  let handled = false;
  const effectiveSkew = hasValidRefreshSession()
    ? Math.max(skewSeconds, PROACTIVE_REFRESH_SKEW_SECONDS)
    : skewSeconds;

  const checkAndRefreshOrExpire = () => {
    if (disposed || handled) return;
    if (isPersistentSessionExpired()) {
      handled = true;
      onExpire();
      return;
    }
    if (!isTokenExpired(token, effectiveSkew)) {
      return;
    }

    if (hasValidRefreshSession()) {
      handled = true;
      void refreshAccessToken().then((fresh) => {
        if (disposed) return;
        if (fresh) {
          onRefreshed?.(fresh);
        } else if (!hasValidRefreshSession()) {
          // Refresh token was explicitly rejected or 7-day session elapsed.
          onExpire();
        } else {
          // Transient offline failure: allow retry on next focus/visibility or API call.
          handled = false;
        }
      });
      return;
    }

    if (isTokenExpired(token, skewSeconds)) {
      handled = true;
      onExpire();
    }
  };

  const delayMs = expMs - Date.now() - effectiveSkew * 1000;
  let timer: number | undefined;
  if (delayMs <= 0) {
    checkAndRefreshOrExpire();
  } else {
    timer = window.setTimeout(checkAndRefreshOrExpire, Math.min(delayMs, MAX_TIMEOUT_MS));
  }

  const onVisibilityOrFocus = () => {
    if (document.visibilityState === "visible") {
      checkAndRefreshOrExpire();
    }
  };
  document.addEventListener("visibilitychange", onVisibilityOrFocus);
  window.addEventListener("focus", onVisibilityOrFocus);

  return () => {
    disposed = true;
    if (timer !== undefined) {
      window.clearTimeout(timer);
    }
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
    return ensureValidAccessToken();
  }

  const verifier = sessionStorage.getItem(PKCE_VERIFIER_KEY);
  if (!verifier) {
    return ensureValidAccessToken();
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

  const tokens = (await res.json()) as { access_token: string; refresh_token?: string };
  storeAccessToken(tokens.access_token, tokens.refresh_token);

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
