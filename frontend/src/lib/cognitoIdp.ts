/**
 * Zero-dependency Amazon Cognito Identity Provider + SRP-6a client
 * using native Web Crypto API and ES2020 BigInt.
 *
 * Works directly with public Cognito App Clients (generate_secret=False)
 * where ALLOW_USER_SRP_AUTH, self sign-up, and email account recovery are enabled.
 */

import type { AuthConfig } from "./auth";

// RFC 5054 3072-bit safe prime used by Amazon Cognito SRP-6a
const COGNITO_N_HEX =
  "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1" +
  "29024E088A67CC74020BBEA63B139B22514A08798E3404DD" +
  "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245" +
  "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED" +
  "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D" +
  "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F" +
  "83655D23DCA3AD961C62F356208552BB9ED529077096966D" +
  "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B" +
  "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9" +
  "DE2BCBF6955817183995497CEA956AE515D2261898FA0510" +
  "15728E5A8AAAC42DAD33170D04507A33A85521ABDF1CBA64" +
  "ECFB850458DBEF0A8AEA71575D060C7DB3970F85A6E1E4C7" +
  "ABF5AE8CDB0933D71E8C94E04A25619DCEE3D2261AD2EE6B" +
  "F12FFA06D98A0864D87602733EC86A64521F2B18177B200C" +
  "BBE117577A615D6C770988C0BAD946E208E24FA074E5AB31" +
  "43DB5BFCE0FD108E4B82D120A93AD2CAFFFFFFFFFFFFFFFF";

const N = BigInt(`0x${COGNITO_N_HEX}`);
const G = 2n;

const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] as const;
const MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
] as const;

export class CognitoError extends Error {
  code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = "CognitoError";
    this.code = code;
  }
}

export type SignInResult =
  | {
      status: "authenticated";
      accessToken: string;
      idToken?: string;
      refreshToken?: string;
    }
  | {
      status: "mfa_required";
      challengeName: "SOFTWARE_TOKEN_MFA";
      session: string;
      username: string;
    }
  | {
      status: "new_password_required";
      challengeName: "NEW_PASSWORD_REQUIRED";
      session: string;
      username: string;
    };

export interface SignUpResult {
  userConfirmed: boolean;
  codeDeliveryDestination?: string;
}

export interface ForgotPasswordResult {
  codeDeliveryDestination?: string;
}

function padHex(value: bigint): string {
  let hex = value.toString(16);
  if (hex.length % 2 === 1) {
    hex = `0${hex}`;
  } else if ("89abcdefABCDEF".includes(hex[0])) {
    hex = `00${hex}`;
  }
  return hex;
}

function hexToBytes(hex: string): Uint8Array {
  const normalized = hex.length % 2 === 1 ? `0${hex}` : hex;
  const out = new Uint8Array(normalized.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = parseInt(normalized.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

function bytesToHex(bytes: Uint8Array): string {
  let hex = "";
  for (const byte of bytes) {
    hex += byte.toString(16).padStart(2, "0");
  }
  return hex;
}

function base64ToBytes(b64: string): Uint8Array {
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  for (const byte of bytes) {
    binary += String.fromCharCode(byte);
  }
  return btoa(binary);
}

function concatBytes(...chunks: Uint8Array[]): Uint8Array {
  const total = chunks.reduce((sum, c) => sum + c.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

function utf8(text: string): Uint8Array {
  return new TextEncoder().encode(text);
}

function mod(value: bigint, modulus: bigint): bigint {
  return ((value % modulus) + modulus) % modulus;
}

function modPow(base: bigint, exponent: bigint, modulus: bigint): bigint {
  let result = 1n;
  let b = mod(base, modulus);
  let e = exponent;
  while (e > 0n) {
    if ((e & 1n) === 1n) {
      result = (result * b) % modulus;
    }
    e >>= 1n;
    b = (b * b) % modulus;
  }
  return result;
}

async function sha256Bytes(data: Uint8Array): Promise<Uint8Array> {
  const buf = await crypto.subtle.digest("SHA-256", data as BufferSource);
  return new Uint8Array(buf);
}

async function sha256Hex(data: Uint8Array): Promise<string> {
  return bytesToHex(await sha256Bytes(data));
}

async function hmacSha256(key: Uint8Array, data: Uint8Array): Promise<Uint8Array> {
  const cryptoKey = await crypto.subtle.importKey(
    "raw",
    key as BufferSource,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", cryptoKey, data as BufferSource);
  return new Uint8Array(sig);
}

function randomBigInt(byteLength: number): bigint {
  const bytes = new Uint8Array(byteLength);
  crypto.getRandomValues(bytes);
  return BigInt(`0x${bytesToHex(bytes)}`);
}

export function formatCognitoTimestamp(date = new Date()): string {
  const dayName = DAYS[date.getUTCDay()];
  const monthName = MONTHS[date.getUTCMonth()];
  const day = date.getUTCDate();
  const hh = String(date.getUTCHours()).padStart(2, "0");
  const mm = String(date.getUTCMinutes()).padStart(2, "0");
  const ss = String(date.getUTCSeconds()).padStart(2, "0");
  const year = date.getUTCFullYear();
  return `${dayName} ${monthName} ${day} ${hh}:${mm}:${ss} UTC ${year}`;
}

async function cognitoRequest<T>(
  cfg: AuthConfig,
  action: string,
  payload: Record<string, unknown>
): Promise<T> {
  if (!cfg.region || !cfg.clientId) {
    throw new CognitoError(
      "ConfigMissing",
      "Cognito environment variables (VITE_COGNITO_USER_POOL_ID, VITE_COGNITO_CLIENT_ID) are not configured."
    );
  }

  const endpoint = `https://cognito-idp.${cfg.region}.amazonaws.com/`;
  const res = await fetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/x-amz-json-1.1",
      "X-Amz-Target": `AWSCognitoIdentityProviderService.${action}`,
    },
    body: JSON.stringify(payload),
  });

  const text = await res.text();
  let parsed: Record<string, unknown> = {};
  if (text) {
    try {
      parsed = JSON.parse(text) as Record<string, unknown>;
    } catch {
      parsed = { message: text };
    }
  }

  if (!res.ok) {
    const rawType = String(parsed.__type ?? parsed.code ?? "CognitoRequestError");
    const code = rawType.includes("#") ? rawType.split("#")[1] : rawType;
    const message =
      typeof parsed.message === "string" && parsed.message.trim()
        ? parsed.message.trim()
        : `Authentication request failed (${res.status}).`;
    throw new CognitoError(code, message);
  }

  return parsed as T;
}

interface AuthResponsePayload {
  ChallengeName?: string;
  Session?: string;
  ChallengeParameters?: Record<string, string>;
  AuthenticationResult?: {
    AccessToken?: string;
    IdToken?: string;
    RefreshToken?: string;
  };
}

function interpretAuthResponse(
  res: AuthResponsePayload,
  fallbackUsername: string
): SignInResult {
  if (res.AuthenticationResult?.AccessToken) {
    return {
      status: "authenticated",
      accessToken: res.AuthenticationResult.AccessToken,
      idToken: res.AuthenticationResult.IdToken,
      refreshToken: res.AuthenticationResult.RefreshToken,
    };
  }
  if (res.ChallengeName === "SOFTWARE_TOKEN_MFA" && res.Session) {
    return {
      status: "mfa_required",
      challengeName: "SOFTWARE_TOKEN_MFA",
      session: res.Session,
      username: res.ChallengeParameters?.USER_ID_FOR_SRP || fallbackUsername,
    };
  }
  if (res.ChallengeName === "NEW_PASSWORD_REQUIRED" && res.Session) {
    return {
      status: "new_password_required",
      challengeName: "NEW_PASSWORD_REQUIRED",
      session: res.Session,
      username: res.ChallengeParameters?.USER_ID_FOR_SRP || fallbackUsername,
    };
  }
  throw new CognitoError(
    res.ChallengeName || "UnsupportedChallenge",
    res.ChallengeName
      ? `Additional verification required (${res.ChallengeName}). Try the AWS Hosted UI link below.`
      : "Cognito did not return an access token."
  );
}

/**
 * Authenticate a user via Cognito USER_SRP_AUTH (SRP-6a zero-knowledge password proof).
 */
export async function cognitoSignInSrp(
  cfg: AuthConfig,
  email: string,
  password: string
): Promise<SignInResult> {
  const poolName = cfg.userPoolId.includes("_")
    ? cfg.userPoolId.split("_").slice(1).join("_")
    : cfg.userPoolId;
  if (!poolName) {
    throw new CognitoError("ConfigMissing", "VITE_COGNITO_USER_POOL_ID is not configured.");
  }

  // Generate ephemeral client keypair (a, A)
  let a = 0n;
  let A = 0n;
  do {
    a = mod(randomBigInt(128), N);
    A = modPow(G, a, N);
  } while (mod(A, N) === 0n);

  const initRes = await cognitoRequest<AuthResponsePayload>(cfg, "InitiateAuth", {
    AuthFlow: "USER_SRP_AUTH",
    ClientId: cfg.clientId,
    AuthParameters: {
      USERNAME: email.trim(),
      SRP_A: A.toString(16),
    },
  });

  if (initRes.AuthenticationResult?.AccessToken) {
    return interpretAuthResponse(initRes, email.trim());
  }

  if (initRes.ChallengeName !== "PASSWORD_VERIFIER" || !initRes.ChallengeParameters) {
    return interpretAuthResponse(initRes, email.trim());
  }

  const params = initRes.ChallengeParameters;
  const userIdForSrp = params.USER_ID_FOR_SRP;
  const challengeUsername = params.USERNAME || userIdForSrp || email.trim();
  const saltHex = params.SALT;
  const srpBHex = params.SRP_B;
  const secretBlock = params.SECRET_BLOCK;

  if (!userIdForSrp || !saltHex || !srpBHex || !secretBlock) {
    throw new CognitoError("InvalidChallenge", "Incomplete SRP challenge from Amazon Cognito.");
  }

  const B = BigInt(`0x${srpBHex}`);
  if (mod(B, N) === 0n) {
    throw new CognitoError("InvalidChallenge", "Invalid SRP_B parameter received from Cognito.");
  }

  // k = H(padHex(N) || padHex(g))
  const kHex = await sha256Hex(hexToBytes(padHex(N) + padHex(G)));
  const k = BigInt(`0x${kHex}`);

  // u = H(padHex(A) || padHex(B))
  const uHex = await sha256Hex(hexToBytes(padHex(A) + padHex(B)));
  const u = BigInt(`0x${uHex}`);
  if (u === 0n) {
    throw new CognitoError("InvalidChallenge", "Invalid SRP scrambling parameter.");
  }

  // x = H(padHex(salt) || H(poolName + userIdForSrp + ":" + password))
  const saltBig = BigInt(`0x${saltHex}`);
  const userPassHash = await sha256Hex(utf8(`${poolName}${userIdForSrp}:${password}`));
  const xHex = await sha256Hex(hexToBytes(padHex(saltBig) + userPassHash));
  const x = BigInt(`0x${xHex}`);

  // S = (B - k * g^x)^(a + u * x) mod N
  const gx = modPow(G, x, N);
  const kgx = mod(k * gx, N);
  const base = mod(B - kgx, N);
  const exponent = a + u * x;
  const S = modPow(base, exponent, N);

  // HKDF-SHA256(ikm = padHex(S), salt = padHex(u), info = "Caldera Derived Key", len = 16)
  const prk = await hmacSha256(hexToBytes(padHex(u)), hexToBytes(padHex(S)));
  const info = concatBytes(utf8("Caldera Derived Key"), new Uint8Array([1]));
  const hkdfKey = (await hmacSha256(prk, info)).slice(0, 16);

  const timestamp = formatCognitoTimestamp();
  const signaturePayload = concatBytes(
    utf8(poolName),
    utf8(userIdForSrp),
    base64ToBytes(secretBlock),
    utf8(timestamp)
  );
  const signature = bytesToBase64(await hmacSha256(hkdfKey, signaturePayload));

  const verifyRes = await cognitoRequest<AuthResponsePayload>(cfg, "RespondToAuthChallenge", {
    ClientId: cfg.clientId,
    ChallengeName: "PASSWORD_VERIFIER",
    ChallengeResponses: {
      TIMESTAMP: timestamp,
      USERNAME: challengeUsername,
      PASSWORD_CLAIM_SECRET_BLOCK: secretBlock,
      PASSWORD_CLAIM_SIGNATURE: signature,
    },
  });

  return interpretAuthResponse(verifyRes, challengeUsername);
}

export async function cognitoRespondMfa(
  cfg: AuthConfig,
  username: string,
  session: string,
  totpCode: string
): Promise<SignInResult> {
  const res = await cognitoRequest<AuthResponsePayload>(cfg, "RespondToAuthChallenge", {
    ClientId: cfg.clientId,
    ChallengeName: "SOFTWARE_TOKEN_MFA",
    Session: session,
    ChallengeResponses: {
      USERNAME: username,
      SOFTWARE_TOKEN_MFA_CODE: totpCode.trim(),
    },
  });
  return interpretAuthResponse(res, username);
}

export async function cognitoRespondNewPassword(
  cfg: AuthConfig,
  username: string,
  session: string,
  newPassword: string
): Promise<SignInResult> {
  const res = await cognitoRequest<AuthResponsePayload>(cfg, "RespondToAuthChallenge", {
    ClientId: cfg.clientId,
    ChallengeName: "NEW_PASSWORD_REQUIRED",
    Session: session,
    ChallengeResponses: {
      USERNAME: username,
      NEW_PASSWORD: newPassword,
    },
  });
  return interpretAuthResponse(res, username);
}

export async function cognitoSignUp(
  cfg: AuthConfig,
  email: string,
  password: string
): Promise<SignUpResult> {
  const trimmedEmail = email.trim();
  const res = await cognitoRequest<{
    UserConfirmed?: boolean;
    CodeDeliveryDetails?: { Destination?: string };
  }>(cfg, "SignUp", {
    ClientId: cfg.clientId,
    Username: trimmedEmail,
    Password: password,
    UserAttributes: [{ Name: "email", Value: trimmedEmail }],
  });
  return {
    userConfirmed: Boolean(res.UserConfirmed),
    codeDeliveryDestination: res.CodeDeliveryDetails?.Destination,
  };
}

export async function cognitoConfirmSignUp(
  cfg: AuthConfig,
  email: string,
  confirmationCode: string
): Promise<void> {
  await cognitoRequest(cfg, "ConfirmSignUp", {
    ClientId: cfg.clientId,
    Username: email.trim(),
    ConfirmationCode: confirmationCode.trim(),
  });
}

export async function cognitoResendConfirmationCode(
  cfg: AuthConfig,
  email: string
): Promise<void> {
  await cognitoRequest(cfg, "ResendConfirmationCode", {
    ClientId: cfg.clientId,
    Username: email.trim(),
  });
}

export async function cognitoForgotPassword(
  cfg: AuthConfig,
  email: string
): Promise<ForgotPasswordResult> {
  const res = await cognitoRequest<{
    CodeDeliveryDetails?: { Destination?: string };
  }>(cfg, "ForgotPassword", {
    ClientId: cfg.clientId,
    Username: email.trim(),
  });
  return {
    codeDeliveryDestination: res.CodeDeliveryDetails?.Destination,
  };
}

export async function cognitoConfirmForgotPassword(
  cfg: AuthConfig,
  email: string,
  confirmationCode: string,
  newPassword: string
): Promise<void> {
  await cognitoRequest(cfg, "ConfirmForgotPassword", {
    ClientId: cfg.clientId,
    Username: email.trim(),
    ConfirmationCode: confirmationCode.trim(),
    Password: newPassword,
  });
}

export async function cognitoRefreshSession(
  cfg: AuthConfig,
  refreshToken: string
): Promise<{ accessToken: string; idToken?: string }> {
  const res = await cognitoRequest<AuthResponsePayload>(cfg, "InitiateAuth", {
    AuthFlow: "REFRESH_TOKEN_AUTH",
    ClientId: cfg.clientId,
    AuthParameters: {
      REFRESH_TOKEN: refreshToken,
    },
  });
  const accessToken = res.AuthenticationResult?.AccessToken;
  if (!accessToken) {
    throw new CognitoError("NotAuthorizedException", "Cognito did not return a refreshed access token.");
  }
  return {
    accessToken,
    idToken: res.AuthenticationResult?.IdToken,
  };
}

export async function cognitoGlobalSignOut(
  cfg: AuthConfig,
  accessToken: string | null
): Promise<void> {
  if (!accessToken || !cfg.region || !cfg.clientId) return;
  try {
    await cognitoRequest(cfg, "GlobalSignOut", { AccessToken: accessToken });
  } catch {
    // Best-effort token revocation; local session is always cleared
  }
}

export interface CognitoUserProfile {
  username: string;
  sub: string;
  email: string;
  emailVerified: boolean;
}

export interface AttributeUpdateResult {
  codeDeliveryDestination?: string;
}

export async function cognitoGetUser(
  cfg: AuthConfig,
  accessToken: string
): Promise<CognitoUserProfile> {
  const res = await cognitoRequest<{
    Username?: string;
    UserAttributes?: Array<{ Name?: string; Value?: string }>;
  }>(cfg, "GetUser", {
    AccessToken: accessToken,
  });

  const attrs = new Map<string, string>();
  for (const attr of res.UserAttributes ?? []) {
    if (attr.Name && typeof attr.Value === "string") {
      attrs.set(attr.Name, attr.Value);
    }
  }

  return {
    username: res.Username ?? "",
    sub: attrs.get("sub") ?? "",
    email: attrs.get("email") ?? "",
    emailVerified: attrs.get("email_verified") === "true",
  };
}

export async function cognitoUpdateEmail(
  cfg: AuthConfig,
  accessToken: string,
  newEmail: string
): Promise<AttributeUpdateResult> {
  const res = await cognitoRequest<{
    CodeDeliveryDetailsList?: Array<{ Destination?: string; AttributeName?: string }>;
  }>(cfg, "UpdateUserAttributes", {
    AccessToken: accessToken,
    UserAttributes: [{ Name: "email", Value: newEmail.trim() }],
  });
  return {
    codeDeliveryDestination: res.CodeDeliveryDetailsList?.[0]?.Destination,
  };
}

export async function cognitoVerifyEmailAttribute(
  cfg: AuthConfig,
  accessToken: string,
  verificationCode: string
): Promise<void> {
  await cognitoRequest(cfg, "VerifyUserAttribute", {
    AccessToken: accessToken,
    AttributeName: "email",
    Code: verificationCode.trim(),
  });
}

export async function cognitoGetEmailVerificationCode(
  cfg: AuthConfig,
  accessToken: string
): Promise<AttributeUpdateResult> {
  const res = await cognitoRequest<{
    CodeDeliveryDetails?: { Destination?: string };
  }>(cfg, "GetUserAttributeVerificationCode", {
    AccessToken: accessToken,
    AttributeName: "email",
  });
  return {
    codeDeliveryDestination: res.CodeDeliveryDetails?.Destination,
  };
}

export async function cognitoChangePassword(
  cfg: AuthConfig,
  accessToken: string,
  previousPassword: string,
  proposedPassword: string
): Promise<void> {
  await cognitoRequest(cfg, "ChangePassword", {
    AccessToken: accessToken,
    PreviousPassword: previousPassword,
    ProposedPassword: proposedPassword,
  });
}

export async function cognitoDeleteUser(
  cfg: AuthConfig,
  accessToken: string
): Promise<void> {
  await cognitoRequest(cfg, "DeleteUser", {
    AccessToken: accessToken,
  });
}

