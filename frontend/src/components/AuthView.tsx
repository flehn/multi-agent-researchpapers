import { FormEvent, useEffect, useState } from "react";
import {
  getAuthConfig,
  isCognitoConfigured,
  isDirectCognitoConfigured,
  startCognitoLogin,
  startCognitoSignup,
  storeAccessToken,
} from "../lib/auth";
import {
  CognitoError,
  cognitoConfirmForgotPassword,
  cognitoConfirmSignUp,
  cognitoForgotPassword,
  cognitoResendConfirmationCode,
  cognitoRespondMfa,
  cognitoRespondNewPassword,
  cognitoSignInSrp,
  cognitoSignUp,
} from "../lib/cognitoIdp";

export type AuthMode = "login" | "register" | "forgot_password";

type AuthStep =
  | "login"
  | "register"
  | "verify_email"
  | "forgot_request"
  | "forgot_confirm"
  | "mfa_totp"
  | "new_password";

interface AuthViewProps {
  mode: AuthMode;
  brandName: string;
  brandSubtitle: string;
  backdropImage?: string;
  onModeChange: (mode: AuthMode) => void;
  onAuthenticated: (accessToken: string) => void;
  onBack: () => void;
}

interface PasswordChecks {
  length: boolean;
  lower: boolean;
  upper: boolean;
  digit: boolean;
  symbol: boolean;
}

function evaluatePassword(pw: string): PasswordChecks {
  return {
    length: pw.length >= 12,
    lower: /[a-z]/.test(pw),
    upper: /[A-Z]/.test(pw),
    digit: /\d/.test(pw),
    symbol: /[^A-Za-z0-9]/.test(pw),
  };
}

function isPasswordValid(checks: PasswordChecks): boolean {
  return checks.length && checks.lower && checks.upper && checks.digit && checks.symbol;
}

export function AuthView({
  mode,
  brandName,
  brandSubtitle,
  backdropImage = "/images/auth-sanctuary.jpg",
  onModeChange,
  onAuthenticated,
  onBack,
}: AuthViewProps) {
  const [step, setStep] = useState<AuthStep>(() =>
    mode === "register" ? "register" : mode === "forgot_password" ? "forgot_request" : "login"
  );

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [code, setCode] = useState("");
  const [showPassword, setShowPassword] = useState(false);

  const [challengeSession, setChallengeSession] = useState("");
  const [challengeUsername, setChallengeUsername] = useState("");

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const directReady = isDirectCognitoConfigured();
  const hostedReady = isCognitoConfigured();
  const cfg = getAuthConfig();

  useEffect(() => {
    setError(null);
    setNotice(null);
    if (mode === "login") setStep("login");
    else if (mode === "register") setStep("register");
    else if (mode === "forgot_password") setStep("forgot_request");
  }, [mode]);

  const pwChecks = evaluatePassword(password);

  function switchMode(next: AuthMode) {
    setError(null);
    setNotice(null);
    setCode("");
    setPassword("");
    setConfirmPassword("");
    onModeChange(next);
  }

  async function handleLogin(e: FormEvent) {
    e.preventDefault();
    if (!email.trim() || !password || busy) return;
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      const result = await cognitoSignInSrp(cfg, email, password);
      if (result.status === "authenticated") {
        storeAccessToken(result.accessToken, result.refreshToken);
        onAuthenticated(result.accessToken);
        return;
      }
      if (result.status === "mfa_required") {
        setChallengeSession(result.session);
        setChallengeUsername(result.username);
        setCode("");
        setStep("mfa_totp");
        setNotice("Enter the 6-digit code from your authenticator app.");
        return;
      }
      if (result.status === "new_password_required") {
        setChallengeSession(result.session);
        setChallengeUsername(result.username);
        setPassword("");
        setConfirmPassword("");
        setStep("new_password");
        setNotice("Choose a permanent password to complete sign-in.");
      }
    } catch (err) {
      if (err instanceof CognitoError && err.code === "UserNotConfirmedException") {
        setStep("verify_email");
        setNotice("Your email address is not confirmed yet. Enter your verification code or resend one below.");
      } else {
        setError(err instanceof Error ? err.message : "Sign in failed.");
      }
    } finally {
      setBusy(false);
    }
  }

  async function handleRegister(e: FormEvent) {
    e.preventDefault();
    if (!email.trim() || !password || busy) return;
    setError(null);
    setNotice(null);

    if (!isPasswordValid(pwChecks)) {
      setError("Please satisfy all password requirements below.");
      return;
    }
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    setBusy(true);
    try {
      const res = await cognitoSignUp(cfg, email, password);
      if (res.userConfirmed) {
        const signIn = await cognitoSignInSrp(cfg, email, password);
        if (signIn.status === "authenticated") {
          storeAccessToken(signIn.accessToken, signIn.refreshToken);
          onAuthenticated(signIn.accessToken);
          return;
        }
        switchMode("login");
        setNotice("Account created. Please sign in.");
      } else {
        setCode("");
        setStep("verify_email");
        setNotice(
          res.codeDeliveryDestination
            ? `Verification code sent to ${res.codeDeliveryDestination}.`
            : "Verification code sent to your email address."
        );
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Registration failed.");
    } finally {
      setBusy(false);
    }
  }

  async function handleVerifyEmail(e: FormEvent) {
    e.preventDefault();
    if (!email.trim() || !code.trim() || busy) return;
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      await cognitoConfirmSignUp(cfg, email, code);
      if (password) {
        try {
          const signIn = await cognitoSignInSrp(cfg, email, password);
          if (signIn.status === "authenticated") {
            storeAccessToken(signIn.accessToken, signIn.refreshToken);
            onAuthenticated(signIn.accessToken);
            return;
          }
        } catch {
          // Fall back to login form with confirmation banner
        }
      }
      setStep("login");
      onModeChange("login");
      setNotice("Email verified. You can now sign in with your credentials.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Verification failed.");
    } finally {
      setBusy(false);
    }
  }

  async function handleResendCode() {
    if (!email.trim() || busy) {
      setError("Enter your email address first.");
      return;
    }
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      await cognitoResendConfirmationCode(cfg, email);
      setNotice("A fresh verification code has been sent to your email.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not resend code.");
    } finally {
      setBusy(false);
    }
  }

  async function handleForgotRequest(e: FormEvent) {
    e.preventDefault();
    if (!email.trim() || busy) return;
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      const res = await cognitoForgotPassword(cfg, email);
      setCode("");
      setPassword("");
      setConfirmPassword("");
      setStep("forgot_confirm");
      setNotice(
        res.codeDeliveryDestination
          ? `Reset code sent to ${res.codeDeliveryDestination}.`
          : "If an account exists for that email, a reset code has been dispatched."
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to initiate password reset.");
    } finally {
      setBusy(false);
    }
  }

  async function handleForgotConfirm(e: FormEvent) {
    e.preventDefault();
    if (!email.trim() || !code.trim() || !password || busy) return;
    setError(null);
    setNotice(null);

    if (!isPasswordValid(pwChecks)) {
      setError("Please satisfy all password requirements below.");
      return;
    }
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    setBusy(true);
    try {
      await cognitoConfirmForgotPassword(cfg, email, code, password);
      setStep("login");
      onModeChange("login");
      setConfirmPassword("");
      setCode("");
      setNotice("Password updated. Sign in with your new credentials.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not reset password.");
    } finally {
      setBusy(false);
    }
  }

  async function handleMfaSubmit(e: FormEvent) {
    e.preventDefault();
    if (!code.trim() || busy) return;
    setError(null);
    setBusy(true);
    try {
      const result = await cognitoRespondMfa(cfg, challengeUsername, challengeSession, code);
      if (result.status === "authenticated") {
        storeAccessToken(result.accessToken, result.refreshToken);
        onAuthenticated(result.accessToken);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid MFA code.");
    } finally {
      setBusy(false);
    }
  }

  async function handleNewPasswordSubmit(e: FormEvent) {
    e.preventDefault();
    if (!password || busy) return;
    setError(null);
    if (!isPasswordValid(pwChecks)) {
      setError("Please satisfy all password requirements below.");
      return;
    }
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }
    setBusy(true);
    try {
      const result = await cognitoRespondNewPassword(
        cfg,
        challengeUsername,
        challengeSession,
        password
      );
      if (result.status === "authenticated") {
        storeAccessToken(result.accessToken, result.refreshToken);
        onAuthenticated(result.accessToken);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update password.");
    } finally {
      setBusy(false);
    }
  }

  const editorialCopy: Record<
    AuthStep,
    { kicker: string; headlineTop: string; headlineItalic: string; body: string }
  > = {
    login: {
      kicker: "Amazon Cognito · SRP-6a Auth",
      headlineTop: "Welcome back.",
      headlineItalic: "Enter your private workspace.",
      body: "Zero-knowledge SRP authentication verified with RS256 JWKS tokens across CloudFront and Amazon Bedrock AgentCore.",
    },
    register: {
      kicker: "New Account · Email Verification",
      headlineTop: "Create account.",
      headlineItalic: "Begin with a quiet archive.",
      body: "Register with your email address to maintain private sessions, notebooks, and authenticated cloud API access.",
    },
    verify_email: {
      kicker: "Identity Confirmation",
      headlineTop: "Confirm email.",
      headlineItalic: "Enter your six-digit code.",
      body: "Check your inbox for the verification code dispatched by Amazon Cognito to activate your account.",
    },
    forgot_request: {
      kicker: "Account Recovery",
      headlineTop: "Restore access.",
      headlineItalic: "Reset your passphrase securely.",
      body: "We will send a one-time recovery code to your registered email address so you can set a new password.",
    },
    forgot_confirm: {
      kicker: "Set New Passphrase",
      headlineTop: "New credentials.",
      headlineItalic: "Complete your recovery.",
      body: "Enter the verification code sent to your email alongside a new password meeting the security policy.",
    },
    mfa_totp: {
      kicker: "Two-Factor Verification",
      headlineTop: "Authenticator.",
      headlineItalic: "Verify your TOTP code.",
      body: "Open your authenticator application and enter the current six-digit code to finish signing in.",
    },
    new_password: {
      kicker: "First Sign-In",
      headlineTop: "Set password.",
      headlineItalic: "Replace temporary credentials.",
      body: "Choose a permanent password that meets all security criteria before entering the workspace.",
    },
  };

  const activeCopy = editorialCopy[step];
  const activeTab: AuthMode =
    step === "register" || step === "verify_email"
      ? "register"
      : step === "forgot_request" || step === "forgot_confirm"
        ? "forgot_password"
        : "login";

  return (
    <div className="auth-screen">
      <img src={backdropImage} alt="" aria-hidden="true" className="auth-backdrop-img" />
      <div className="auth-backdrop-scrim" aria-hidden="true" />

      {/* Transparent Floating Top Navigation Menu */}
      <header className="auth-topbar">
        <button type="button" className="auth-brand-btn" onClick={onBack}>
          <span className="auth-brand-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none">
              <rect
                x="4"
                y="4"
                width="16"
                height="16"
                rx="1"
                stroke="currentColor"
                strokeWidth="1.4"
              />
              <path
                d="M9 15L15 9M15 9H10.5M15 9V13.5"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
          <span className="auth-brand-text">
            <strong>{brandName}</strong>
            <span>{brandSubtitle}</span>
          </span>
        </button>

        <nav className="auth-transparent-menu" aria-label="Authentication pages">
          <button
            id="auth-nav-login"
            type="button"
            className={activeTab === "login" ? "auth-menu-item active" : "auth-menu-item"}
            onClick={() => switchMode("login")}
          >
            Sign In
          </button>
          <button
            id="auth-nav-register"
            type="button"
            className={activeTab === "register" ? "auth-menu-item active" : "auth-menu-item"}
            onClick={() => switchMode("register")}
          >
            Register
          </button>
          <button
            id="auth-nav-forgot"
            type="button"
            className={activeTab === "forgot_password" ? "auth-menu-item active" : "auth-menu-item"}
            onClick={() => switchMode("forgot_password")}
          >
            Forgot Password
          </button>
        </nav>

        <button
          id="auth-back-workspace"
          type="button"
          className="auth-ghost-btn"
          onClick={onBack}
        >
          ← Workspace
        </button>
      </header>

      {/* Main Frosted Glass Architectural Auth Frame */}
      <main className="auth-stage">
        <div className="auth-glass-frame">
          {/* Left Transparent Smoked-Glass Editorial Showcase */}
          <section className="auth-editorial-pane" aria-label="Authentication overview">
            <div className="auth-editorial-top">
              <span className="auth-editorial-kicker">{activeCopy.kicker}</span>
              <h1 className="auth-editorial-title">
                {activeCopy.headlineTop}
                <br />
                <em>{activeCopy.headlineItalic}</em>
              </h1>
              <p className="auth-editorial-lead">{activeCopy.body}</p>
            </div>

            {/* Bottom Transparent Glass Action Menu */}
            <div className="auth-glass-actions">
              {activeTab === "login" ? (
                <>
                  <button
                    type="button"
                    className="auth-glass-action"
                    onClick={() => switchMode("register")}
                  >
                    <span>
                      <span className="auth-glass-action-title">Create Account</span>
                      <span className="auth-glass-action-sub">Register with email</span>
                    </span>
                    <span className="auth-glass-action-arrow" aria-hidden="true">
                      →
                    </span>
                  </button>
                  <button
                    type="button"
                    className="auth-glass-action"
                    onClick={() => switchMode("forgot_password")}
                  >
                    <span>
                      <span className="auth-glass-action-title">Forgot Password</span>
                      <span className="auth-glass-action-sub">Recover via email code</span>
                    </span>
                    <span className="auth-glass-action-arrow" aria-hidden="true">
                      →
                    </span>
                  </button>
                </>
              ) : activeTab === "register" ? (
                <>
                  <button
                    type="button"
                    className="auth-glass-action"
                    onClick={() => switchMode("login")}
                  >
                    <span>
                      <span className="auth-glass-action-title">Sign In</span>
                      <span className="auth-glass-action-sub">Use an existing account</span>
                    </span>
                    <span className="auth-glass-action-arrow" aria-hidden="true">
                      →
                    </span>
                  </button>
                  <button
                    type="button"
                    className="auth-glass-action"
                    onClick={() => {
                      setError(null);
                      setStep("verify_email");
                    }}
                  >
                    <span>
                      <span className="auth-glass-action-title">Have a Code?</span>
                      <span className="auth-glass-action-sub">Confirm your email address</span>
                    </span>
                    <span className="auth-glass-action-arrow" aria-hidden="true">
                      →
                    </span>
                  </button>
                </>
              ) : (
                <>
                  <button
                    type="button"
                    className="auth-glass-action"
                    onClick={() => switchMode("login")}
                  >
                    <span>
                      <span className="auth-glass-action-title">Back to Sign In</span>
                      <span className="auth-glass-action-sub">Return to credentials</span>
                    </span>
                    <span className="auth-glass-action-arrow" aria-hidden="true">
                      →
                    </span>
                  </button>
                  <button
                    type="button"
                    className="auth-glass-action"
                    onClick={() => switchMode("register")}
                  >
                    <span>
                      <span className="auth-glass-action-title">Create Account</span>
                      <span className="auth-glass-action-sub">Register a new profile</span>
                    </span>
                    <span className="auth-glass-action-arrow" aria-hidden="true">
                      →
                    </span>
                  </button>
                </>
              )}
            </div>
          </section>

          {/* Right Frosted Alabaster Form Sheet with Pure Black Bottom-Border Inputs */}
          <section className="auth-form-pane" aria-label="Authentication form">
            <div className="auth-form-tabs" role="tablist" aria-label="Auth mode">
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "login"}
                className={activeTab === "login" ? "auth-form-tab active" : "auth-form-tab"}
                onClick={() => switchMode("login")}
              >
                Sign In
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "register"}
                className={activeTab === "register" ? "auth-form-tab active" : "auth-form-tab"}
                onClick={() => switchMode("register")}
              >
                Register
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === "forgot_password"}
                className={
                  activeTab === "forgot_password" ? "auth-form-tab active" : "auth-form-tab"
                }
                onClick={() => switchMode("forgot_password")}
              >
                Reset
              </button>
            </div>

            {!directReady && (
              <div className="auth-notice info" role="status">
                Cognito environment variables (<code>VITE_COGNITO_USER_POOL_ID</code>,{" "}
                <code>VITE_COGNITO_CLIENT_ID</code>) are not configured in this local preview.
              </div>
            )}

            {notice && (
              <div className="auth-notice success" role="status">
                {notice}
              </div>
            )}

            {error && (
              <div className="auth-notice error" role="alert">
                {error}
              </div>
            )}

            {step === "login" && (
              <form className="auth-form" onSubmit={handleLogin}>
                <div className="auth-field">
                  <label htmlFor="auth-email">Email Address</label>
                  <input
                    id="auth-email"
                    type="email"
                    autoComplete="email"
                    className="auth-line-input"
                    placeholder="name@domain.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>

                <div className="auth-field">
                  <div className="auth-field-row">
                    <label htmlFor="auth-password">Password</label>
                    <button
                      type="button"
                      className="auth-inline-link"
                      onClick={() => switchMode("forgot_password")}
                    >
                      Forgot password?
                    </button>
                  </div>
                  <div className="auth-password-wrap">
                    <input
                      id="auth-password"
                      type={showPassword ? "text" : "password"}
                      autoComplete="current-password"
                      className="auth-line-input"
                      placeholder="Enter your password"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      disabled={busy}
                      required
                    />
                    <button
                      type="button"
                      className="auth-reveal-btn"
                      onClick={() => setShowPassword((v) => !v)}
                    >
                      {showPassword ? "Hide" : "Show"}
                    </button>
                  </div>
                </div>

                <button
                  id="btn-auth-submit"
                  type="submit"
                  className="auth-submit-btn"
                  disabled={busy || !email.trim() || !password}
                >
                  {busy ? "Signing in..." : "Sign In"}
                </button>
              </form>
            )}

            {step === "register" && (
              <form className="auth-form" onSubmit={handleRegister}>
                <div className="auth-field">
                  <label htmlFor="auth-reg-email">Email Address</label>
                  <input
                    id="auth-reg-email"
                    type="email"
                    autoComplete="email"
                    className="auth-line-input"
                    placeholder="name@domain.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>

                <div className="auth-field">
                  <label htmlFor="auth-reg-password">Password</label>
                  <div className="auth-password-wrap">
                    <input
                      id="auth-reg-password"
                      type={showPassword ? "text" : "password"}
                      autoComplete="new-password"
                      className="auth-line-input"
                      placeholder="Minimum 12 characters"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      disabled={busy}
                      required
                    />
                    <button
                      type="button"
                      className="auth-reveal-btn"
                      onClick={() => setShowPassword((v) => !v)}
                    >
                      {showPassword ? "Hide" : "Show"}
                    </button>
                  </div>
                </div>

                <div className="auth-field">
                  <label htmlFor="auth-reg-confirm">Confirm Password</label>
                  <input
                    id="auth-reg-confirm"
                    type={showPassword ? "text" : "password"}
                    autoComplete="new-password"
                    className="auth-line-input"
                    placeholder="Re-enter your password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>

                <ul className="auth-pw-rules" aria-label="Password policy">
                  <li className={pwChecks.length ? "met" : ""}>12+ characters</li>
                  <li className={pwChecks.upper ? "met" : ""}>Uppercase</li>
                  <li className={pwChecks.lower ? "met" : ""}>Lowercase</li>
                  <li className={pwChecks.digit ? "met" : ""}>Number</li>
                  <li className={pwChecks.symbol ? "met" : ""}>Symbol</li>
                </ul>

                <button
                  id="btn-auth-register"
                  type="submit"
                  className="auth-submit-btn"
                  disabled={busy || !email.trim() || !password || !confirmPassword}
                >
                  {busy ? "Creating account..." : "Create Account"}
                </button>
              </form>
            )}

            {step === "verify_email" && (
              <form className="auth-form" onSubmit={handleVerifyEmail}>
                <div className="auth-field">
                  <label htmlFor="auth-verify-email">Email Address</label>
                  <input
                    id="auth-verify-email"
                    type="email"
                    autoComplete="email"
                    className="auth-line-input"
                    placeholder="name@domain.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>

                <div className="auth-field">
                  <div className="auth-field-row">
                    <label htmlFor="auth-verify-code">Verification Code</label>
                    <button
                      type="button"
                      className="auth-inline-link"
                      onClick={() => void handleResendCode()}
                      disabled={busy}
                    >
                      Resend code
                    </button>
                  </div>
                  <input
                    id="auth-verify-code"
                    type="text"
                    inputMode="numeric"
                    autoComplete="one-time-code"
                    className="auth-line-input auth-code-input"
                    placeholder="000000"
                    value={code}
                    onChange={(e) => setCode(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>

                <button
                  id="btn-auth-verify"
                  type="submit"
                  className="auth-submit-btn"
                  disabled={busy || !email.trim() || !code.trim()}
                >
                  {busy ? "Verifying..." : "Verify & Continue"}
                </button>
              </form>
            )}

            {step === "forgot_request" && (
              <form className="auth-form" onSubmit={handleForgotRequest}>
                <div className="auth-field">
                  <label htmlFor="auth-forgot-email">Registered Email Address</label>
                  <input
                    id="auth-forgot-email"
                    type="email"
                    autoComplete="email"
                    className="auth-line-input"
                    placeholder="name@domain.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>

                <button
                  id="btn-auth-forgot-send"
                  type="submit"
                  className="auth-submit-btn"
                  disabled={busy || !email.trim()}
                >
                  {busy ? "Sending code..." : "Send Reset Code"}
                </button>

                <button
                  type="button"
                  className="auth-secondary-link"
                  onClick={() => {
                    setError(null);
                    setStep("forgot_confirm");
                  }}
                >
                  Already have a reset code? Enter it now →
                </button>
              </form>
            )}

            {step === "forgot_confirm" && (
              <form className="auth-form" onSubmit={handleForgotConfirm}>
                <div className="auth-field">
                  <label htmlFor="auth-reset-email">Email Address</label>
                  <input
                    id="auth-reset-email"
                    type="email"
                    autoComplete="email"
                    className="auth-line-input"
                    placeholder="name@domain.com"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>

                <div className="auth-field">
                  <label htmlFor="auth-reset-code">Reset Code</label>
                  <input
                    id="auth-reset-code"
                    type="text"
                    inputMode="numeric"
                    autoComplete="one-time-code"
                    className="auth-line-input auth-code-input"
                    placeholder="000000"
                    value={code}
                    onChange={(e) => setCode(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>

                <div className="auth-field">
                  <label htmlFor="auth-reset-password">New Password</label>
                  <div className="auth-password-wrap">
                    <input
                      id="auth-reset-password"
                      type={showPassword ? "text" : "password"}
                      autoComplete="new-password"
                      className="auth-line-input"
                      placeholder="Minimum 12 characters"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      disabled={busy}
                      required
                    />
                    <button
                      type="button"
                      className="auth-reveal-btn"
                      onClick={() => setShowPassword((v) => !v)}
                    >
                      {showPassword ? "Hide" : "Show"}
                    </button>
                  </div>
                </div>

                <div className="auth-field">
                  <label htmlFor="auth-reset-confirm">Confirm New Password</label>
                  <input
                    id="auth-reset-confirm"
                    type={showPassword ? "text" : "password"}
                    autoComplete="new-password"
                    className="auth-line-input"
                    placeholder="Re-enter new password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>

                <ul className="auth-pw-rules" aria-label="Password policy">
                  <li className={pwChecks.length ? "met" : ""}>12+ characters</li>
                  <li className={pwChecks.upper ? "met" : ""}>Uppercase</li>
                  <li className={pwChecks.lower ? "met" : ""}>Lowercase</li>
                  <li className={pwChecks.digit ? "met" : ""}>Number</li>
                  <li className={pwChecks.symbol ? "met" : ""}>Symbol</li>
                </ul>

                <button
                  id="btn-auth-reset-confirm"
                  type="submit"
                  className="auth-submit-btn"
                  disabled={busy || !email.trim() || !code.trim() || !password || !confirmPassword}
                >
                  {busy ? "Updating password..." : "Set New Password"}
                </button>
              </form>
            )}

            {step === "mfa_totp" && (
              <form className="auth-form" onSubmit={handleMfaSubmit}>
                <div className="auth-field">
                  <label htmlFor="auth-mfa-code">Authenticator Code</label>
                  <input
                    id="auth-mfa-code"
                    type="text"
                    inputMode="numeric"
                    autoComplete="one-time-code"
                    className="auth-line-input auth-code-input"
                    placeholder="000000"
                    value={code}
                    onChange={(e) => setCode(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>
                <button
                  type="submit"
                  className="auth-submit-btn"
                  disabled={busy || !code.trim()}
                >
                  {busy ? "Verifying..." : "Verify Code"}
                </button>
              </form>
            )}

            {step === "new_password" && (
              <form className="auth-form" onSubmit={handleNewPasswordSubmit}>
                <div className="auth-field">
                  <label htmlFor="auth-new-pw">New Password</label>
                  <input
                    id="auth-new-pw"
                    type={showPassword ? "text" : "password"}
                    autoComplete="new-password"
                    className="auth-line-input"
                    placeholder="Minimum 12 characters"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>
                <div className="auth-field">
                  <label htmlFor="auth-new-pw-confirm">Confirm Password</label>
                  <input
                    id="auth-new-pw-confirm"
                    type={showPassword ? "text" : "password"}
                    autoComplete="new-password"
                    className="auth-line-input"
                    placeholder="Re-enter new password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    disabled={busy}
                    required
                  />
                </div>
                <ul className="auth-pw-rules" aria-label="Password policy">
                  <li className={pwChecks.length ? "met" : ""}>12+ characters</li>
                  <li className={pwChecks.upper ? "met" : ""}>Uppercase</li>
                  <li className={pwChecks.lower ? "met" : ""}>Lowercase</li>
                  <li className={pwChecks.digit ? "met" : ""}>Number</li>
                  <li className={pwChecks.symbol ? "met" : ""}>Symbol</li>
                </ul>
                <button
                  type="submit"
                  className="auth-submit-btn"
                  disabled={busy || !password || !confirmPassword}
                >
                  {busy ? "Saving..." : "Update & Sign In"}
                </button>
              </form>
            )}

            <footer className="auth-form-footer">
              {hostedReady && (
                <button
                  type="button"
                  className="auth-hosted-link"
                  onClick={() =>
                    void (activeTab === "register" ? startCognitoSignup() : startCognitoLogin())
                  }
                >
                  Or continue with AWS Cognito Hosted UI ↗
                </button>
              )}
              <span className="auth-security-meta">
                Amazon Cognito · RS256 JWKS · {cfg.region}
              </span>
            </footer>
          </section>
        </div>
      </main>
    </div>
  );
}
