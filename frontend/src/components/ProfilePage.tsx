import { FormEvent, useCallback, useEffect, useState } from "react";
import { getAuthConfig, isDirectCognitoConfigured } from "../lib/auth";
import {
  CognitoError,
  CognitoUserProfile,
  cognitoChangePassword,
  cognitoDeleteUser,
  cognitoGetEmailVerificationCode,
  cognitoGetUser,
  cognitoUpdateEmail,
  cognitoVerifyEmailAttribute,
} from "../lib/cognitoIdp";

interface ProfilePageProps {
  accessToken: string | null;
  onBack: () => void;
  onSignOut: () => void;
  onRequireSignIn?: () => void;
  onBeforeDeleteAccount?: () => Promise<void>;
  onAccountDeleted: () => void;
  deleteDataNotice?: string;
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

export function ProfilePage({
  accessToken,
  onBack,
  onSignOut,
  onRequireSignIn,
  onBeforeDeleteAccount,
  onAccountDeleted,
  deleteDataNotice,
}: ProfilePageProps) {
  const cfg = getAuthConfig();
  const directReady = isDirectCognitoConfigured();

  const [profile, setProfile] = useState<CognitoUserProfile | null>(null);
  const [loadingProfile, setLoadingProfile] = useState(false);
  const [profileError, setProfileError] = useState<string | null>(null);
  const [needsReauth, setNeedsReauth] = useState(false);

  // Change Email state
  const [newEmail, setNewEmail] = useState("");
  const [pendingEmail, setPendingEmail] = useState<string | null>(null);
  const [emailCodeDestination, setEmailCodeDestination] = useState<string | null>(null);
  const [emailCode, setEmailCode] = useState("");
  const [emailBusy, setEmailBusy] = useState(false);
  const [emailError, setEmailError] = useState<string | null>(null);
  const [emailNotice, setEmailNotice] = useState<string | null>(null);

  // Change Password state
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPasswords, setShowPasswords] = useState(false);
  const [passwordBusy, setPasswordBusy] = useState(false);
  const [passwordError, setPasswordError] = useState<string | null>(null);
  const [passwordNotice, setPasswordNotice] = useState<string | null>(null);

  // Delete Account state
  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false);
  const [deleteConfirmText, setDeleteConfirmText] = useState("");
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const loadProfile = useCallback(async () => {
    if (!accessToken || !directReady) return;
    setLoadingProfile(true);
    setProfileError(null);
    setNeedsReauth(false);
    try {
      const user = await cognitoGetUser(cfg, accessToken);
      setProfile(user);
    } catch (err) {
      if (err instanceof CognitoError && err.code === "NotAuthorizedException") {
        setNeedsReauth(true);
        setProfileError(
          "Your current session token does not have permission to manage account settings. Please sign in again."
        );
      } else {
        setProfileError(err instanceof Error ? err.message : "Failed to load account profile.");
      }
    } finally {
      setLoadingProfile(false);
    }
  }, [accessToken, cfg.clientId, cfg.region, directReady]);

  useEffect(() => {
    void loadProfile();
  }, [loadProfile]);

  const pwChecks = evaluatePassword(newPassword);

  async function handleRequestEmailChange(e: FormEvent) {
    e.preventDefault();
    if (!accessToken || emailBusy) return;
    const trimmed = newEmail.trim();
    if (!trimmed) return;

    setEmailError(null);
    setEmailNotice(null);

    if (profile?.email && trimmed.toLowerCase() === profile.email.toLowerCase()) {
      setEmailError("Enter a different email address than your current one.");
      return;
    }

    setEmailBusy(true);
    try {
      const res = await cognitoUpdateEmail(cfg, accessToken, trimmed);
      setPendingEmail(trimmed);
      setEmailCode("");
      setEmailCodeDestination(res.codeDeliveryDestination ?? trimmed);
      setEmailNotice(
        res.codeDeliveryDestination
          ? `Verification code sent to ${res.codeDeliveryDestination}. Enter it below to complete the email change.`
          : `Verification code sent to ${trimmed}. Enter it below to complete the email change.`
      );
    } catch (err) {
      setEmailError(err instanceof Error ? err.message : "Could not update email address.");
    } finally {
      setEmailBusy(false);
    }
  }

  async function handleVerifyEmailCode(e: FormEvent) {
    e.preventDefault();
    if (!accessToken || !emailCode.trim() || emailBusy) return;
    setEmailError(null);
    setEmailNotice(null);
    setEmailBusy(true);
    try {
      await cognitoVerifyEmailAttribute(cfg, accessToken, emailCode);
      setPendingEmail(null);
      setEmailCodeDestination(null);
      setEmailCode("");
      setNewEmail("");
      await loadProfile();
      setEmailNotice("Email address verified and updated.");
    } catch (err) {
      setEmailError(err instanceof Error ? err.message : "Invalid verification code.");
    } finally {
      setEmailBusy(false);
    }
  }

  async function handleResendEmailCode() {
    if (!accessToken || emailBusy) return;
    setEmailError(null);
    setEmailNotice(null);
    setEmailBusy(true);
    try {
      if (pendingEmail) {
        const res = await cognitoUpdateEmail(cfg, accessToken, pendingEmail);
        setEmailNotice(
          res.codeDeliveryDestination
            ? `A fresh verification code was sent to ${res.codeDeliveryDestination}.`
            : `A fresh verification code was sent to ${pendingEmail}.`
        );
      } else {
        const res = await cognitoGetEmailVerificationCode(cfg, accessToken);
        setEmailNotice(
          res.codeDeliveryDestination
            ? `A fresh verification code was sent to ${res.codeDeliveryDestination}.`
            : "A fresh verification code was sent to your email address."
        );
      }
    } catch (err) {
      setEmailError(err instanceof Error ? err.message : "Could not resend verification code.");
    } finally {
      setEmailBusy(false);
    }
  }

  async function handleChangePassword(e: FormEvent) {
    e.preventDefault();
    if (!accessToken || !currentPassword || !newPassword || passwordBusy) return;
    setPasswordError(null);
    setPasswordNotice(null);

    if (!isPasswordValid(pwChecks)) {
      setPasswordError("New password must satisfy all password policy requirements below.");
      return;
    }
    if (newPassword !== confirmPassword) {
      setPasswordError("New passwords do not match.");
      return;
    }
    if (newPassword === currentPassword) {
      setPasswordError("New password must be different from your current password.");
      return;
    }

    setPasswordBusy(true);
    try {
      await cognitoChangePassword(cfg, accessToken, currentPassword, newPassword);
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
      setPasswordNotice("Password updated successfully.");
    } catch (err) {
      setPasswordError(err instanceof Error ? err.message : "Could not change password.");
    } finally {
      setPasswordBusy(false);
    }
  }

  async function handleDeleteAccount(e: FormEvent) {
    e.preventDefault();
    if (!accessToken || deleteBusy) return;
    if (deleteConfirmText.trim().toUpperCase() !== "DELETE") {
      setDeleteError('Type DELETE to confirm permanent account deletion.');
      return;
    }

    setDeleteError(null);
    setDeleteBusy(true);
    try {
      if (onBeforeDeleteAccount) {
        await onBeforeDeleteAccount();
      }
      await cognitoDeleteUser(cfg, accessToken);
      onAccountDeleted();
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : "Could not delete account.");
      setDeleteBusy(false);
    }
  }

  const showEmailVerifyForm = Boolean(pendingEmail) || (profile !== null && !profile.emailVerified);
  const actionsDisabled = !accessToken || !directReady || needsReauth;

  return (
    <main className="profile-page" aria-label="Account profile and security settings">
      <div className="profile-shell">
        <div className="profile-header">
          <div className="profile-header-copy">
            <span className="profile-kicker">Account &amp; Security</span>
            <h2 className="profile-title">Profile Settings</h2>
            <p className="profile-subtitle">
              Manage your email address, password, and account lifecycle directly with Amazon
              Cognito.
            </p>
          </div>
          <div className="profile-header-actions">
            <button
              id="btn-profile-back"
              type="button"
              className="profile-btn-secondary"
              onClick={onBack}
            >
              ← Back
            </button>
            {accessToken && (
              <button
                id="btn-profile-signout"
                type="button"
                className="profile-btn-secondary"
                onClick={onSignOut}
              >
                Sign out
              </button>
            )}
          </div>
        </div>

        {!directReady && (
          <div className="profile-notice info" role="status">
            Amazon Cognito environment variables (<code>VITE_COGNITO_USER_POOL_ID</code>,{" "}
            <code>VITE_COGNITO_CLIENT_ID</code>) are not configured in this local environment.
            Account management actions require an active Cognito session.
          </div>
        )}

        {directReady && !accessToken && (
          <div className="profile-notice info" role="status">
            <span>Sign in to view and manage your account settings.</span>
            {onRequireSignIn && (
              <button
                type="button"
                className="profile-inline-btn"
                onClick={onRequireSignIn}
              >
                Sign in →
              </button>
            )}
          </div>
        )}

        {profileError && (
          <div className="profile-notice error" role="alert">
            <span>{profileError}</span>
            {needsReauth && (
              <button
                type="button"
                className="profile-inline-btn"
                onClick={onSignOut}
              >
                Sign in again →
              </button>
            )}
          </div>
        )}

        {/* Account Overview */}
        <section className="profile-card" aria-labelledby="profile-overview-heading">
          <div className="profile-card-head">
            <div>
              <span className="profile-section-num">01</span>
              <h3 id="profile-overview-heading">Account Overview</h3>
            </div>
            {profile && (
              <span
                className={
                  profile.emailVerified ? "profile-status-pill verified" : "profile-status-pill pending"
                }
              >
                {profile.emailVerified ? "Email Verified" : "Verification Pending"}
              </span>
            )}
          </div>

          {loadingProfile && !profile ? (
            <p className="profile-muted">Loading account details from Amazon Cognito...</p>
          ) : profile ? (
            <dl className="profile-meta-grid">
              <div className="profile-meta-item">
                <dt>Email Address</dt>
                <dd id="profile-current-email">{profile.email || "—"}</dd>
              </div>
              <div className="profile-meta-item">
                <dt>Account ID (sub)</dt>
                <dd className="profile-mono">{profile.sub || profile.username || "—"}</dd>
              </div>
            </dl>
          ) : (
            <p className="profile-muted">
              {directReady && accessToken
                ? "Account details are currently unavailable."
                : "No active Cognito session."}
            </p>
          )}
        </section>

        {/* Change Email */}
        <section className="profile-card" aria-labelledby="profile-email-heading">
          <div className="profile-card-head">
            <div>
              <span className="profile-section-num">02</span>
              <h3 id="profile-email-heading">Change Email Address</h3>
            </div>
          </div>
          <p className="profile-card-desc">
            A six-digit verification code will be sent to your new email address. Your existing
            verified email stays active until you confirm the code.
          </p>

          {emailNotice && (
            <div className="profile-notice success" role="status">
              {emailNotice}
            </div>
          )}
          {emailError && (
            <div className="profile-notice error" role="alert">
              {emailError}
            </div>
          )}

          {showEmailVerifyForm ? (
            <form className="profile-form" onSubmit={handleVerifyEmailCode}>
              <div className="profile-field">
                <div className="profile-field-row">
                  <label htmlFor="profile-email-code">
                    Verification Code{" "}
                    {emailCodeDestination ? `(${emailCodeDestination})` : ""}
                  </label>
                  <button
                    type="button"
                    className="profile-inline-link"
                    onClick={() => void handleResendEmailCode()}
                    disabled={emailBusy || actionsDisabled}
                  >
                    Resend code
                  </button>
                </div>
                <input
                  id="profile-email-code"
                  type="text"
                  inputMode="numeric"
                  autoComplete="one-time-code"
                  className="profile-line-input profile-code-input"
                  placeholder="123456"
                  value={emailCode}
                  onChange={(e) => setEmailCode(e.target.value)}
                  disabled={emailBusy || actionsDisabled}
                  required
                />
              </div>

              <div className="profile-form-actions">
                <button
                  id="btn-verify-new-email"
                  type="submit"
                  className="profile-btn-primary"
                  disabled={emailBusy || actionsDisabled || !emailCode.trim()}
                >
                  {emailBusy ? "Verifying..." : "Confirm New Email"}
                </button>
                {pendingEmail && (
                  <button
                    type="button"
                    className="profile-btn-secondary"
                    disabled={emailBusy}
                    onClick={() => {
                      setPendingEmail(null);
                      setEmailCodeDestination(null);
                      setEmailCode("");
                      setEmailError(null);
                      setEmailNotice(null);
                    }}
                  >
                    Cancel
                  </button>
                )}
              </div>
            </form>
          ) : (
            <form className="profile-form" onSubmit={handleRequestEmailChange}>
              <div className="profile-field">
                <label htmlFor="profile-new-email">New Email Address</label>
                <input
                  id="profile-new-email"
                  type="email"
                  autoComplete="email"
                  className="profile-line-input"
                  placeholder="new-email@domain.com"
                  value={newEmail}
                  onChange={(e) => setNewEmail(e.target.value)}
                  disabled={emailBusy || actionsDisabled}
                  required
                />
              </div>
              <div className="profile-form-actions">
                <button
                  id="btn-change-email"
                  type="submit"
                  className="profile-btn-primary"
                  disabled={emailBusy || actionsDisabled || !newEmail.trim()}
                >
                  {emailBusy ? "Sending code..." : "Send Verification Code"}
                </button>
              </div>
            </form>
          )}
        </section>

        {/* Change Password */}
        <section className="profile-card" aria-labelledby="profile-password-heading">
          <div className="profile-card-head">
            <div>
              <span className="profile-section-num">03</span>
              <h3 id="profile-password-heading">Change Password</h3>
            </div>
            <button
              type="button"
              className="profile-inline-link"
              onClick={() => setShowPasswords((v) => !v)}
            >
              {showPasswords ? "Hide passwords" : "Show passwords"}
            </button>
          </div>
          <p className="profile-card-desc">
            Update your Cognito password. New passwords must meet the pool security policy.
          </p>

          {passwordNotice && (
            <div className="profile-notice success" role="status">
              {passwordNotice}
            </div>
          )}
          {passwordError && (
            <div className="profile-notice error" role="alert">
              {passwordError}
            </div>
          )}

          <form className="profile-form" onSubmit={handleChangePassword}>
            <div className="profile-field">
              <label htmlFor="profile-current-password">Current Password</label>
              <input
                id="profile-current-password"
                type={showPasswords ? "text" : "password"}
                autoComplete="current-password"
                className="profile-line-input"
                placeholder="Enter current password"
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
                disabled={passwordBusy || actionsDisabled}
                required
              />
            </div>

            <div className="profile-password-grid">
              <div className="profile-field">
                <label htmlFor="profile-new-password">New Password</label>
                <input
                  id="profile-new-password"
                  type={showPasswords ? "text" : "password"}
                  autoComplete="new-password"
                  className="profile-line-input"
                  placeholder="Minimum 12 characters"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  disabled={passwordBusy || actionsDisabled}
                  required
                />
              </div>

              <div className="profile-field">
                <label htmlFor="profile-confirm-password">Confirm New Password</label>
                <input
                  id="profile-confirm-password"
                  type={showPasswords ? "text" : "password"}
                  autoComplete="new-password"
                  className="profile-line-input"
                  placeholder="Re-enter new password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  disabled={passwordBusy || actionsDisabled}
                  required
                />
              </div>
            </div>

            <ul className="profile-pw-rules" aria-label="Password policy">
              <li className={pwChecks.length ? "met" : ""}>12+ characters</li>
              <li className={pwChecks.upper ? "met" : ""}>Uppercase</li>
              <li className={pwChecks.lower ? "met" : ""}>Lowercase</li>
              <li className={pwChecks.digit ? "met" : ""}>Number</li>
              <li className={pwChecks.symbol ? "met" : ""}>Symbol</li>
            </ul>

            <div className="profile-form-actions">
              <button
                id="btn-change-password"
                type="submit"
                className="profile-btn-primary"
                disabled={
                  passwordBusy ||
                  actionsDisabled ||
                  !currentPassword ||
                  !newPassword ||
                  !confirmPassword
                }
              >
                {passwordBusy ? "Updating password..." : "Update Password"}
              </button>
            </div>
          </form>
        </section>

        {/* Danger Zone — Delete Account */}
        <section className="profile-card danger" aria-labelledby="profile-delete-heading">
          <div className="profile-card-head">
            <div>
              <span className="profile-section-num danger">04</span>
              <h3 id="profile-delete-heading">Delete Account</h3>
            </div>
          </div>
          <p className="profile-card-desc">
            {deleteDataNotice ??
              "Permanently delete your Amazon Cognito account and revoke all active sessions. This action cannot be undone."}
          </p>

          {deleteError && (
            <div className="profile-notice error" role="alert">
              {deleteError}
            </div>
          )}

          {!confirmDeleteOpen ? (
            <div className="profile-form-actions">
              <button
                id="btn-open-delete-account"
                type="button"
                className="profile-btn-danger-outline"
                disabled={actionsDisabled}
                onClick={() => {
                  setDeleteError(null);
                  setDeleteConfirmText("");
                  setConfirmDeleteOpen(true);
                }}
              >
                Delete Account
              </button>
            </div>
          ) : (
            <form className="profile-form" onSubmit={handleDeleteAccount}>
              <div className="profile-field">
                <label htmlFor="profile-delete-confirm">
                  Type <code>DELETE</code> to confirm permanent account deletion
                </label>
                <input
                  id="profile-delete-confirm"
                  type="text"
                  autoComplete="off"
                  className="profile-line-input"
                  placeholder="DELETE"
                  value={deleteConfirmText}
                  onChange={(e) => setDeleteConfirmText(e.target.value)}
                  disabled={deleteBusy || actionsDisabled}
                  required
                />
              </div>

              <div className="profile-form-actions">
                <button
                  id="btn-confirm-delete-account"
                  type="submit"
                  className="profile-btn-danger"
                  disabled={
                    deleteBusy ||
                    actionsDisabled ||
                    deleteConfirmText.trim().toUpperCase() !== "DELETE"
                  }
                >
                  {deleteBusy ? "Deleting account..." : "Permanently Delete Account"}
                </button>
                <button
                  id="btn-cancel-delete-account"
                  type="button"
                  className="profile-btn-secondary"
                  disabled={deleteBusy}
                  onClick={() => {
                    setConfirmDeleteOpen(false);
                    setDeleteConfirmText("");
                    setDeleteError(null);
                  }}
                >
                  Cancel
                </button>
              </div>
            </form>
          )}
        </section>
      </div>
    </main>
  );
}
