import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import {
  AdminUserRecord,
  demoteAdminUser,
  grantAdminByEmail,
  listAdminUsers,
  promoteUserToAdmin,
} from "../lib/api";
import { formatTimeShort } from "../lib/observabilityDescriptions";

interface Props {
  accessToken: string | null;
  currentUserId?: string;
}

const SOURCE_LABELS: Record<AdminUserRecord["admin_source"], string> = {
  cognito_group: "Cognito admin group",
  role_store: "Admin Role Store + Cognito",
  bootstrap_env: "Bootstrap Env (ADMIN_EMAILS)",
  local_dev: "Local Dev Mode",
  none: "Standard User",
};

export function AdminUsersPanel({ accessToken, currentUserId }: Props) {
  const [users, setUsers] = useState<AdminUserRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState<"all" | "admins" | "users">("all");
  const [busyUserId, setBusyUserId] = useState<string | null>(null);
  const [grantEmail, setGrantEmail] = useState("");
  const [grantingEmail, setGrantingEmail] = useState(false);

  const loadUsers = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const items = await listAdminUsers(accessToken);
      setUsers(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load user directory.");
    } finally {
      setLoading(false);
    }
  }, [accessToken]);

  useEffect(() => {
    void loadUsers();
  }, [loadUsers]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return users.filter((u) => {
      if (roleFilter === "admins" && !u.is_admin) return false;
      if (roleFilter === "users" && u.is_admin) return false;
      if (!q) return true;
      return `${u.email} ${u.user_id} ${u.username} ${u.status} ${u.admin_source}`
        .toLowerCase()
        .includes(q);
    });
  }, [users, search, roleFilter]);

  const adminCount = useMemo(() => users.filter((u) => u.is_admin).length, [users]);

  async function handlePromote(user: AdminUserRecord) {
    setBusyUserId(user.user_id);
    setError(null);
    setNotice(null);
    try {
      await promoteUserToAdmin(user.user_id, accessToken);
      setNotice(`Upgraded ${user.email || user.user_id} to Admin.`);
      await loadUsers();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upgrade user.");
    } finally {
      setBusyUserId(null);
    }
  }

  async function handleDemote(user: AdminUserRecord) {
    setBusyUserId(user.user_id);
    setError(null);
    setNotice(null);
    try {
      await demoteAdminUser(user.user_id, accessToken);
      setNotice(`Revoked Admin access for ${user.email || user.user_id}.`);
      await loadUsers();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to revoke admin access.");
    } finally {
      setBusyUserId(null);
    }
  }

  async function handleGrantByEmail(e: FormEvent) {
    e.preventDefault();
    const cleaned = grantEmail.trim();
    if (!cleaned) return;
    setGrantingEmail(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await grantAdminByEmail(cleaned, accessToken);
      setGrantEmail("");
      setNotice(`Granted Admin access to ${updated.email || cleaned}.`);
      await loadUsers();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to grant admin by email.");
    } finally {
      setGrantingEmail(false);
    }
  }

  return (
    <div className="admin-users-page">
      <div className="admin-section-header">
        <div>
          <span className="admin-kicker">Access Control · Cognito &amp; Admin Role Store</span>
          <h2>Users &amp; Admin Privileges</h2>
          <p className="muted">
            Upgrade normal users to admins or revoke admin privileges. Changes take effect
            immediately via the BFF Role Store and sync to the Amazon Cognito <code>admin</code>{" "}
            group. Standard users never see the Admin Console or any admin routes.
          </p>
        </div>
        <div className="admin-header-actions">
          <button
            type="button"
            className="btn secondary"
            onClick={() => void loadUsers()}
            disabled={loading}
          >
            {loading ? "Refreshing…" : "Refresh Directory"}
          </button>
        </div>
      </div>

      {error && (
        <div className="banner-error" role="alert">
          <span>{error}</span>
        </div>
      )}
      {notice && (
        <div className="admin-notice-banner" role="status">
          <span>{notice}</span>
        </div>
      )}

      {/* Pre-authorize or promote by email */}
      <form className="admin-grant-form" onSubmit={(e) => void handleGrantByEmail(e)}>
        <div className="admin-grant-form-copy">
          <strong>Grant Admin by Email</strong>
          <span className="muted">
            Upgrades an existing account immediately, or pre-authorizes an email before first sign-in.
          </span>
        </div>
        <div className="admin-grant-form-controls">
          <input
            type="email"
            required
            placeholder="colleague@example.com"
            value={grantEmail}
            onChange={(e) => setGrantEmail(e.target.value)}
            className="loop-search-input"
          />
          <button type="submit" className="btn primary" disabled={grantingEmail}>
            {grantingEmail ? "Granting…" : "Grant Admin"}
          </button>
        </div>
      </form>

      {/* Filter Toolbar */}
      <div className="admin-users-toolbar">
        <div className="seg-group" role="tablist" aria-label="Filter users by role">
          <button
            type="button"
            className={roleFilter === "all" ? "seg-btn active" : "seg-btn"}
            onClick={() => setRoleFilter("all")}
          >
            All ({users.length})
          </button>
          <button
            type="button"
            className={roleFilter === "admins" ? "seg-btn active" : "seg-btn"}
            onClick={() => setRoleFilter("admins")}
          >
            Admins ({adminCount})
          </button>
          <button
            type="button"
            className={roleFilter === "users" ? "seg-btn active" : "seg-btn"}
            onClick={() => setRoleFilter("users")}
          >
            Standard Users ({users.length - adminCount})
          </button>
        </div>
        <input
          type="search"
          className="loop-search-input"
          placeholder="Search by email or user ID…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>

      {/* Directory Table */}
      <div className="admin-table-wrap">
        <table className="admin-table">
          <thead>
            <tr>
              <th>User</th>
              <th>Role</th>
              <th>Status</th>
              <th>Source / Audit</th>
              <th>Activity</th>
              <th style={{ textAlign: "right" }}>Action</th>
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={6} className="muted" style={{ textAlign: "center", padding: "28px" }}>
                  {loading ? "Loading users…" : "No matching users found."}
                </td>
              </tr>
            ) : (
              filtered.map((user) => {
                const isSelf = Boolean(currentUserId && user.user_id === currentUserId);
                const busy = busyUserId === user.user_id;
                return (
                  <tr key={user.user_id}>
                    <td>
                      <strong>{user.email || "(no email)"}</strong>
                      {isSelf && <span className="admin-self-badge">You</span>}
                      <div className="muted">
                        <code>{user.user_id}</code>
                      </div>
                    </td>
                    <td>
                      <span className={user.is_admin ? "admin-role-pill is-admin" : "admin-role-pill"}>
                        {user.is_admin ? "Admin" : "Member"}
                      </span>
                    </td>
                    <td>
                      <code>{user.status}</code>
                    </td>
                    <td>
                      <div>{SOURCE_LABELS[user.admin_source]}</div>
                      {user.granted_by && (
                        <div className="muted">by {user.granted_by}</div>
                      )}
                    </td>
                    <td className="muted">
                      {user.last_seen_at_ms
                        ? `Seen ${formatTimeShort(user.last_seen_at_ms)}`
                        : user.created_at_ms
                          ? `Joined ${formatTimeShort(user.created_at_ms)}`
                          : "—"}
                    </td>
                    <td style={{ textAlign: "right" }}>
                      {user.is_admin ? (
                        <button
                          type="button"
                          className="btn secondary"
                          disabled={busy || !user.can_demote}
                          title={
                            !user.can_demote
                              ? isSelf
                                ? "You cannot revoke your own admin access"
                                : user.admin_source === "bootstrap_env"
                                  ? "Managed by ADMIN_EMAILS environment config"
                                  : "Cannot revoke the last remaining admin"
                              : "Revoke admin privileges"
                          }
                          onClick={() => void handleDemote(user)}
                        >
                          {busy ? "Updating…" : "Revoke Admin"}
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn primary"
                          disabled={busy}
                          onClick={() => void handlePromote(user)}
                        >
                          {busy ? "Upgrading…" : "Upgrade to Admin"}
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
