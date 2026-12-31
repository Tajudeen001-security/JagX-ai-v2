/** Sign in / create account for the local-first JagX workspace. */

import { useState } from "react";
import { api, setToken } from "../api";
import type { User } from "../types";
import "./AuthView.css";

export function AuthView({ onAuthed }: { onAuthed: (u: User) => void }) {
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const normalizedEmail = email.trim().toLowerCase();
      const res = mode === "signup"
        ? await api.signup(normalizedEmail, password)
        : await api.login(normalizedEmail, password);
      setToken(res.token);
      onAuthed(res.user);
    } catch (err) {
      setError((err as Error).message || "JagX could not complete sign-in. Please try again.");
    } finally {
      setBusy(false);
    }
  };

  const switchMode = () => {
    setMode((current) => current === "login" ? "signup" : "login");
    setError("");
  };

  return (
    <main className="auth-wrap auth-premium">
      <div className="auth-layout">
        <section className="auth-story" aria-label="About JagX AI">
          <div className="auth-brand-lockup">
            <div className="auth-brand-mark">JX</div>
            <div className="auth-brand-name">JagX AI<span>BY JAGX &amp; JRILICENSE</span></div>
          </div>

          <div className="auth-story-copy">
            <span className="auth-eyebrow">INTELLIGENCE, IN YOUR HANDS</span>
            <h1>Bring your hardest work.</h1>
            <p>One focused space to think, research, create, build and move complex ideas forward.</p>
          </div>

          <div className="auth-feature-grid">
            <div className="auth-feature"><span>01</span><div><strong>Plan and build</strong><small>Turn big goals into practical steps.</small></div></div>
            <div className="auth-feature"><span>02</span><div><strong>Use your tools</strong><small>Keep code, files and workflows close.</small></div></div>
            <div className="auth-feature"><span>03</span><div><strong>Keep your context</strong><small>Private conversations and persistent memory.</small></div></div>
          </div>

          <div className="auth-story-footer"><span className="auth-live-dot" /> LOCAL-FIRST WORKSPACE <span className="auth-footer-separator">/</span> YOUR WORK, YOUR CONTROL</div>
        </section>

        <section className="auth-form-side" aria-labelledby="auth-title">
          <div className="auth-form-top"><span>YOUR JAGX WORKSPACE</span><span className="auth-lock">SECURE ACCESS</span></div>
          <div className="auth-form-intro">
            <div className="auth-form-kicker">{mode === "login" ? "WELCOME BACK" : "GET STARTED"}</div>
            <h2 id="auth-title">{mode === "login" ? "Sign in to JagX" : "Create your account"}</h2>
            <p>{mode === "login" ? "Pick up where your ideas left off." : "Set up your workspace and start creating."}</p>
          </div>

          <form className="auth-form" onSubmit={submit}>
            <div className="auth-field">
              <label htmlFor="email">Email address</label>
              <input
                id="email" type="email" inputMode="email" autoComplete="email" required
                value={email} onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com" disabled={busy}
              />
            </div>

            <div className="auth-field">
              <div className="auth-label-row"><label htmlFor="password">Password</label><span>{mode === "signup" ? "6 characters minimum" : "Your account password"}</span></div>
              <div className="auth-password-wrap">
                <input
                  id="password" type={showPassword ? "text" : "password"} required minLength={mode === "signup" ? 6 : undefined}
                  autoComplete={mode === "signup" ? "new-password" : "current-password"}
                  value={password} onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password" disabled={busy}
                />
                <button type="button" className="auth-show-password" onClick={() => setShowPassword((v) => !v)} aria-label={showPassword ? "Hide password" : "Show password"}>
                  {showPassword ? "HIDE" : "SHOW"}
                </button>
              </div>
            </div>

            {error && <div className="auth-error" role="alert">{error}</div>}

            <button className="auth-submit" type="submit" disabled={busy}>
              {busy ? <><span className="spinner" /> Connecting…</> : mode === "login" ? "Sign in to JagX" : "Create JagX account"}
              {!busy && <span aria-hidden="true">↗</span>}
            </button>
          </form>

          <div className="auth-switch-row">
            <span>{mode === "login" ? "New to JagX AI?" : "Already have an account?"}</span>
            <button type="button" onClick={switchMode}>{mode === "login" ? "Create an account" : "Sign in instead"}</button>
          </div>

          <div className="auth-disclaimer">Your account is protected by JagX authentication. Your AI model can run locally on your own machine.</div>
          <div className="auth-form-bottom"><span>JAGX AI · BY JAGX &amp; JRILICENSE</span><span>V13 WORKSPACE</span></div>
        </section>
      </div>
    </main>
  );
}
