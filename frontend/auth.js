/*
  Front-end authentication, connected to the FastAPI backend.
  POST /signup and POST /login return a token that is kept in localStorage and sent
  with every /predict request. The backend is what actually enforces access.

  <body data-page="protected">  -> login required (index.html)
  <body data-page="guest">      -> only for signed-out users (login / signup)
  <body data-page="public">     -> open to everyone (about.html)
*/
(function () {
  const API_BASE = location.pathname.startsWith("/app/") ? location.origin : "http://127.0.0.1:8000";
  const SESSION_KEY = "fnd_session";

  function readSession() {
    try {
      const s = JSON.parse(localStorage.getItem(SESSION_KEY));
      if (!s || !s.token) return null;
      const payload = JSON.parse(atob(s.token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/")));
      if (payload.exp * 1000 < Date.now()) {
        localStorage.removeItem(SESSION_KEY);
        return null;
      }
      return s;
    } catch (_) {
      localStorage.removeItem(SESSION_KEY);
      return null;
    }
  }

  function logout() {
    localStorage.removeItem(SESSION_KEY);
    location.replace("login.html");
  }

  async function request(path, body) {
    let res;
    try {
      res = await fetch(API_BASE + path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch (_) {
      throw new Error("Unable to connect to the server. Make sure the backend is running.");
    }
    let data = null;
    try { data = await res.json(); } catch (_) { /* non-JSON reply */ }
    if (!res.ok) {
      let detail = data && data.detail;
      if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
      throw new Error(detail || "Something went wrong (" + res.status + ").");
    }
    localStorage.setItem(
      SESSION_KEY,
      JSON.stringify({ token: data.token, name: data.user.name, email: data.user.email })
    );
  }

  // Shared with script.js
  // Only send an invalidation event. Each tab fetches its own authenticated data.
  const updates = typeof BroadcastChannel === "function" ? new BroadcastChannel("fnd-history") : null;
  window.FND = {
    historyChanged: () => updates?.postMessage("changed"),
    onHistoryChange: callback => updates?.addEventListener("message", callback),
    api: API_BASE,
    token: () => (readSession() || {}).token || null,
    logout,
  };

  window.addEventListener("storage", (event) => {
    if (event.key === SESSION_KEY || event.key === null) location.reload();
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) location.reload();
  });

  /* ---------- Route guard (runs before the page paints) ---------- */
  const mode = document.body.dataset.page || "public";
  const user = readSession();
  if (mode === "protected" && !user) { location.replace("login.html"); return; }
  if (mode === "guest" && user) { location.replace("index.html"); return; }

  document.addEventListener("DOMContentLoaded", () => {
    /* Nav: show account controls */
    const slot = document.getElementById("authSlot");
    if (slot) {
      if (user) {
        const dashboard = document.createElement("a");
        dashboard.className = "nav-link";
        dashboard.href = "analytics.html";
        dashboard.textContent = "Analytics";
        if (location.pathname.endsWith("analytics.html")) dashboard.classList.add("active");
        slot.insertAdjacentElement("beforebegin", dashboard);
        const historyLink = document.createElement("a");
        historyLink.className = "nav-link";
        historyLink.href = "history.html";
        historyLink.textContent = "History";
        if (location.pathname.endsWith("history.html")) historyLink.classList.add("active");
        slot.insertAdjacentElement("beforebegin", historyLink);
        slot.innerHTML = '<span class="user-chip"></span><button type="button" class="btn-ghost" id="logoutBtn">Log out</button>';
        slot.querySelector(".user-chip").textContent = user.name;
        document.getElementById("logoutBtn").addEventListener("click", logout);
      } else {
        slot.innerHTML = '<a class="btn-ghost" href="login.html">Log in</a><a class="btn-solid" href="signup.html">Sign up</a>';
      }
    }
    const welcome = document.getElementById("welcome");
    if (welcome && user) welcome.textContent = "Welcome back, " + user.name.split(" ")[0] + ".";

    /* Forms */
    const showError = (form, msg) => {
      const box = form.querySelector(".error");
      box.textContent = msg;
      box.hidden = false;
    };
    const busy = (form, state, label) => {
      const btn = form.querySelector("button[type=submit]");
      btn.disabled = state;
      btn.querySelector(".label").textContent = state ? "Please wait..." : label;
    };

    document.querySelectorAll(".password-toggle").forEach((toggle) => {
      toggle.addEventListener("click", () => {
        const input = document.getElementById(toggle.getAttribute("aria-controls"));
        if (!input) return;
        const show = input.type === "password";
        input.type = show ? "text" : "password";
        toggle.setAttribute("aria-label", (show ? "Hide " : "Show ") + (input.name === "confirm" ? "confirm password" : "password"));
        toggle.setAttribute("aria-pressed", String(show));
      });
    });

    const loginForm = document.getElementById("loginForm");
    if (loginForm) {
      loginForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        loginForm.querySelector(".error").hidden = true;
        busy(loginForm, true, "Log in");
        try {
          await request("/login", { email: loginForm.email.value, password: loginForm.password.value });
          location.replace("index.html");
        } catch (err) {
          showError(loginForm, err.message);
          busy(loginForm, false, "Log in");
        }
      });
    }

    const signupForm = document.getElementById("signupForm");
    if (signupForm) {
      signupForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const f = signupForm;
        f.querySelector(".error").hidden = true;
        if (f.fullname.value.trim().length < 2) return showError(f, "Enter your full name.");
        if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(f.email.value.trim())) return showError(f, "Enter a valid email address.");
        if (f.password.value.length < 8) return showError(f, "Use a password with at least 8 characters.");
        if (f.password.value !== f.confirm.value) return showError(f, "The two passwords do not match.");
        busy(f, true, "Create account");
        try {
          await request("/signup", { name: f.fullname.value, email: f.email.value, password: f.password.value });
          location.replace("index.html");
        } catch (err) {
          showError(f, err.message);
          busy(f, false, "Create account");
        }
      });
    }
  });
})();
