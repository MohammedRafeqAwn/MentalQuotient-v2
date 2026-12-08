const API_URL = "http://127.0.0.1:8001/predict";
const SESSION_KEY = "mq_v2_session";

const PRESETS = {
  healthy: {
    age: 15,
    gender: "male",
    daily_social_media_hours: 2.5,
    platform_usage: "Instagram",
    sleep_hours: 8.0,
    screen_time_before_sleep: 0.5,
    academic_performance: 3.6,
    physical_activity: 1.5,
    social_interaction_level: "high",
    stress_level: 3,
    anxiety_level: 2,
    addiction_level: 3,
  },
  high_risk: {
    age: 17,
    gender: "female",
    daily_social_media_hours: 6.5,
    platform_usage: "TikTok",
    sleep_hours: 5.0,
    screen_time_before_sleep: 2.0,
    academic_performance: 2.8,
    physical_activity: 0.5,
    social_interaction_level: "low",
    stress_level: 8,
    anxiety_level: 8,
    addiction_level: 7,
  },
};

document.addEventListener("DOMContentLoaded", () => {
  initAuth();
  initTabs();
  initAssessmentForm();
});

/* 1. Session & Access Gate */
function initAuth() {
  const loginForm = document.getElementById("loginForm");
  const demoBtn = document.getElementById("demoLoginBtn");
  const logoutBtn = document.getElementById("logoutBtn");

  const savedSession = sessionStorage.getItem(SESSION_KEY);
  if (savedSession) {
    const user = JSON.parse(savedSession);
    enterPlatform(user.name, user.role);
  }

  loginForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const nameInput = document.getElementById("userName").value.trim();
    const roleSelect = document.getElementById("userRole");
    const roleText = roleSelect.options[roleSelect.selectedIndex].text;
    if (!nameInput) return;

    saveAndEnter(nameInput, roleText);
  });

  demoBtn.addEventListener("click", () => {
    saveAndEnter("Guest Counselor", "Demo Session");
  });

  logoutBtn.addEventListener("click", () => {
    sessionStorage.removeItem(SESSION_KEY);
    document.getElementById("appShell").classList.add("hidden");
    document.getElementById("authGate").classList.remove("hidden");
  });

  window.addEventListener("popstate", () => {
    sessionStorage.removeItem(SESSION_KEY);
    document.getElementById("appShell").classList.add("hidden");
    document.getElementById("authGate").classList.remove("hidden");
  });
}

function saveAndEnter(name, role) {
  sessionStorage.setItem(SESSION_KEY, JSON.stringify({ name, role }));
  enterPlatform(name, role);
}

function enterPlatform(name, role) {
  document.getElementById("displayUserName").textContent = name;
  document.getElementById("displayUserRole").textContent = role;
  document.getElementById("authGate").classList.add("hidden");
  document.getElementById("appShell").classList.remove("hidden");

  if (window.location.hash !== "#platform") {
    history.pushState({ view: "platform" }, "", "#platform");
  }
}

/* 2. Navigation Tabs */
function initTabs() {
  const tabButtons = document.querySelectorAll(".tab-btn");
  const sections = document.querySelectorAll(".view-section");

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabButtons.forEach((b) => b.classList.remove("active"));
      sections.forEach((sec) => sec.classList.add("hidden"));

      btn.classList.add("active");
      const targetId = btn.getAttribute("data-target");
      document.getElementById(targetId).classList.remove("hidden");
    });
  });
}

/* 3. Assessment Form & Backend Integration */
function initAssessmentForm() {
  const form = document.getElementById("assessmentForm");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = collectFormData(form);
    await requestPrediction(payload);
  });

  clearHistoryBtn.addEventListener("click", () => {
    document.getElementById("historyBody").innerHTML = "";
    document.getElementById("historySection").classList.add("hidden");
  });
}

function collectFormData(formElement) {
  const raw = new FormData(formElement);
  const saved = JSON.parse(sessionStorage.getItem(SESSION_KEY) || "{}");
  const isGuest = !saved.name || saved.name === "Guest Counselor";

  return {
    age: Number(raw.get("age")),
    gender: raw.get("gender"),
    daily_social_media_hours: Number(raw.get("daily_social_media_hours")),
    platform_usage: raw.get("platform_usage"),
    sleep_hours: Number(raw.get("sleep_hours")),
    screen_time_before_sleep: Number(raw.get("screen_time_before_sleep")),
    academic_performance: Number(raw.get("academic_performance")),
    physical_activity: Number(raw.get("physical_activity")),
    social_interaction_level: raw.get("social_interaction_level"),
    stress_level: Number(raw.get("stress_level")),
    anxiety_level: Number(raw.get("anxiety_level")),
    addiction_level: Number(raw.get("addiction_level")),
    user_name: isGuest ? null : saved.name,
  };
}

async function requestPrediction(payload) {
  const submitBtn = document.getElementById("submitBtn");
  const errorBox = document.getElementById("errorBox");

  errorBox.classList.add("hidden");
  submitBtn.disabled = true;
  submitBtn.textContent = "Running AI Model...";

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      throw new Error(`API Error: ${response.status}`);
    }

    const result = await response.json();
    renderReport(result);
    appendHistoryRow(payload, result);
  } catch (error) {
    showError("Connection failed. Ensure FastAPI (Uvicorn) is running on port 8001.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Run AI Assessment";
  }
}

/* 4. Report & History Rendering (XSS-Safe DOM APIs) */
function renderReport(data) {
  const isDepressed = data.prediction === 1;
  const resultCard = document.getElementById("resultCard");
  const badge = document.getElementById("statusBadge");
  const probBar = document.getElementById("probBar");

  resultCard.classList.remove("hidden");
  document.getElementById("reportTimestamp").textContent = `Generated at ${new Date().toLocaleTimeString()}`;

  badge.textContent = data.status;
  badge.className = `badge ${isDepressed ? "badge-danger" : "badge-safe"}`;

  document.getElementById("probText").textContent = `${data.depression_probability}%`;
  probBar.style.width = `${data.depression_probability}%`;
  probBar.style.backgroundColor = isDepressed ? "var(--danger)" : "var(--safe)";

  populateList("riskList", data.risk_factors, "No significant lifestyle risk factors detected.");
  populateList("recList", data.recommendations, "Maintain your current healthy routine.");

  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function populateList(elementId, items, emptyFallback) {
  const listEl = document.getElementById(elementId);
  listEl.innerHTML = "";

  const entries = items && items.length > 0 ? items : [emptyFallback];
  entries.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    listEl.appendChild(li);
  });
}

function appendHistoryRow(payload, result) {
  const historySection = document.getElementById("historySection");
  const tbody = document.getElementById("historyBody");
  const isDepressed = result.prediction === 1;

  historySection.classList.remove("hidden");

  const tr = document.createElement("tr");
  const cells = [
    new Date().toLocaleTimeString(),
    `${payload.age} yrs / ${payload.gender}`,
    `${payload.sleep_hours} hrs`,
    `${payload.daily_social_media_hours} hrs`,
    `${result.depression_probability}%`,
  ];

  cells.forEach((val) => {
    const td = document.createElement("td");
    td.textContent = val;
    tr.appendChild(td);
  });

  const statusTd = document.createElement("td");
  const badge = document.createElement("span");
  badge.className = `badge ${isDepressed ? "badge-danger" : "badge-safe"}`;
  badge.textContent = isDepressed ? "High Risk" : "Low Risk";
  statusTd.appendChild(badge);
  tr.appendChild(statusTd);

  tbody.prepend(tr);
}

function showError(message) {
  document.getElementById("resultCard").classList.add("hidden");
  const errorBox = document.getElementById("errorBox");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function fillPreset(type) {
  const selected = PRESETS[type];
  if (!selected) return;

  Object.entries(selected).forEach(([key, val]) => {
    const input = document.getElementById(key);
    if (input) input.value = val;
  });

  document.getElementById("stressOut").textContent = selected.stress_level;
  document.getElementById("anxietyOut").textContent = selected.anxiety_level;
  document.getElementById("addictionOut").textContent = selected.addiction_level;
}