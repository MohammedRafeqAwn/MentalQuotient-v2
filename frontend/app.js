const API_URL = "http://127.0.0.1:8001/predict";
const SESSION_KEY = "mq_v2_session";
const LANG_KEY = "mq_v2_lang";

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

const TRANSLATIONS = {
  en: {
    welcome_banner:
      "Welcome to MentalQuotient AI Platform — Intelligent Teen Depression Screening & Psychological Decision Support System",
    ai_doctor_title: "AI Clinical Decision Support",
    ai_doctor_desc:
      "Analyzing 12 behavioral, sleep, and psychological biomarkers using an Entropy Decision Tree model.",
    metric_acc: "Accuracy",
    metric_auc: "ROC-AUC",
    metric_records: "Records",
    login_subtitle: "Sign in to start a clinical screening session",
    label_name: "Practitioner / Student Name",
    placeholder_name: "e.g., Dr. Sarah Jenkins",
    label_role: "Session Role",
    role_counselor: "School Counselor",
    role_researcher: "Clinical Researcher",
    role_student: "Student Self-Check",
    btn_enter: "Enter Platform",
    btn_demo: "Quick Demo Access (Guest)",
    tab_screening: "Clinical Screening",
    tab_analytics: "Model Analytics & Artifacts",
    btn_exit: "Exit",
    screen_heading: "Teen Lifestyle & Mental Health Assessment",
    screen_subheading:
      "Enter the 12 behavioral and psychological indicators below to evaluate depression risk and generate targeted interventions.",
    btn_healthy: "Load Healthy Sample",
    btn_high_risk: "Load High-Risk Sample",
    card_a_title: "1. Demographics & Academic Profile",
    lbl_age: "Age (13 – 19)",
    lbl_gender: "Gender",
    opt_female: "Female",
    opt_male: "Male",
    lbl_gpa: "Academic GPA (2.0 – 4.0)",
    card_b_title: "2. Digital & Social Media Usage",
    lbl_sm_hours: "Daily Social Media Hours (1.0 – 8.0)",
    lbl_platform: "Primary Platform",
    lbl_screen_sleep: "Screen Time Before Sleep (0.5 – 3.0 hrs)",
    lbl_social: "Offline Social Interaction",
    opt_high: "High",
    opt_medium: "Medium",
    opt_low: "Low",
    card_c_title: "3. Sleep, Activity & Psychological Scales",
    lbl_sleep: "Sleep Hours / Night (4.0 – 9.0)",
    lbl_activity: "Daily Physical Activity (0.0 – 2.0 hrs)",
    lbl_stress: "Stress Level (1–10)",
    lbl_anxiety: "Anxiety Level (1–10)",
    lbl_addiction: "Addiction Level (1–10)",
    btn_run: "Run AI Assessment",
    btn_running: "Running AI Model...",
    report_title: "Diagnostic Screening Report",
    btn_print: "Print Report",
    prob_label: "Estimated Depression Risk Probability",
    risk_heading: "Identified Risk Factors",
    rec_heading: "Personalized Recommendations",
    history_title: "Current Session Screening Log",
    btn_clear: "Clear Log",
    th_time: "Time",
    th_demo: "Age / Gender",
    th_sleep: "Sleep",
    th_sm: "Social Media",
    th_prob: "Risk Probability",
    th_status: "Classification",
    analytics_heading: "Model Evaluation & Exploratory Data Analysis",
    analytics_subheading:
      "Visual artifacts generated directly from src/eda.py and src/train.py across 2,400 records.",
    err_conn: "Connection failed. Ensure FastAPI (Uvicorn) is running on port 8001.",
    toggle_label: "🌐 English ⇄ عربي",
  },
  ar: {
    welcome_banner:
      "أهلاً وسهلاً بكم في منصة طبيب الذكاء الاصطناعي (MentalQuotient AI) — نظام التشخيص الذكي وتحليل الصحة النفسية للمراهقين",
    ai_doctor_title: "نظام دعم القرار الطبي بالذكاء الاصطناعي",
    ai_doctor_desc:
      "تحليل 12 مؤشراً سلوكياً ونفسياً وساعات النوم باستخدام خوارزمية شجرة القرار المحسّنة (Entropy Decision Tree).",
    metric_acc: "دقة النموذج",
    metric_auc: "مؤشر ROC-AUC",
    metric_records: "سجل تدريبي",
    login_subtitle: "سجّل الدخول لبدء جلسة الفحص والتقييم الذكي",
    label_name: "اسم المرشد النفسي / الطالب",
    placeholder_name: "مثال: د. سارة أحمد",
    label_role: "صفة المستخدم في الجلسة",
    role_counselor: "مرشد نفسي مدرسي",
    role_researcher: "باحث إكلينيكي",
    role_student: "فحص ذاتي للطالب",
    btn_enter: "دخول المنصة",
    btn_demo: "دخول تجريبي سريع (زائر)",
    tab_screening: "الفحص السريري الذكي",
    tab_analytics: "تحليلات النموذج والرسوم",
    btn_exit: "خروج",
    screen_heading: "تقييم نمط الحياة والصحة النفسية للمراهقين",
    screen_subheading:
      "أدخل المؤشرات السلوكية والنفسية الـ 12 أدناه لتقييم احتمالية الاكتئاب وتوليد توصيات وقائية مخصصة.",
    btn_healthy: "تعبئة حالة مستقرة",
    btn_high_risk: "تعبئة حالة عالية الخطورة",
    card_a_title: "1. البيانات الشخصية والأداء الأكاديمي",
    lbl_age: "العمر (13 – 19 سنة)",
    lbl_gender: "الجنس",
    opt_female: "أنثى",
    opt_male: "ذكر",
    lbl_gpa: "المعدل الدراسي التراكمي (2.0 – 4.0)",
    card_b_title: "2. استخدام وسائل التواصل الاجتماعي",
    lbl_sm_hours: "ساعات التواصل الاجتماعي يومياً (1.0 – 8.0)",
    lbl_platform: "المنصة الأكثر استخداماً",
    lbl_screen_sleep: "استخدام الشاشة قبل النوم (0.5 – 3.0 ساعة)",
    lbl_social: "التفاعل الاجتماعي الواقعي",
    opt_high: "مرتفع",
    opt_medium: "متوسط",
    opt_low: "منخفض",
    card_c_title: "3. النوم والنشاط البدني والمقاييس النفسية",
    lbl_sleep: "ساعات النوم ليلاً (4.0 – 9.0)",
    lbl_activity: "النشاط البدني اليومي (0.0 – 2.0 ساعة)",
    lbl_stress: "مستوى التوتر (1–10)",
    lbl_anxiety: "مستوى القلق (1–10)",
    lbl_addiction: "مستوى التعلق بالمنصات (1–10)",
    btn_run: "بدء التحليل بالذكاء الاصطناعي",
    btn_running: "جاري التحليل...",
    report_title: "تقرير التقييم التشخيصي",
    btn_print: "طباعة التقرير",
    prob_label: "نسبة احتمالية خطر الاكتئاب المقدّرة",
    risk_heading: "عوامل الخطر المكتشفة",
    rec_heading: "التوصيات الوقائية المخصصة",
    history_title: "سجل فحوصات الجلسة الحالية",
    btn_clear: "مسح السجل",
    th_time: "الوقت",
    th_demo: "العمر / الجنس",
    th_sleep: "النوم",
    th_sm: "التواصل الاجتماعي",
    th_prob: "نسبة الاحتمالية",
    th_status: "التصنيف",
    analytics_heading: "تقييم النموذج والتحليل الاستكشافي للبيانات",
    analytics_subheading:
      "الرسوم البيانية المستخرجة مباشرة من ملفات التدريب والتحليل عبر 2,400 سجل.",
    err_conn: "تعذر الاتصال بالسيرفر. تأكد من تشغيل Uvicorn على البوابة 8001.",
    toggle_label: "🌐 العربية ⇄ EN",
  },
};

let currentLang = localStorage.getItem(LANG_KEY) || "en";

document.addEventListener("DOMContentLoaded", () => {
  initLanguage();
  initAuth();
  initTabs();
  initAssessmentForm();
});

/* 1. Bilingual Language Switcher (EN / AR) */
function initLanguage() {
  applyLanguage(currentLang);

  const toggleHandler = () => {
    currentLang = currentLang === "en" ? "ar" : "en";
    localStorage.setItem(LANG_KEY, currentLang);
    applyLanguage(currentLang);
  };

  document.getElementById("langToggleAuth").addEventListener("click", toggleHandler);
  document.getElementById("langToggleApp").addEventListener("click", toggleHandler);
}

function applyLanguage(lang) {
  const dict = TRANSLATIONS[lang] || TRANSLATIONS.en;
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) {
      el.textContent = dict[key];
    }
  });

  document.getElementById("userName").placeholder = dict.placeholder_name;
  document.getElementById("langToggleAuth").textContent = dict.toggle_label;
  document.getElementById("langToggleApp").textContent = dict.toggle_label;
}

/* 2. Session & Access Gate */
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
    const guestName = currentLang === "ar" ? "مرشد زائر" : "Guest Counselor";
    const guestRole = currentLang === "ar" ? "جلسة تجريبية" : "Demo Session";
    saveAndEnter(guestName, guestRole);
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


/* 3. Navigation Tabs */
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

/* 4. Assessment Form & Backend Integration */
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
  const isGuest = !saved.name || saved.name === "Guest Counselor" || saved.name === "مرشد زائر";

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
}س

async function requestPrediction(payload) {
  const dict = TRANSLATIONS[currentLang] || TRANSLATIONS.en;
  const submitBtn = document.getElementById("submitBtn");
  const errorBox = document.getElementById("errorBox");

  errorBox.classList.add("hidden");
  submitBtn.disabled = true;
  submitBtn.textContent = dict.btn_running;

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
    showError(dict.err_conn);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = dict.btn_run;
  }
}

/* 5. Report & History Rendering (XSS-Safe DOM APIs) */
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