
import os
import re
import glob
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PhishShift | Message Risk Scanner",
                   page_icon="🛡️", layout="wide")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# FR-04: abstain when the phishing probability is inside this band
ABSTAIN_LOW = 35
ABSTAIN_HIGH = 65

TEAL = "#2dd4bf"
RED = "#ff6b6b"
AMBER = "#fbbf24"
# Set this to False when the project is finished and you want to show only the final pages
SHOW_CHECKLIST = False

PAGES = ["Home", "Scanner", "Results", "Robustness", "Safety"]
if SHOW_CHECKLIST:
    PAGES.append("Checklist")


# ------------------------------------------------------------------
# loading model and results
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    folder = os.path.join(ROOT, "models")
    if not os.path.isdir(folder):
        return None
    files = sorted(n for n in os.listdir(folder) if n.endswith(".joblib") or n.endswith(".pkl"))
    if "phishshift_model.joblib" in files:       # the best model saved by train_models.py
        files.remove("phishshift_model.joblib")
        files.insert(0, "phishshift_model.joblib")
    for name in files:
        try:
            m = joblib.load(os.path.join(folder, name))
            if hasattr(m, "predict_proba"):
                return m
        except Exception:
            pass
    return None


def load_results():
    """Returns (dataframe, error message). One of them is always None."""
    path = os.path.join(ROOT, "reports", "results_table.csv")
    if not os.path.exists(path):
        return None, "reports/results_table.csv was not found. Run evaluate.py first, then refresh this page."
    try:
        return pd.read_csv(path), None
    except Exception as e:
        return None, "results_table.csv exists but could not be read: " + str(e)


model = load_model()


# ------------------------------------------------------------------
# css - full width, dark teal theme
# ------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {font-family:'Inter', sans-serif;}
.stApp {background:
  radial-gradient(900px 420px at 15% -5%, rgba(45,212,191,0.30), transparent 65%),
  radial-gradient(900px 420px at 85% -5%, rgba(45,212,191,0.24), transparent 65%),
  #03100f; color:#e6f4f1;}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {display:none !important;}
#MainMenu, footer {visibility:hidden;}
.block-container {max-width:100% !important; padding:1rem 3.5rem 2rem 3.5rem !important;}

/* top navigation uses real buttons (see top bar code) */
.brand {display:flex; align-items:center; gap:10px; font-weight:600; font-size:19px; padding-top:6px;}
.tagr {text-align:right; padding-top:8px;}
.tagr span {border:1px solid #134e4a; border-radius:10px; padding:7px 18px; font-size:13px; color:#cfe8e4;}

.hero {text-align:center; margin:34px 0 10px 0;}
.chip {display:inline-block; border:1px solid #134e4a; background:rgba(13,40,40,0.55);
       border-radius:8px; padding:4px 14px; font-size:12px; color:#9cc5be; margin-bottom:18px;}
.hero h1 {font-size:62px; font-weight:300; line-height:1.12; margin:0 0 16px 0; color:#f2fffd;}
.hero h1 b {font-weight:600; color:#2dd4bf;}
.hero p {color:#8fb3ae; max-width:720px; margin:0 auto 10px auto; font-size:17px;}

.status {display:flex; gap:16px; margin:18px 0;}
.status div {flex:1; background:rgba(13,40,40,0.55); border:1px solid #134e4a; border-radius:14px; padding:16px 20px;}
.status small {color:#8fb3ae; font-size:12px;}
.status b {display:block; font-size:19px; margin-top:2px;}

.grid3 {display:grid; grid-template-columns:repeat(3, 1fr); gap:16px;}
.fcard {background:linear-gradient(180deg, rgba(15,45,44,0.75), rgba(6,24,23,0.85));
        border:1px solid #134e4a; border-radius:16px; padding:22px;}
.fcard .ic {font-size:26px; margin-bottom:8px;}
.fcard h4 {margin:0 0 6px 0; font-size:17px; font-weight:600;}
.fcard p {margin:0; color:#8fb3ae; font-size:14px;}

.panel {background:linear-gradient(180deg, rgba(15,45,44,0.75), rgba(6,24,23,0.85));
        border:1px solid #134e4a; border-radius:16px; padding:22px;}
.panel h4 {margin:0 0 10px 0; font-weight:600; font-size:17px;}
.sec {font-size:30px; font-weight:300; text-align:center; margin:26px 0 4px 0;}
.sec b {font-weight:600; color:#2dd4bf;}
.secsub {text-align:center; color:#8fb3ae; font-size:14px; margin-bottom:18px;}

.pill {display:inline-block; padding:4px 14px; border-radius:999px; font-size:13px; font-weight:600; border:1px solid;}
.cue {background:rgba(6,24,23,0.9); border-left:4px solid; border-radius:8px; padding:9px 14px; margin:7px 0; font-size:14px;}
.safe-text {background:#020b0a; border:1px dashed #134e4a; border-radius:10px; padding:12px;
            font-family:monospace; font-size:13px; color:#9cc5be; white-space:pre-wrap;}
.note {font-size:12px; color:#8fb3ae; margin-top:10px;}
.ok {color:#2dd4bf; font-weight:600;}
.no {color:#ff6b6b; font-weight:600;}

.stTextArea textarea, .stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
    background:#061817 !important; color:#e6f4f1 !important; border:1px solid #134e4a !important; border-radius:10px !important;}
.stButton > button, .stDownloadButton > button {width:100%; border-radius:9px; padding:0.5rem 1rem; border:1px solid #134e4a;}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {background:#2dd4bf; border-color:#2dd4bf;}
.stButton > button[kind="primary"] p, .stButton > button[data-testid="stBaseButton-primary"] p {color:#02201d !important; font-weight:600;}
.stButton > button[kind="secondary"], .stButton > button[data-testid="stBaseButton-secondary"] {background:rgba(13,40,40,0.55);}
.stButton > button[kind="secondary"] p, .stButton > button[data-testid="stBaseButton-secondary"] p {color:#cfe8e4 !important;}
.stButton > button[kind="secondary"]:hover, .stButton > button[data-testid="stBaseButton-secondary"]:hover {border-color:#2dd4bf;}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {background:#5eead4;}
.stDownloadButton > button {background:#2dd4bf; border-color:#2dd4bf;}
.stDownloadButton > button p {color:#02201d !important; font-weight:600;}
[data-testid="stMetric"] {background:rgba(13,40,40,0.55); border:1px solid #134e4a; border-radius:12px; padding:12px 16px;}
.foot {text-align:center; color:#6f9a94; font-size:13px; margin-top:40px;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# helper functions
# ------------------------------------------------------------------
URL_RE = re.compile(r"https?://[^\s]+|hxxps?://[^\s]+|www\.[^\s]+", re.I)

urgent_words = ["urgent", "immediately", "verify", "suspended", "locked", "expire",
                "act now", "final notice", "within 24"]
secret_words = ["password", "otp", "pin", "cvv", "bank", "login", "card number", "kyc"]
prize_words = ["winner", "prize", "lottery", "free gift", "claim", "refund"]
short_links = ["bit.ly", "tinyurl", "goo.gl", "t.co", "cutt.ly", "rb.gy"]
bad_endings = [".xyz", ".top", ".click", ".tk", ".ml", ".gq"]


def defang(text):
    """NFR-01: show links in a harmless form so nobody clicks them."""
    def fix(match):
        u = match.group(0)
        u = u.replace("https", "hxxps").replace("http", "hxxp")
        return u.replace(".", "[.]")
    return URL_RE.sub(fix, text)


def find_cues(text):
    """Rule based risk cues. Returns (score, list of (level, sentence))."""
    score = 0
    cues = []
    low = text.lower()

    for link in URL_RE.findall(text):
        link = link.lower().replace("hxxp", "http").replace("[.]", ".")
        if re.search(r"\d+\.\d+\.\d+\.\d+", link):
            score += 30
            cues.append(("high", "Link uses an IP address instead of a domain name"))
        if any(s in link for s in short_links):
            score += 22
            cues.append(("mid", "Shortened link hides the real destination"))
        if any(e in link for e in bad_endings):
            score += 20
            cues.append(("mid", "Link has an unusual domain ending"))
        if "@" in link:
            score += 20
            cues.append(("high", "Link contains an @ symbol"))
        if link.startswith("http://"):
            score += 8
            cues.append(("low", "Link does not use HTTPS"))
        if link.count("-") >= 2:
            score += 10
            cues.append(("mid", "Link has many hyphens"))

    found = [w for w in urgent_words if w in low]
    if found:
        score += min(24, 8 * len(found))
        cues.append(("mid", "Urgency wording: " + ", ".join(found)))

    found = [w for w in secret_words if w in low]
    if found:
        score += min(15, 5 * len(found))
        cues.append(("mid", "Mentions sensitive items: " + ", ".join(found)))

    found = [w for w in prize_words if w in low]
    if found:
        score += min(16, 8 * len(found))
        cues.append(("mid", "Reward / prize wording: " + ", ".join(found)))

    if text.count("!") >= 3:
        score += 5
        cues.append(("low", "Many exclamation marks"))

    return min(score, 99), cues


def get_score(text):
    """Returns (score 0-100, cues, engine name)."""
    rule_score, cues = find_cues(text)
    if model is not None:
        try:
            prob = model.predict_proba([text])[0][1]
            return int(round(prob * 100)), cues, "Trained model"
        except Exception:
            pass
    return rule_score, cues, "Rule baseline"


def decide(score):
    if score < ABSTAIN_LOW:
        return "SAFE", TEAL
    if score <= ABSTAIN_HIGH:
        return "ABSTAIN - REVIEW", AMBER
    return "PHISHING", RED


def risk_level(score):
    if score < 20:
        return "Very low risk"
    if score < ABSTAIN_LOW:
        return "Low risk"
    if score <= ABSTAIN_HIGH:
        return "Uncertain"
    if score < 85:
        return "High risk"
    return "Very high risk"


def gauge(score, color):
    return f"""<svg viewBox="0 0 200 120" width="100%" style="max-width:420px;">
<path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#12302e" stroke-width="16" stroke-linecap="round" pathLength="100"/>
<path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round" pathLength="100" stroke-dasharray="{max(score, 1)} 100"/>
<text x="100" y="90" text-anchor="middle" fill="white" font-size="36" font-weight="600">{score}</text>
<text x="100" y="112" text-anchor="middle" fill="#8fb3ae" font-size="10">Risk score / 100</text>
</svg>"""


def go(page):
    st.session_state.page = page


# case-insensitive file checks used by the Checklist page
def exists_ci(rel):
    path = ROOT
    for part in rel.split("/"):
        if not os.path.isdir(path):
            return False
        names = {n.lower(): n for n in os.listdir(path)}
        if part.lower() not in names:
            return False
        path = os.path.join(path, names[part.lower()])
    return True


def find_prefix(folder, prefix):
    path = os.path.join(ROOT, folder)
    if not os.path.isdir(path):
        return False
    return any(n.lower().startswith(prefix.lower()) for n in os.listdir(path))


# ------------------------------------------------------------------
# top bar (brand + working navigation)
# ------------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "history" not in st.session_state:
    st.session_state.history = []
if "last" not in st.session_state:
    st.session_state.last = None

top = st.columns([1.5] + [1] * len(PAGES) + [1.2])
top[0].markdown('<div class="brand"><span style="font-size:24px">🛡️</span> PhishShift</div>', unsafe_allow_html=True)
for col, name in zip(top[1:1 + len(PAGES)], PAGES):
    kind = "primary" if st.session_state.page == name else "secondary"
    col.button(name, key="nav_" + name, type=kind, on_click=go, args=(name,))
top[-1].markdown('<div class="tagr"><span>ML-07</span></div>', unsafe_allow_html=True)

page = st.session_state.page


# ------------------------------------------------------------------
# PAGE: Home
# ------------------------------------------------------------------
def page_home():
    engine_now = "Trained model" if model is not None else "Rule baseline"
    st.markdown("""
<div class="hero">
<div class="chip">⌖ Cybersecurity NLP + Robustness</div>
<h1>Detect <b>Phishing Messages</b><br>and Stop Threats Fast</h1>
<p>A training-safe triage tool that scores suspicious emails and SMS, explains the risk cues,
and abstains when it is not sure. Links are never opened.</p>
</div>
""", unsafe_allow_html=True)

    b0, b1, b2, b3 = st.columns([2, 1, 1, 2])
    b1.button("Start Scanning ↗", on_click=go, args=("Scanner",), key="home_b1", type="primary")
    b2.button("View Results", on_click=go, args=("Results",), key="home_b2")

    st.markdown(f"""
<div class="status">
<div><small>Detection engine</small><b>{engine_now}</b></div>
<div><small>Abstain band</small><b>{ABSTAIN_LOW} - {ABSTAIN_HIGH}</b></div>
<div><small>Link handling</small><b>Defanged, never opened</b></div>
<div><small>Evaluation</small><b>Campaign holdout</b></div>
</div>
<div class="sec">Everything Your <b>Security Team Needs</b></div>
<div class="secsub">One tool for scoring, explaining and stress-testing message risk. Press a button to open that part.</div>
""", unsafe_allow_html=True)

    features = [
        ("🔍", "Message Risk Scanner", "Paste an email or SMS and get a 0-100 risk score with a clear decision.", "Scanner"),
        ("🤚", "Abstain Option", "When the model is unsure it says so and asks for human review (FR-04).", "Scanner"),
        ("💡", "Safe Explanations", "Risk cues are explained in words, without opening any link.", "Safety"),
        ("📊", "Campaign Holdout", "Compare rules, TF-IDF and a third model on unseen campaigns (FR-02, FR-03).", "Results"),
        ("🧪", "Robustness Tests", "See how scores move with small text changes and measure false positives (FR-05).", "Robustness"),
    ]
    if SHOW_CHECKLIST:
        features.append(("✅", "Project Checklist", "Check which SRS files and evidence are ready before submission.", "Checklist"))
    for row in range(2):
        cols = st.columns(3)
        for col, (icon, title, text, target) in zip(cols, features[row * 3: row * 3 + 3]):
            col.markdown(f'<div class="fcard"><div class="ic">{icon}</div><h4>{title}</h4><p>{text}</p></div>',
                         unsafe_allow_html=True)
            col.button("Open " + target + " →", on_click=go, args=(target,), key="feat_" + title)


# ------------------------------------------------------------------
# PAGE: Scanner
# ------------------------------------------------------------------
def page_scanner():
    st.markdown('<div class="sec">Message <b>Risk Scanner</b></div>'
                '<div class="secsub">Paste a simulated email or SMS. Do not enter real passwords or personal data.</div>',
                unsafe_allow_html=True)

    samples = {
        "Choose a sample (optional)": ("", ""),
        "AT-01  Legitimate password-reset notice": (
            "Password reset requested",
            "We received a request to reset the password for your account. If this was you, "
            "use the code in the app. If you did not request this, you can ignore this message."),
        "AT-02  Phishing with unfamiliar phrasing": (
            "Kindly regularise your profile",
            "Dear valued customer, kindly regularise your profile details at the earliest to avoid "
            "interruption. Update here: http://secure-profile-update.example-portal.xyz/login"),
        "Phishing with shortened link": (
            "Parcel on hold",
            "URGENT! Your parcel is on hold. Pay the fee now: https://bit.ly/3abcd"),
        "Normal office message": (
            "Meeting moved",
            "Hi team, tomorrow's review is moved to 3 PM. The agenda is in the shared doc."),
    }

    left, right = st.columns([1.1, 1])

    with left:
        pick = st.selectbox("Sample", list(samples.keys()))
        s_subject, s_body = samples[pick]
        c_a, c_b = st.columns([1, 3])
        channel = c_a.selectbox("Channel", ["Email", "SMS"])
        subject = c_b.text_input("Subject / title", value=s_subject)
        body = st.text_area("Message body", value=s_body, height=190,
                            placeholder="Paste the message text here...")
        scan = st.button("🔍 Scan Message", type="primary")

    if scan:
        full_text = (subject + " " + body).strip()
        if full_text == "":
            with left:
                st.warning("Please enter a message first.")
        else:
            score, cues, engine = get_score(full_text)
            verdict, color = decide(score)
            st.session_state.last = {"score": score, "cues": cues, "engine": engine,
                                     "verdict": verdict, "color": color,
                                     "text": full_text, "channel": channel}
            st.session_state.history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Channel": channel,
                "Message": full_text[:55],
                "Score": score,
                "Decision": verdict,
            })

    last = st.session_state.last
    with right:
        if last is None:
            st.markdown('<div class="panel" style="text-align:center;"><h4>Risk Score</h4>'
                        + gauge(0, TEAL) +
                        '<div class="note">Scan a message to see the result here.</div></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div class="panel" style="text-align:center;">
<h4>Risk Score</h4>
{gauge(last["score"], last["color"])}<br>
<span class="pill" style="color:{last["color"]}; border-color:{last["color"]};">{last["verdict"]}</span>
<div class="note">{risk_level(last["score"])} • {last["engine"]}</div>
</div>""", unsafe_allow_html=True)

    if last is not None:
        st.write("")
        r1, r2 = st.columns([1, 1])
        with r1:
            html = '<div class="panel"><h4>Why this decision?</h4>'
            if last["verdict"].startswith("ABSTAIN"):
                html += (f'<div class="cue" style="border-color:{AMBER};">The score is between {ABSTAIN_LOW} and '
                         f'{ABSTAIN_HIGH}, so the system abstains. A human should review this message.</div>')
            colors = {"high": RED, "mid": AMBER, "low": "#60a5fa"}
            for level, sentence in last["cues"]:
                html += f'<div class="cue" style="border-color:{colors[level]};">{sentence}</div>'
            if len(last["cues"]) == 0:
                html += '<div class="cue" style="border-color:#60a5fa;">No risk cues found in this message.</div>'
            html += '<div class="note">Decision support only - not a guarantee of safety.</div></div>'
            st.markdown(html, unsafe_allow_html=True)
        with r2:
            st.markdown('<div class="panel"><h4>Safe view of the message (links defanged)</h4>'
                        f'<div class="safe-text">{defang(last["text"])}</div></div>',
                        unsafe_allow_html=True)

        report = "PhishShift scan report\n"
        report += "Time: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n"
        report += "Channel: " + last["channel"] + "\n"
        report += "Decision: " + last["verdict"] + "\n"
        report += "Risk score: " + str(last["score"]) + "/100 (" + risk_level(last["score"]) + ")\n"
        report += "Engine: " + last["engine"] + "\n\n"
        report += "Message (defanged):\n" + defang(last["text"]) + "\n\nRisk cues:\n"
        for level, sentence in last["cues"]:
            report += "- [" + level + "] " + sentence + "\n"
        report += "\nNote: decision support only, not a guarantee of safety.\n"
        st.write("")
        st.download_button("⬇ Download Report", report, file_name="phishshift_report.txt")

    hist = st.session_state.history
    if len(hist) > 0:
        st.markdown('<div class="sec">Session <b>Activity</b></div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Scanned", len(hist))
        m2.metric("Phishing", sum(1 for h in hist if h["Decision"] == "PHISHING"))
        m3.metric("Abstained", sum(1 for h in hist if h["Decision"].startswith("ABSTAIN")))
        m4.metric("Safe", sum(1 for h in hist if h["Decision"] == "SAFE"))
        st.dataframe(pd.DataFrame(hist[::-1]), hide_index=True)


# ------------------------------------------------------------------
# PAGE: Results (FR-02, FR-03)
# ------------------------------------------------------------------
def page_results():
    st.markdown('<div class="sec">Model <b>Comparison</b></div>'
                '<div class="secsub">Rules vs TF-IDF linear classifier vs the third chosen model, '
                'tested on campaigns the models never saw in training.</div>', unsafe_allow_html=True)

    results, err = load_results()
    if results is None:
        st.info(err)
    else:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Results table**")
            st.dataframe(results, hide_index=True)
        with c2:
            try:
                chart_df = results.set_index(results.columns[0]).select_dtypes("number")
                if chart_df.shape[1] > 0:
                    st.markdown("**Metric comparison**")
                    st.bar_chart(chart_df)
            except Exception:
                pass

    st.markdown('<div class="sec">Saved <b>Figures</b></div>', unsafe_allow_html=True)
    pics = sorted(glob.glob(os.path.join(ROOT, "reports", "figures", "*.png")) +
                  glob.glob(os.path.join(ROOT, "reports", "figures", "*.jpg")))
    if len(pics) == 0:
        st.info("No images found in reports/figures yet (confusion matrix, EDA charts will show here).")
    else:
        cols = st.columns(3)
        for i, p in enumerate(pics):
            cols[i % 3].image(p, caption=os.path.basename(p))


# ------------------------------------------------------------------
# PAGE: Robustness (AT-03, CP-5, FR-05)
# ------------------------------------------------------------------
def page_robustness():
    st.markdown('<div class="sec">Robustness <b>Test</b></div>'
                '<div class="secsub">Change the text in small harmless ways and see how much the score moves '
                '(AT-03 / CP-5).</div>', unsafe_allow_html=True)

    base_msg = st.text_area(
        "Message to perturb",
        value="URGENT! Verify your account now: http://secure-login-check.example.xyz/verify",
        height=100)

    if st.button("Run 8 perturbations", type="primary"):
        def no_punct(t):
            return re.sub(r"[^\w\s]", "", t)

        variants = [
            ("1. Original", base_msg),
            ("2. Defanged link (hxxp, [.])", defang(base_msg)),
            ("3. Punctuation removed", no_punct(base_msg)),
            ("4. Extra exclamation marks", base_msg.replace("!", "!!!")),
            ("5. ALL CAPS", base_msg.upper()),
            ("6. all lowercase", base_msg.lower()),
            ("7. Dots written as ' dot '", base_msg.replace(".", " dot ")),
            ("8. Polite greeting added", "Hello, hope you are well. " + base_msg),
        ]
        rows = []
        original_score = None
        for name, txt in variants:
            s, _, _ = get_score(txt)
            if original_score is None:
                original_score = s
            rows.append({"Variant": name, "Score": s, "Decision": decide(s)[0],
                         "Shift vs original": s - original_score})
        table = pd.DataFrame(rows)
        t1, t2 = st.columns([1, 1])
        t1.dataframe(table, hide_index=True)
        t2.bar_chart(table.set_index("Variant")["Score"])
        biggest = table["Shift vs original"].abs().max()
        st.markdown(f"Largest shift from the original score: **{biggest} points**. "
                    "Large shifts show the model depends on fragile surface patterns (a known limitation).")

    st.markdown('<div class="sec">False Positives on <b>Legitimate Urgent Messages</b></div>'
                '<div class="secsub">Harmless business messages that sound urgent but are real (FR-05).</div>',
                unsafe_allow_html=True)

    legit_urgent = [
        "Payroll for December has been credited. Please check your payslip in the HR portal.",
        "Reminder: your password will expire in 5 days. Change it from Settings when convenient.",
        "Urgent: the server maintenance starts at 10 PM tonight. Please save your work before then.",
        "Your account statement for this month is ready. You can view it in the mobile app.",
        "Final notice: library books are due tomorrow. Please return them at the front desk.",
        "Immediate action needed: please submit your timesheet by 5 PM today.",
    ]
    if st.button("Measure false-positive rate", type="primary"):
        flagged = 0
        rows = []
        for t in legit_urgent:
            s, _, _ = get_score(t)
            d = decide(s)[0]
            if d == "PHISHING":
                flagged += 1
            rows.append({"Legitimate message": t[:80], "Score": s, "Decision": d})
        f1, f2 = st.columns([2, 1])
        f1.dataframe(pd.DataFrame(rows), hide_index=True)
        fpr = round(100 * flagged / len(legit_urgent), 1)
        f2.metric("False-positive rate (flagged as phishing)", str(fpr) + " %")


# ------------------------------------------------------------------
# PAGE: Safety (NFR-01..03)
# ------------------------------------------------------------------
def page_safety():
    st.markdown('<div class="sec">Safety &amp; <b>Limitations</b></div>', unsafe_allow_html=True)
    s1, s2 = st.columns(2)
    s1.markdown("""
<div class="panel"><h4>Safety rules followed</h4>
• Links are never clicked, fetched or executed (NFR-01)<br><br>
• Only simulated, defanged messages are used; no real credentials or mailbox data (NFR-02)<br><br>
• Output is decision support, not a guarantee of safety (NFR-03)<br><br>
• Near-duplicate templates are removed before the train / test split (FR-01)
</div>""", unsafe_allow_html=True)
    s2.markdown("""
<div class="panel"><h4>Known limitations</h4>
• Trained on a small simulated corpus, so real-world accuracy can be lower<br><br>
• New attacker wording can lower the score (campaign shift)<br><br>
• Legitimate urgent messages can be wrongly flagged<br><br>
• Scores in the abstain band must be reviewed by a human
</div>""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# PAGE: Checklist - is the project complete?
# ------------------------------------------------------------------
def count_corpus_rows():
    best = 0
    for f in glob.glob(os.path.join(ROOT, "data", "processed", "*.csv")):
        try:
            best = max(best, len(pd.read_csv(f)))
        except Exception:
            pass
    return best


def page_checklist():
    st.markdown('<div class="sec">Project <b>Completion Checklist</b></div>'
                '<div class="secsub">Checks your project folder against the ML-07 SRS (sections 5, 9, 10, 12, 13).</div>',
                unsafe_allow_html=True)

    rows_n = count_corpus_rows()
    n_figs = len(glob.glob(os.path.join(ROOT, "reports", "figures", "*.png")))

    items = [
        ("Corpus has 400+ examples (data/processed)", rows_n >= 400, f"found {rows_n} rows"),
        ("Source / data manifest", exists_ci("data/manifest.csv"), "data/manifest.csv"),
        ("Sanitization log", exists_ci("data/sanitization_log.csv") or exists_ci("data/sanitaization_log.csv"),
         "data/sanitization_log.csv"),
        ("Corpus provenance sheet", find_prefix("data", "provenance") or find_prefix("docs", "provenance"),
         "docs/provenance*"),
        ("Deduplication proof", find_prefix("reports", "dedup") or find_prefix("docs", "dedup")
         or find_prefix("data", "dedup") or find_prefix("data/processed", "dedup_audit"),
         "data/processed/dedup_audit_proof.csv"),
        ("Threat model", find_prefix("docs", "threat") or find_prefix("reports", "threat"), "docs/threat_model.md"),
        ("Trained model saved in models/", model is not None, "models/*.joblib"),
        ("Results table", exists_ci("reports/results_table.csv"), "reports/results_table.csv"),
        ("3+ labelled visualizations", n_figs >= 3, f"found {n_figs} PNG files in reports/figures"),
        ("Acceptance-test evidence (AT-01..03)", find_prefix("reports", "acceptance"), "reports/acceptance_tests*"),
        ("Experiment log", exists_ci("docs/experiment_log.md"), "docs/experiment_log.md"),
        ("AI-usage disclosure", exists_ci("docs/ai_disclosure.md"), "docs/ai_disclosure.md"),
        ("README.md", exists_ci("README.md"), "README.md"),
        ("requirements.txt / environment.yml", exists_ci("requirements.txt") or exists_ci("environment.yml"),
         "requirements.txt"),
        ("SRS.pdf", find_prefix("docs", "srs") or find_prefix("", "srs"), "docs/SRS.pdf"),
        ("Final report (final_report.pdf)", find_prefix("reports", "final_report") or find_prefix("docs", "final_report"),
         "reports/final_report.pdf"),
    ]

    done = sum(1 for it in items if it[1])
    st.progress(done / len(items))
    st.markdown(f"**{done} of {len(items)} automatic checks passed**")

    c1, c2 = st.columns(2)
    for i, (name, ok, hint) in enumerate(items):
        mark = '<span class="ok">✔</span>' if ok else '<span class="no">✘</span>'
        box = c1 if i % 2 == 0 else c2
        box.markdown(f'<div class="cue" style="border-color:{TEAL if ok else RED};">{mark} {name}'
                     f'<br><span class="note">{hint}</span></div>', unsafe_allow_html=True)

    st.markdown('<div class="sec">Manual <b>Checks</b></div>', unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    manual_left = ["CP-1 approved (safe corpus handling, URLs inert)",
                   "CP-2 approved (near-duplicate removal audited)",
                   "CP-3 approved (campaign test + confusion matrix)",
                   "CP-4 approved (missed phishing + flagged legitimate explained)"]
    manual_right = ["CP-5 approved (8 new perturbed messages)",
                    "3-5 minute demonstration video recorded",
                    "Can explain every part of the code and design choices",
                    "Ready for the mentor's live variation test"]
    for t in manual_left:
        m1.checkbox(t, key="m_" + t)
    for t in manual_right:
        m2.checkbox(t, key="m_" + t)

    st.markdown('<div class="sec">Requirement → <b>Where to show evidence</b></div>', unsafe_allow_html=True)
    mapping = pd.DataFrame([
        ("FR-01", "Deduplicate before split", "src/deduplicate.py + dedup proof"),
        ("FR-02", "Compare rules, TF-IDF, third model", "Results page"),
        ("FR-03", "Campaign-separated holdout", "src/split_campaigns.py + Results page"),
        ("FR-04", "Abstain + safe explanation", "Scanner page"),
        ("FR-05", "False-positive rate, robustness drift", "Robustness page"),
        ("NFR-01..03", "Safe handling, no real data, disclaimer", "Safety page"),
        ("AT-01..03", "Acceptance tests with screenshots", "Scanner samples + Robustness page + reports/acceptance_tests"),
    ], columns=["ID", "Requirement", "Evidence"])
    st.dataframe(mapping, hide_index=True)


# ------------------------------------------------------------------
# show the chosen page
# ------------------------------------------------------------------
if page == "Home":
    page_home()
elif page == "Scanner":
    page_scanner()
elif page == "Results":
    page_results()
elif page == "Robustness":
    page_robustness()
elif page == "Safety":
    page_safety()
elif page == "Checklist" and SHOW_CHECKLIST:
    page_checklist()

st.markdown('<div class="foot">© 2026 PhishShift • Educational security triage tool - decision support, '
            'not a guarantee of safety.</div>', unsafe_allow_html=True)
