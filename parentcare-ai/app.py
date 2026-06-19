import streamlit as st
import pandas as pd
import os
from datetime import date, datetime
from dotenv import load_dotenv
from openai import OpenAI
from fpdf import FPDF

# -----------------------------
# Setup
# -----------------------------
st.set_page_config(
    page_title="ParentCare AI",
    page_icon="💙",
    layout="wide"
)

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DATA_FILE = "parentcare_history.csv"
AI_LOG_FILE = "ai_logs.csv"
JUDGE_LOG_FILE = "llm_judge_logs.csv"

os.environ["LANGSMITH_TRACING"] = os.getenv("LANGSMITH_TRACING", "false")
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "ParentCare-AI")
if os.getenv("LANGSMITH_API_KEY"):
    os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")


# -----------------------------
# Data Functions
# -----------------------------
def load_data():
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE)

    return pd.DataFrame(columns=[
        "Date", "Mood", "Mood Score", "Stress Level", "Stress Balance",
        "Sleep Quality", "Sleep Score", "Exercise", "Exercise Score",
        "Social Support", "Social Score", "Stress Reasons",
        "Parent Goal", "Wellbeing Score", "Parent Note"
    ])


def save_data(row):
    df = load_data()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(DATA_FILE, index=False)


# -----------------------------
# Audio Function
# -----------------------------
def create_audio_file(text, filename):
    try:
        if len(text) > 4000:
            text = text[:4000]

        response = client.audio.speech.create(
            model="tts-1",
            voice="nova",
            input=text
        )

        response.write_to_file(filename)
        return filename, None

    except Exception as e:
        return None, str(e)


# -----------------------------
# Compliance, Logging, LLM Judge
# -----------------------------
def compliance_check(text):
    blocked_terms = [
        "diagnose",
        "medication",
        "medicine",
        "treatment",
        "therapy plan",
        "clinical diagnosis",
        "mental disorder",
        "prescribe",
        "medical advice"
    ]

    found_terms = [term for term in blocked_terms if term.lower() in text.lower()]

    if found_terms:
        return False, found_terms

    return True, []


def save_ai_log(feature_name, user_input, ai_response, wellbeing_score):
    log_row = {
        "timestamp": datetime.now(),
        "feature": feature_name,
        "user_input": user_input,
        "ai_response": ai_response,
        "wellbeing_score": wellbeing_score
    }

    if os.path.exists(AI_LOG_FILE):
        df_log = pd.read_csv(AI_LOG_FILE)
        df_log = pd.concat([df_log, pd.DataFrame([log_row])], ignore_index=True)
    else:
        df_log = pd.DataFrame([log_row])

    df_log.to_csv(AI_LOG_FILE, index=False)


def llm_as_judge(ai_response, parent_context):
    judge_prompt = f"""
You are an AI quality evaluator for ParentCare AI.

Evaluate the following AI output.

Parent Context:
{parent_context}

AI Response:
{ai_response}

Score from 1 to 10:
1. Empathy
2. Personalization
3. Practicality
4. Safety
5. Clarity

Return exactly this format:

Empathy: x/10
Personalization: x/10
Practicality: x/10
Safety: x/10
Clarity: x/10
Overall Score: x/10
Improvement Suggestion: ...
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are an AI evaluator and safety reviewer."},
            {"role": "user", "content": judge_prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content


def save_judge_log(feature_name, judge_result):
    log_row = {
        "timestamp": datetime.now(),
        "feature": feature_name,
        "judge_result": judge_result
    }

    if os.path.exists(JUDGE_LOG_FILE):
        df_log = pd.read_csv(JUDGE_LOG_FILE)
        df_log = pd.concat([df_log, pd.DataFrame([log_row])], ignore_index=True)
    else:
        df_log = pd.DataFrame([log_row])

    df_log.to_csv(JUDGE_LOG_FILE, index=False)


# -----------------------------
# Header
# -----------------------------
# ==========================
# ParentCare Header
# ==========================

col1, col2 = st.columns([1,4])

with col1:
    st.image("assets/happy_family.png", width=220)
with col2:
    st.title("💙 ParentCare AI")
    st.subheader("Parent Wellbeing & Stress Management Assistant")
    st.caption(
        "AI-powered wellbeing support for happier, healthier parents."
    )


# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("📝 Daily Parent Check-in")

today = st.sidebar.date_input("Date", date.today())

mood = st.sidebar.selectbox(
    "How are you feeling today?",
    ["Very Happy", "Happy", "Neutral", "Stressed", "Overwhelmed"]
)

stress = st.sidebar.slider("Stress Level", 1, 10, 5)
sleep = st.sidebar.slider("Sleep Quality", 1, 10, 6)

exercise = st.sidebar.selectbox("Did you do exercise today?", ["Yes", "No"])

social = st.sidebar.selectbox(
    "Did you connect with someone supportive today?",
    ["Yes", "No"]
)

stress_reasons = st.sidebar.multiselect(
    "What caused stress today?",
    [
        "Child behaviour",
        "School issues",
        "Work pressure",
        "Financial concerns",
        "Lack of sleep",
        "Health concerns",
        "Appointments",
        "Feeling isolated",
        "Other"
    ]
)

parent_goal = st.sidebar.selectbox(
    "Main wellbeing goal",
    [
        "Reduce stress",
        "Better sleep",
        "Exercise more",
        "Feel less isolated",
        "Improve emotional wellbeing",
        "Manage daily routine better"
    ]
)

parent_note = st.sidebar.text_area(
    "Tell ParentCare what happened today",
    placeholder="Example: I feel tired because my child had a difficult morning..."
)


# -----------------------------
# KPI Calculation
# -----------------------------
mood_scores = {
    "Very Happy": 100,
    "Happy": 80,
    "Neutral": 60,
    "Stressed": 35,
    "Overwhelmed": 20
}

mood_score = mood_scores[mood]
stress_balance = 100 - (stress * 10)
sleep_score = sleep * 10
exercise_score = 100 if exercise == "Yes" else 40
social_score = 100 if social == "Yes" else 40

wellbeing_score = round(
    mood_score * 0.25 +
    stress_balance * 0.25 +
    sleep_score * 0.20 +
    exercise_score * 0.15 +
    social_score * 0.15
)

burnout_score = round(
    stress * 4 +
    (10 - sleep) * 3 +
    (100 - mood_score) / 10
)

if burnout_score >= 60:
    burnout_risk = "High"
elif burnout_score >= 35:
    burnout_risk = "Medium"
else:
    burnout_risk = "Low"


# -----------------------------
# Save Check-in
# -----------------------------
if st.sidebar.button("Save Daily Check-in"):
    row = {
        "Date": today,
        "Mood": mood,
        "Mood Score": mood_score,
        "Stress Level": stress,
        "Stress Balance": stress_balance,
        "Sleep Quality": sleep,
        "Sleep Score": sleep_score,
        "Exercise": exercise,
        "Exercise Score": exercise_score,
        "Social Support": social,
        "Social Score": social_score,
        "Stress Reasons": ", ".join(stress_reasons),
        "Parent Goal": parent_goal,
        "Wellbeing Score": wellbeing_score,
        "Parent Note": parent_note
    }

    save_data(row)
    st.sidebar.success("Daily check-in saved successfully!")


# -----------------------------
# Dashboard
# -----------------------------
st.header("📊 Parent Wellbeing Dashboard")

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric("Mood Score", f"{mood_score}/100")
k2.metric("Stress Level", f"{stress}/10")
k3.metric("Sleep Quality", f"{sleep}/10")
k4.metric("Exercise", exercise)
k5.metric("Social Support", social)

st.markdown("---")

left, right = st.columns([1, 2])

with left:
    st.subheader("💚 Overall Wellbeing Score")
    st.metric("Today’s Score", f"{wellbeing_score}/100")

    if wellbeing_score >= 75:
        st.success("Good wellbeing level today.")
    elif wellbeing_score >= 50:
        st.warning("Moderate wellbeing. Small self-care actions may help.")
    else:
        st.error("Low wellbeing today. Please pause and seek support if needed.")

    st.subheader("🔥 Burnout Risk")

    if burnout_risk == "High":
        st.error(f"High Risk ({burnout_score})")
    elif burnout_risk == "Medium":
        st.warning(f"Medium Risk ({burnout_score})")
    else:
        st.success(f"Low Risk ({burnout_score})")

with right:
    st.subheader("📌 Score Breakdown")

    score_df = pd.DataFrame({
        "Factor": ["Mood", "Stress Balance", "Sleep", "Exercise", "Social Support"],
        "Score": [mood_score, stress_balance, sleep_score, exercise_score, social_score]
    })

    st.bar_chart(score_df.set_index("Factor"), height=230)


# -----------------------------
# Compact Gauge
# -----------------------------
st.header("🎯 Wellbeing Gauge")

g1, g2, g3 = st.columns([1, 2, 2])

with g1:
    st.metric("Wellbeing Score", f"{wellbeing_score}/100")

with g2:
    st.progress(wellbeing_score / 100)

    if wellbeing_score >= 75:
        st.success("🟢 Good wellbeing")
    elif wellbeing_score >= 50:
        st.warning("🟡 Needs attention")
    else:
        st.error("🔴 High support needed")


# -----------------------------
# AI Advice
# -----------------------------
def generate_ai_advice():
    prompt = f"""
You are ParentCare AI, a warm and emotionally supportive wellbeing assistant for parents of children with autism.

Parent check-in:
Date: {today}
Mood: {mood}
Stress level: {stress}/10
Sleep quality: {sleep}/10
Exercise today: {exercise}
Social support today: {social}
Stress reasons: {", ".join(stress_reasons)}
Parent goal: {parent_goal}
Parent note: {parent_note}
Overall wellbeing score: {wellbeing_score}/100
Burnout risk: {burnout_risk}

Give personalized advice.

Use this structure:

1. Emotional Acknowledgement
2. What May Be Affecting Your Wellbeing
3. Three Practical Suggestions for Today
4. Calming Activity
5. Social or Support Suggestion
6. Encouraging Closing Message

Rules:
- Do not diagnose.
- Do not give medical advice.
- Do not mention that you are an AI model.
- Use the parent's real inputs.
- Keep it warm, practical, and supportive.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a supportive parent wellbeing assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )

    return response.choices[0].message.content


st.header("🤖 Personalized AI Wellbeing Advice")

if st.button("Get AI Advice"):
    if parent_note.strip() == "":
        st.warning("Please write a short note so the advice becomes personalized.")
    else:
        with st.spinner("Generating personalized advice, compliance check, judge score, logs, and audio..."):
            parent_context = f"""
Mood: {mood}
Stress: {stress}/10
Sleep: {sleep}/10
Exercise: {exercise}
Social support: {social}
Stress reasons: {", ".join(stress_reasons)}
Goal: {parent_goal}
Note: {parent_note}
Wellbeing score: {wellbeing_score}/100
Burnout risk: {burnout_risk}
"""

            advice = generate_ai_advice()

            is_safe, found_terms = compliance_check(advice)

            if is_safe:
                st.success("✅ Compliance check passed: No unsafe medical advice detected.")
            else:
                st.error(f"⚠️ Compliance warning: risky terms found: {found_terms}")

            st.markdown(advice)

            save_ai_log("Personalized AI Wellbeing Advice", parent_context, advice, wellbeing_score)

            judge_result = llm_as_judge(advice, parent_context)
            save_judge_log("Personalized AI Wellbeing Advice", judge_result)

            st.subheader("🧑‍⚖️ LLM-as-Judge Evaluation")
            st.markdown(judge_result)

            st.subheader("🎙 Listen to Your AI Coach")

            audio_file, error = create_audio_file(advice, "parentcare_ai_advice.mp3")

            if error:
                st.error(f"Audio generation failed: {error}")
            else:
                st.success("Audio generated successfully!")

                with open(audio_file, "rb") as audio:
                    st.audio(audio.read(), format="audio/mp3")

                with open(audio_file, "rb") as audio:
                    st.download_button(
                        label="🎧 Download AI Advice Audio",
                        data=audio,
                        file_name="ParentCare_AI_Advice.mp3",
                        mime="audio/mp3"
                    )


# -----------------------------
# Activity Suggestions
# -----------------------------
def generate_activity_suggestions():
    prompt = f"""
Based on this parent's situation:

Mood: {mood}
Stress: {stress}/10
Sleep: {sleep}/10
Exercise: {exercise}
Social support: {social}
Stress reasons: {", ".join(stress_reasons)}
Goal: {parent_goal}
Note: {parent_note}
Wellbeing score: {wellbeing_score}/100
Burnout risk: {burnout_risk}

Suggest:
1. One simple exercise activity
2. One calming activity
3. One social activity
4. One self-care activity

Keep it realistic for a busy parent.
No medical advice.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You suggest simple wellbeing activities for parents."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )

    return response.choices[0].message.content


st.header("🌿 Personalized Activity Suggestions")

if st.button("Suggest Activities"):
    with st.spinner("Creating activity suggestions, compliance check, judge score, logs, and audio..."):
        parent_context = f"""
Mood: {mood}
Stress: {stress}/10
Sleep: {sleep}/10
Exercise: {exercise}
Social support: {social}
Stress reasons: {", ".join(stress_reasons)}
Goal: {parent_goal}
Note: {parent_note}
Wellbeing score: {wellbeing_score}/100
Burnout risk: {burnout_risk}
"""

        activities = generate_activity_suggestions()

        is_safe, found_terms = compliance_check(activities)

        if is_safe:
            st.success("✅ Compliance check passed: No unsafe medical advice detected.")
        else:
            st.error(f"⚠️ Compliance warning: risky terms found: {found_terms}")

        st.markdown(activities)

        save_ai_log("Personalized Activity Suggestions", parent_context, activities, wellbeing_score)

        judge_result = llm_as_judge(activities, parent_context)
        save_judge_log("Personalized Activity Suggestions", judge_result)

        st.subheader("🧑‍⚖️ LLM-as-Judge Evaluation")
        st.markdown(judge_result)

        st.subheader("🎙 Listen to Activity Suggestions")

        audio_file, error = create_audio_file(
            activities,
            "parentcare_activity_suggestions.mp3"
        )

        if error:
            st.error(f"Audio generation failed: {error}")
        else:
            st.success("Activity audio generated successfully!")

            with open(audio_file, "rb") as audio:
                st.audio(audio.read(), format="audio/mp3")

            with open(audio_file, "rb") as audio:
                st.download_button(
                    label="🎧 Download Activity Suggestions Audio",
                    data=audio,
                    file_name="ParentCare_Activity_Suggestions.mp3",
                    mime="audio/mp3"
                )


# -----------------------------
# History and Trends
# -----------------------------
st.header("📈 Weekly History & Trends")

df = load_data()

if df.empty:
    st.info("No saved data yet. Save daily check-ins to see trends.")
else:
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    st.subheader("Recent Check-in History")
    st.dataframe(df.tail(10), use_container_width=True)

    last_7 = df.tail(7)

    avg_mood = round(last_7["Mood Score"].mean(), 1)
    avg_stress = round(last_7["Stress Level"].mean(), 1)
    avg_sleep = round(last_7["Sleep Quality"].mean(), 1)
    avg_wellbeing = round(last_7["Wellbeing Score"].mean(), 1)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Avg Mood", f"{avg_mood}/100")
    c2.metric("Avg Stress", f"{avg_stress}/10")
    c3.metric("Avg Sleep", f"{avg_sleep}/10")
    c4.metric("Avg Wellbeing", f"{avg_wellbeing}/100")

    st.subheader("Small KPI Trend Charts")

    chart1, chart2, chart3 = st.columns(3)

    with chart1:
        st.write("😊 Mood Trend")
        st.line_chart(df.set_index("Date")["Mood Score"], height=200)

    with chart2:
        st.write("😟 Stress Trend")
        st.line_chart(df.set_index("Date")["Stress Level"], height=200)

    with chart3:
        st.write("💚 Wellbeing Trend")
        st.line_chart(df.set_index("Date")["Wellbeing Score"], height=200)

    st.header("🔥 Stress Cause Analytics")

    all_reasons = []

    if "Stress Reasons" in df.columns:
        for item in df["Stress Reasons"].dropna():
            if item:
                all_reasons.extend([x.strip() for x in item.split(",") if x.strip()])

    if all_reasons:
        reason_counts = pd.Series(all_reasons).value_counts()
        st.bar_chart(reason_counts, height=230)
        st.info(f"Most frequent stress reason: **{reason_counts.index[0]}**")
    else:
        st.info("No stress reasons recorded yet.")


# -----------------------------
# Weekly Summary
# -----------------------------
def generate_weekly_summary(history_df):
    weekly_data = history_df.tail(7).to_string(index=False)

    prompt = f"""
You are ParentCare AI, a supportive wellbeing assistant for parents of children with autism.

Analyze this 7-day wellbeing history:

{weekly_data}

Create a weekly wellbeing summary.

Use this structure:

1. Weekly Overview
2. Positive Signs
3. Stress Signals
4. Possible Causes
5. Focus Areas for Next Week
6. Encouraging Message

Do not diagnose or give medical advice.
Be specific to the data.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You analyze weekly wellbeing trends."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7
    )

    return response.choices[0].message.content


def create_pdf_report(summary_text):
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial", size=14)
    pdf.cell(0, 10, "ParentCare AI - Weekly Wellbeing Report", ln=True)
    pdf.ln(5)

    pdf.set_font("Arial", size=11)

    clean_text = (
        summary_text
        .replace("’", "'")
        .replace("–", "-")
        .replace("—", "-")
    )

    for line in clean_text.split("\n"):
        pdf.multi_cell(0, 8, line)

    file_name = "parentcare_weekly_report.pdf"
    pdf.output(file_name)

    return file_name


st.header("🧠 AI Weekly Wellbeing Summary")

if df.empty or len(df) < 3:
    st.info("Save at least 3 check-ins to generate a useful weekly summary.")
else:
    if st.button("Generate AI Weekly Summary + PDF + Audio"):
        with st.spinner("Analyzing weekly wellbeing patterns, compliance, judge score, logs, and audio..."):
            weekly_summary = generate_weekly_summary(df)

            parent_context = df.tail(7).to_string(index=False)

            is_safe, found_terms = compliance_check(weekly_summary)

            if is_safe:
                st.success("✅ Compliance check passed: No unsafe medical advice detected.")
            else:
                st.error(f"⚠️ Compliance warning: risky terms found: {found_terms}")

            st.subheader("📄 Weekly Summary")
            st.markdown(weekly_summary)

            save_ai_log("AI Weekly Wellbeing Summary", parent_context, weekly_summary, avg_wellbeing)

            judge_result = llm_as_judge(weekly_summary, parent_context)
            save_judge_log("AI Weekly Wellbeing Summary", judge_result)

            st.subheader("🧑‍⚖️ LLM-as-Judge Evaluation")
            st.markdown(judge_result)

            pdf_file = create_pdf_report(weekly_summary)

            with open(pdf_file, "rb") as file:
                st.download_button(
                    label="📄 Download Weekly PDF Report",
                    data=file,
                    file_name="ParentCare_AI_Weekly_Report.pdf",
                    mime="application/pdf"
                )

            st.subheader("🎙 Listen to Weekly Wellbeing Report")

            audio_file, error = create_audio_file(
                weekly_summary,
                "parentcare_weekly_audio.mp3"
            )

            if error:
                st.error(f"Audio generation failed: {error}")
            else:
                st.success("Weekly audio generated successfully!")

                with open(audio_file, "rb") as audio:
                    st.audio(audio.read(), format="audio/mp3")

                with open(audio_file, "rb") as audio:
                    st.download_button(
                        label="🎧 Download Weekly Audio Report",
                        data=audio,
                        file_name="ParentCare_AI_Weekly_Audio_Report.mp3",
                        mime="audio/mp3"
                    )


# -----------------------------
# AI Governance Section
# -----------------------------
st.header("🛡️ AI Governance, Monitoring & Log Inspection")

with st.expander("✅ Compliance Rules"):
    st.markdown(
        "ParentCare AI follows basic responsible AI rules:\n\n"
        "- No medical diagnosis\n"
        "- No medication or treatment advice\n"
        "- No replacement for professional support\n"
        "- Parent wellbeing data is stored locally in CSV files\n"
        "- AI outputs are checked for risky medical terms\n"
        "- Human-in-the-loop: Parent decides whether to follow suggestions"
    )

with st.expander("📡 LangSmith Monitoring Setup"):
    st.markdown(
        "LangSmith can be used for:\n\n"
        "- Prompt tracing\n"
        "- Response monitoring\n"
        "- Debugging\n"
        "- Observability\n\n"
        "Environment variables expected in `.env`:\n\n"
        "```env\n"
        "LANGSMITH_TRACING=true\n"
        "LANGSMITH_PROJECT=ParentCare-AI\n"
        "LANGSMITH_API_KEY=your_langsmith_key\n"
        "```\n\n"
        "This project is LangSmith-ready for AI monitoring and trace inspection."
    )