import asyncio
import os
import glob
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from tools import load_csv
from agent import root_agent

load_dotenv()

try:
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "FALSE"
except Exception:
    pass  # no secrets file locally — .env already handled it

APP_NAME = "athena"
USER_ID = "user1"

st.set_page_config(page_title="Athena — Data Analysis Agent", layout="wide")

st.title("🦉 Athena")
st.caption("An autonomous data analyst. Upload a CSV and watch it explore the data on its own — "
           "profiling, forming questions, writing and running code, and reporting what it finds.")


async def analyze(prompt, left, right):
    """Runs the agent and streams each step into the two panels as it happens."""
    session_service = InMemorySessionService()
    session_id = "s1"
    await session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=session_service)
    message = types.Content(role="user", parts=[types.Part(text=prompt)])

    final_report = ""
    try:
        async for event in runner.run_async(
            user_id=USER_ID, session_id=session_id, new_message=message
        ):
            if not (event.content and event.content.parts):
                continue
            for part in event.content.parts:
                if part.function_call:
                    fc = part.function_call
                    with left:
                        if fc.name == "run_python":
                            code = dict(fc.args).get("code", "")
                            with st.expander("🔧 run_python — code the agent wrote", expanded=False):
                                st.code(code, language="python")
                        else:
                            st.info(f"🔍 Calling `{fc.name}`")
                elif part.function_response:
                    resp = part.function_response.response or {}
                    out = resp.get("output")
                    if out and str(out).strip():
                        with left:
                            st.text(str(out)[:1500])
                    chart = resp.get("chart_file")
                    if chart and os.path.exists(chart):
                        with right:
                            st.image(chart, use_container_width=True)
                elif part.text and part.text.strip():
                    final_report = part.text
                    with left:
                        st.markdown(part.text)
    except Exception as e:
        msg = str(e)
        if "503" in msg or "UNAVAILABLE" in msg:
            with left:
                st.warning("⚠️ Gemini is briefly overloaded (503). This is a temporary Google-side "
                           "spike — click **Analyze with Athena** again to retry.")
        elif "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            with left:
                st.warning("⚠️ Hit the free-tier rate limit. Wait ~30s and click Analyze again.")
        else:
            with left:
                st.error(f"Run stopped: {type(e).__name__}: {msg[:300]}")
    return final_report


uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded is not None:
    with open("uploaded.csv", "wb") as f:
        f.write(uploaded.getbuffer())
    df = pd.read_csv("uploaded.csv")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing cells", int(df.isnull().sum().sum()))

    with st.expander("Preview data", expanded=False):
        st.dataframe(df.head(10), use_container_width=True)

    if st.button("Analyze with Athena", type="primary"):
        # clean up charts from any previous run
        for f in glob.glob(os.path.join("charts", "*.png")):
            try:
                os.remove(f)
            except OSError:
                pass

        load_csv("uploaded.csv")

        left_col, right_col = st.columns([1, 1])
        left_col.subheader("🧠 Agent Reasoning")
        right_col.subheader("📊 Charts & Report")

        with st.spinner("Athena is analyzing… (free-tier pacing means brief pauses between steps)"):
            report = asyncio.run(analyze(
                "Analyze this dataset and tell me the most interesting findings.",
                left_col, right_col,
            ))

        with right_col:
            st.success("Analysis complete")
            st.markdown("### 📋 Final Report")
            st.markdown(report)