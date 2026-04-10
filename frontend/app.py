import streamlit as st
from api_client import (
    translate,
    switch_model,
    get_current_model,
    submit_feedback,
    health_check,
)

# Page configuration
st.set_page_config(
    page_title="SAS to Python Translator",
    page_icon="<>",
    layout="wide",
)

# Title and description
st.title("SAS to Python Translator")
st.markdown("Transform legacy SAS code into modern Python using AI models")

# ── Sidebar ──
with st.sidebar:
    st.header("Settings")

    model = st.selectbox(
        "Translation Model",
        ["DeepSeek 6.7B", "Qwen 1.5B", "Llama 3.1 8B"],
        help="Select which AI model to use for translation",
    )

    if "active_model" not in st.session_state:
        st.session_state.active_model = get_current_model() or "Qwen 1.5B"

    if model != st.session_state.active_model:
        with st.spinner(f"Switching to {model}... (this may take a minute)"):
            result = switch_model(model)
            if result.get("status") == "success":
                st.session_state.active_model = model
                st.success(f"Switched to {model}")
            else:
                st.error(f"Switch failed: {result.get('message', 'Unknown error')}")

    st.markdown("---")

    status = health_check()
    if status and status.get("initialized"):
        st.success("Backend Online")
    else:
        st.error("Backend Offline")
        st.caption("Start with: `python -m uvicorn backend.main:app --reload --port 8000`")

    st.markdown("---")
    st.subheader("About")
    st.caption("""
    This tool translates SAS code to Python using AI models.

    **Features:**
    - 3 different model options
    - Hybrid RAG retrieval
    - Handles PROC steps and DATA steps
    - Generates pandas-compatible code
    - User feedback collection
    """)
    st.markdown("---")
    st.caption("Tip: Start with short code snippets to test the models")

# ── Session State ──
if "python_output" not in st.session_state:
    st.session_state.python_output = ""
if "sas_input" not in st.session_state:
    st.session_state.sas_input = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "feedback_given" not in st.session_state:
    st.session_state.feedback_given = False

# ── Main Layout ──
col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("SAS Code Input")

    uploaded_file = st.file_uploader(
        "Upload a .sas file", type=["sas", "txt"], key="sas_file"
    )
    if uploaded_file is not None:
        file_content = uploaded_file.read().decode("utf-8")
        if file_content != st.session_state.sas_input:
            st.session_state.sas_input = file_content
            st.rerun()

    sas_input = st.text_area(
        "Or paste your SAS code here:",
        value=st.session_state.sas_input,
        height=300,
        placeholder="Example:\nPROC MEANS data=mydata;\n    VAR amount;\nRUN;",
        key="sas_code_input",
    )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("Clear", use_container_width=True):
            st.session_state.sas_input = ""
            st.session_state.python_output = ""
            st.session_state.last_result = None
            st.session_state.feedback_given = False
            st.rerun()

    st.markdown("")
    translate_clicked = st.button(
        "Translate to Python", type="primary", use_container_width=True
    )

with col2:
    st.subheader("Python Code Output")

    if translate_clicked:
        if not sas_input.strip():
            st.warning("Please enter some SAS code first!")
            st.session_state.python_output = ""
            st.session_state.last_result = None
        else:
            with st.spinner(f"Translating with {model}..."):
                result = translate(sas_input)
                st.session_state.python_output = result.get("python_code", "")
                st.session_state.last_result = result
                st.session_state.feedback_given = False

    if st.session_state.python_output:
        result = st.session_state.last_result

        if result and result.get("success"):
            st.success("Valid Python syntax")
        elif result and not result.get("success"):
            st.warning(f"{result.get('error_message', 'Syntax issue detected')}")

        if result and result.get("warnings"):
            for w in result["warnings"]:
                st.caption(f"{w}")

        st.code(st.session_state.python_output, language="python", line_numbers=True)

        st.download_button(
            label="Download Python Code",
            data=st.session_state.python_output,
            file_name="translated_code.py",
            mime="text/x-python",
            use_container_width=True,
        )

        # Feedback
        if result and result.get("audit_log_id") and not st.session_state.feedback_given:
            st.markdown("---")
            st.caption("**Was this translation helpful?**")
            fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 3])
            with fb_col1:
                if st.button("Helpful", use_container_width=True, key="thumbs_up"):
                    resp = submit_feedback(result["audit_log_id"], helpful=True)
                    if resp.get("status") == "saved":
                        st.session_state.feedback_given = True
                        st.rerun()
            with fb_col2:
                if st.button("Not helpful", use_container_width=True, key="thumbs_down"):
                    resp = submit_feedback(result["audit_log_id"], helpful=False)
                    if resp.get("status") == "saved":
                        st.session_state.feedback_given = True
                        st.rerun()
            with fb_col3:
                comment = st.text_input(
                    "Optional comment", placeholder="Any feedback?",
                    key="fb_comment", label_visibility="collapsed"
                )
                if comment:
                    submit_feedback(result["audit_log_id"], helpful=True, comment=comment)
                    st.session_state.feedback_given = True
                    st.rerun()
        elif st.session_state.feedback_given:
            st.success("Thanks for the feedback!")
    else:
        st.info("Enter SAS code and click 'Translate to Python' to see results")

# ── Footer ──
st.markdown("---")
col_a, col_b, col_c, col_d = st.columns(4)
with col_a:
    st.metric("Current Model", model)
with col_b:
    if st.session_state.last_result:
        ms = st.session_state.last_result.get("processing_time_ms", 0)
        st.metric("Processing Time", f"{ms}ms")
with col_c:
    if st.session_state.last_result:
        rag = st.session_state.last_result.get("rag_examples_used", 0)
        st.metric("RAG Examples", rag)
with col_d:
    if sas_input:
        st.metric("Input Size", f"{len(sas_input)} chars")

st.caption("Student Project - SAS to Python Translation - AI-Powered")
# Developed by Basavraj Kotrashetti
