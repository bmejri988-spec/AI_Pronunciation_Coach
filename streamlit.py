import streamlit as st
import requests

API_PREDICT = "http://127.0.0.1:5000/predict"
API_XAI     = "http://127.0.0.1:5000/xai"
API_HEALTH  = "http://127.0.0.1:5000/health"

st.set_page_config(page_title="Pronunciation Scoring", page_icon="🎙️", layout="centered")

st.title("🎙️ Pronunciation Scoring (Wav2Vec2)")
st.write("Upload a **.wav** file and get **Accuracy / Fluency / Prosodic + Completeness** (0–10).")

# ----------------------------
# API status
# ----------------------------
with st.expander("API status"):
    try:
        r = requests.get(API_HEALTH, timeout=3)
        st.json(r.json())
    except Exception as e:
        st.warning(f"API not reachable: {e}")

# ----------------------------
# Upload + reference text
# ----------------------------
uploaded = st.file_uploader("Upload a WAV file", type=["wav"])

st.subheader("Reference Text (for Completeness)")
ref_text = st.text_input("Enter the expected sentence (optional)", value="")

if uploaded is not None:
    st.audio(uploaded, format="audio/wav")

    colA, colB = st.columns(2)
    do_predict = colA.button("Predict scores")
    do_xai = colB.button("Explain (XAI text)")

    # ----------------------------
    # Predict
    # ----------------------------
    if do_predict:
        with st.spinner("Calling API..."):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), "audio/wav")}
                data = {"ref_text": ref_text}  # can be empty
                resp = requests.post(API_PREDICT, files=files, data=data, timeout=60)

                if resp.status_code != 200:
                    st.error(f"API error ({resp.status_code}): {resp.text}")
                else:
                    out = resp.json()
                    scores = out["scores"]

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Accuracy", f"{scores['accuracy']}/10")
                    c2.metric("Fluency", f"{scores['fluency']}/10")
                    c3.metric("Prosodic", f"{scores['prosodic']}/10")
                    c4.metric("Completeness", "-" if out["completeness"] is None else f"{out['completeness']}/10")

                    st.caption(f"Sample rate: {out.get('sr')} Hz | Samples: {out.get('n_samples')}")

                    st.subheader("ASR Output (Detected Text)")
                    st.write(out.get("hyp_text", ""))

                    if out.get("ref_text"):
                        st.subheader("Reference Text")
                        st.write(out.get("ref_text", ""))
                        st.caption(f"WER: {out.get('wer')}")

            except Exception as e:
                st.error(str(e))

    # ----------------------------
    # XAI (text only)
    # ----------------------------
    if do_xai:
        with st.spinner("Computing saliency segments..."):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), "audio/wav")}
                data = {"k": 5, "seg_ms": 250}
                resp = requests.post(API_XAI, files=files, data=data, timeout=120)

                if resp.status_code != 200:
                    st.error(f"API error ({resp.status_code}): {resp.text}")
                else:
                    out = resp.json()
                    st.subheader("XAI: Top important time segments (per label)")
                    st.caption("Each segment shows where the model is most sensitive in the audio.")

                    segs = out["segments"]
                    for label in ["accuracy", "fluency", "prosodic"]:
                        st.markdown(f"### {label.capitalize()}")
                        st.json(segs[label])

            except Exception as e:
                st.error(str(e))
