"""
Step 12: Streamlit UI.
Run:  streamlit run src/api/streamlit_app.py

Expects the FastAPI service at API_URL (default http://localhost:8000).
"""

import os
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Fact-Check RAG", layout="wide")
st.title("Fact-Check RAG")
st.caption("Evidence-grounded claim verification with hybrid retrieval and citation-faithfulness guardrails")

with st.sidebar:
    st.header("Options")
    top_k = st.slider("Evidence passages", 3, 10, 5)
    st.markdown("---")
    st.markdown("**Pipeline**")
    st.markdown("1. Hybrid retrieval (BM25 + dense + RRF)")
    st.markdown("2. Cross-encoder rerank")
    st.markdown("3. LLM verdict with citations")
    st.markdown("4. Abstention guardrail")

claim = st.text_area("Claim", placeholder="e.g. The Eiffel Tower is located in Paris.", height=100)

if st.button("Verify", type="primary"):
    if not claim.strip():
        st.warning("Enter a claim first.")
    else:
        with st.spinner("Retrieving evidence and generating verdict..."):
            try:
                r = requests.post(f"{API_URL}/verify",
                                  json={"claim": claim, "top_k": top_k},
                                  timeout=120)
                r.raise_for_status()
                data = r.json()
            except requests.exceptions.ConnectionError:
                st.error(f"Cannot reach API at {API_URL}. Start it with: uvicorn src.api.app:app --port 8000")
                st.stop()
            except Exception as e:
                st.error(f"Error: {e}")
                st.stop()

        verdict    = data["verdict"]
        confidence = data["confidence"]
        icon = {"SUPPORTED": "🟢", "REFUTED": "🔴", "NEI": "🟡"}[verdict]

        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown(f"## {icon} {verdict}")
        with c2:
            st.metric("Confidence", f"{confidence:.0%}")

        st.markdown(f"**Explanation:** {data['explanation']}")
        st.markdown("---")
        st.markdown("### Retrieved evidence")

        cited_set = set(data["evidence_ids"])
        for item in data["evidence"]:
            is_cited = item["rank"] in cited_set
            label = f"{'📎' if is_cited else '  '}  [{item['rank']}] {item['page_title']} — sent {item['sentence_id']}  (score {item['score']:.2f})"
            with st.expander(label, expanded=is_cited):
                st.write(item["sentence"])
                if is_cited:
                    st.caption("✅ cited by the verdict")