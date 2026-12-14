"""Streamlit demo for the RTI router:  streamlit run app.py   (uses the same model as the API)."""

import json
from pathlib import Path

import streamlit as st

from rti_router.labels import AUTHORITIES
from rti_router.models import HybridRouter, route

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "artifacts" / "router_meta.json").read_text(encoding="utf-8"))
EXAMPLES = [
    "আমার আধার কার্ডে ঠিকানা পরিবর্তনের আবেদন বারবার বাতিল হচ্ছে।",
    "বাতিল করা ট্রেনের টিকিটের টাকা এখনও ফেরত পাইনি।",
    "My PF claim was rejected three times because of a name mismatch.",
    "Customs at the airport seized my gold chain. I want a copy of the seizure memo.",
]


@st.cache_resource(show_spinner="Loading the multilingual encoder…")
def load_router() -> HybridRouter:
    return HybridRouter.load(ROOT / "artifacts" / "router.joblib")


st.set_page_config(page_title="RTI Router", page_icon="🏛️", layout="centered")
st.title("RTI application router")
st.caption(
    f"Routes English or Bengali RTI applications to one of {len(AUTHORITIES)} central public authorities. "
    f"Below {META['threshold']:.0%} confidence, the application goes to a human reviewer."
)

example = st.selectbox("Try an example", ["(write your own)", *EXAMPLES])
text = st.text_area("Application text", value="" if example.startswith("(") else example, height=120)

if st.button("Route", type="primary", disabled=not text.strip()):
    result = route(load_router(), [text.strip()], threshold=META["threshold"])[0]
    if result.needs_review:
        st.warning(f"Low confidence ({result.confidence:.0%}). Best guess: **{result.authority}**. Sent for human review.")
    else:
        st.success(f"Forward to **{result.authority}** ({result.confidence:.0%} confidence)")
    st.write("Language detected:", {"bn": "Bengali", "en": "English"}.get(result.language, "unknown"))
    st.table([{"Alternative": a["authority"], "Confidence": f"{a['confidence']:.0%}"} for a in result.alternatives])
