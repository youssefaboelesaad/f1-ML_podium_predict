"""F1 Graph-RAG assistant: the Streamlit app (Member 4).

Run:  streamlit run app.py

This file only CONNECTS the parts built by the other members. It does not change them:
  Part 1  f1_nlu      understands the message (intent, entities, cache, clarifications)
  Part 2  f1_graph    runs the Cypher template on Neo4j       f1_predict  podium model + explanation
  Part 3  f1_llm      turns the rows into sentences (two models side by side) and logs every turn

Needs: config.txt (Neo4j login), .env (GROQ_API_KEY), and the F1 CSVs in ./data_raw (or F1_DATA_DIR).
"""
import os

import pandas as pd
import streamlit as st

from f1_graph.executor import Neo4jExecutor
from f1_graph.retriever import Retriever
from f1_llm.answer import compare_answers, log_turn, make_llm_fn, turn_record
from f1_llm.config import MODELS, available_models
from f1_nlu.cache import Session, label_of
from f1_nlu.gazetteer import Gazetteer
from f1_nlu.pipeline import NLUPipeline
from f1_predict.explain import explain, pre_race_facts
from f1_predict.predictor import PodiumPredictor
from f1_predict.spec import INPUTS

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("F1_DATA_DIR") or os.path.join(ROOT, "data_raw")
MODEL_PATH = os.path.join(ROOT, "models", "podium_model.joblib")
NLU_MODE = "rule"                     # deployed intent classifier (better measured accuracy than embedding)
API_ERROR = "API connection error"    # the only thing the user sees when a model call fails

st.set_page_config(page_title="F1 Graph-RAG assistant", page_icon="🏁", layout="wide")


# ------------------------------------------------------------------ 1. load everything once
@st.cache_resource(show_spinner="Loading the F1 data...")
def load_nlu():
    return NLUPipeline(Gazetteer.from_csv_dir(DATA_DIR), mode=NLU_MODE)


@st.cache_resource(show_spinner="Connecting to Neo4j...")
def load_retriever():
    return Retriever(Neo4jExecutor())


@st.cache_resource(show_spinner="Loading the saved podium model...")
def load_predictor():
    return PodiumPredictor.from_paths(MODEL_PATH, DATA_DIR)


# ------------------------------------------------------------------ 2. memory of this browser tab
state = st.session_state
if "session" not in state:
    state.session = Session()       # Part 1 entity cache: what follow-ups reuse
    state.messages = []             # the chat thread
    state.topic = None              # last full question, e.g. "who won" (short replies are linked to it)
    state.form = None               # prediction form, pre-filled from the chat
    state.form_number = 0           # new number = new form widgets
    state.result = None             # last prediction shown
    state.view = "Chat"
if "open_view" in state:            # a chat turn asked to switch view
    state.view = state.pop("open_view")


# ------------------------------------------------------------------ 3. sidebar
with st.sidebar:
    st.title("🏁 F1 Graph-RAG")
    st.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)

    models = available_models() or list(MODELS)
    model_a = st.selectbox("Model A", models, index=0)
    model_b = st.selectbox("Model B", models, index=1 if len(models) > 1 else 0)

    st.subheader("Entity cache")
    cache = state.session.snapshot()
    st.table(pd.DataFrame({"value": [", ".join(v) if isinstance(v, list) else (v or "") for v in cache.values()]},
                          index=list(cache.keys())))
    if st.button("New conversation"):
        state.session.clear()
        state.messages, state.topic = [], None
        st.rerun()


# ------------------------------------------------------------------ 4. chat: one turn
def handle_message(text):
    state.messages.append({"role": "user", "text": text})
    nlu = load_nlu().process(text, state.session)

    # Link short replies to the question they belong to. Part 2 picks its query partly from the wording
    # ("who won" -> winners), so an answer to a clarifying question ("monaco") or a follow-up ("2010")
    # is sent together with the last full question ("who won monaco", "who won 2010").
    if nlu.status == "out_of_scope":
        question = text                                         # never changes the topic
    elif nlu.intent_source == "cache":                          # follow-up such as "And in 2020?"
        question = f"{state.topic} {text}" if state.topic else text
    elif nlu.intent_source == "clarification":                  # answer to "Which Grand Prix...?"
        question = state.topic = f"{state.topic} {text}" if state.topic else text
    else:                                                       # a new full question
        question = state.topic = text

    if nlu.status == "ready":                                   # in scope: graph -> two models
        rr = load_retriever().retrieve(nlu, question=question)
        follow_up = nlu.intent_source == "cache"
        answers = compare_answers(text if follow_up else question, nlu, rr, model_a, model_b,
                                  previous_question=state.topic if follow_up else None)
        log_turn(turn_record(text, nlu, rr, answers, extra={"question_used": question}))
        state.messages.append({"role": "assistant", "answers": answers, "nlu": nlu.to_dict(), "rr": rr.to_dict()})

    elif nlu.status == "prediction":                            # open the prediction view, pre-filled
        state.form = load_predictor().prefill(nlu.prefill)
        state.form_number += 1
        state.result = None
        log_turn(turn_record(text, nlu, extra={"prefill": nlu.prefill}))
        state.messages.append({"role": "assistant", "text": "Opening the prediction view with the fields pre-filled."})
        state.open_view = "Prediction"

    else:                                                       # clarify / rephrase / out of scope: no trace
        log_turn(turn_record(text, nlu))
        state.messages.append({"role": "assistant", "text": nlu.message})


# ------------------------------------------------------------------ 5. chat: drawing
def graph_drawing(g):
    """The retrieved nodes and edges in Graphviz (DOT) format."""
    ids = {n["id"]: f"n{i}" for i, n in enumerate(g["nodes"])}
    lines = ["digraph { rankdir=LR; node [shape=box, style=rounded];"]
    for n in g["nodes"]:
        caption = f'{n["label"]}\\n{n["caption"]}'.replace('"', "'")
        lines.append(f'{ids[n["id"]]} [label="{caption}"];')
    for e in g["edges"]:
        lines.append(f'{ids[e["source_id"]]} -> {ids[e["target_id"]]} [label="{e["type"]}"];')
    return "\n".join(lines + ["}"])


def show_trace(nlu, rr):
    with st.expander("Retrieval trace"):
        st.write(f"**Intent:** {nlu['intent']}")
        st.write("**Entities:**", {slot: [label_of(e) for e in items]
                                   for slot, items in nlu["entities"].items() if items})
        st.write(f"**Template:** {rr['template_id']}")
        st.code(rr["cypher"] or "-", language="cypher")
        st.write("**Parameters:**", rr["params"])

        graph = rr.get("graph")
        if graph and graph["nodes"]:                            # graphical result: drawing + tables + statements
            st.graphviz_chart(graph_drawing(graph))
            st.write("**Nodes**")
            st.dataframe(pd.DataFrame(graph["nodes"])[["label", "key", "caption"]], hide_index=True)
            st.write("**Edges**")
            st.dataframe(pd.DataFrame(graph["edges"])[["source", "type", "target"]], hide_index=True)
            st.write("**Relationships**")
            st.code("\n".join(graph["statements"]), language="text")
        st.write("**Raw results**")
        st.dataframe(pd.DataFrame(rr["rows"]), hide_index=True)


def show_message(m):
    with st.chat_message(m["role"]):
        if "text" in m:
            st.write(m["text"])
            return
        for column, answer in zip(st.columns(2), m["answers"]):
            column.caption(f"{answer['model']} ({answer['model_id']})")
            if answer["error"]:
                column.error(API_ERROR)
            column.write(answer["answer"])          # on failure: the facts read directly from the rows
        show_trace(m["nlu"], m["rr"])


def chat_view():
    st.header("Ask about Formula 1 (1950-2024)")
    for m in state.messages:
        show_message(m)
    text = st.chat_input("e.g. How many wins did Hamilton have in 2019?")
    if text:
        with st.spinner("Thinking..."):
            handle_message(text)
        st.rerun()


# ------------------------------------------------------------------ 6. prediction view
def to_number(text, whole):
    """Box text -> number. Empty -> None, not a number -> the text itself (validate() refuses both)."""
    text = text.strip()
    if text == "":
        return None
    try:
        x = float(text)
    except ValueError:
        return text
    return int(x) if whole and x.is_integer() else x


def input_widget(spec, value, source, key):
    label = spec["label"] + (f" ({spec['unit']})" if spec.get("unit") else "")
    if source == "default":
        label = f":gray[{label} (default)]"                     # values the user did not supply are grey
    help_text = spec["help"]
    if spec["type"] == "bool":
        return st.checkbox(label, value=bool(value), help=help_text, key=key)
    help_text += f" Valid range: {spec['min']} to {spec['max']}."
    text = st.text_input(label, value="" if value is None else str(value), help=help_text, key=key)
    return to_number(text, whole=spec["type"] == "int")    # a text box can be left empty, so missing values are refused


def prediction_view():
    st.header("Podium prediction")
    predictor = load_predictor()
    if st.button("New manual form"):
        state.form, state.result = predictor.empty_form(), None
        state.form_number += 1
        st.rerun()
    form = state.form or predictor.empty_form()

    if form.context.get("driver"):
        st.subheader(f"{form.context['driver']} · {form.context.get('race', '')}")
    for w in form.warnings:
        st.info(w)

    with st.form(f"form_{state.form_number}"):
        values, columns = {}, st.columns(3)
        for i, spec in enumerate(INPUTS):
            name = spec["name"]
            with columns[i % 3]:
                values[name] = input_widget(spec, form.inputs.get(name), form.source.get(name),
                                            key=f"{state.form_number}_{name}")
        pressed = st.form_submit_button("Predict", type="primary")

    if pressed:
        out = predictor.predict(values, form=form)              # validates first: errors -> no probability
        if not out.ok:
            state.result = {"errors": out.errors}
            log_turn(turn_record("predict", {}, extra={"inputs": values, "errors": out.errors}))
        else:
            with st.spinner("Explaining the prediction..."):
                facts = pre_race_facts(load_retriever(), out.context)
                llm = make_llm_fn(model_a)
                ex = explain(out, facts, predictor.art["global_shap"], llm)
            state.result = {"out": out, "explanation": ex, "model": model_a}
            log_turn(turn_record("predict", {}, extra={
                "inputs": values, "probability": out.probability, "podium": out.predicted_podium,
                "prompt": ex["prompt"]["text"], "explanation": ex["text"], "model": model_a,
                "error": ex["error"], "llm": llm.last}))

    result = state.result
    if not result:
        return
    if "errors" in result:
        st.error("No prediction. Please fix these values:")
        for e in result["errors"]:
            st.write(f"- **{e['label']}** {e['message']}")
        return

    out, ex = result["out"], result["explanation"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Podium probability", f"{out.probability:.0%}")
    c2.metric("Predicted class", "Podium" if out.predicted_podium else "Not podium")
    actual = out.context.get("actual_finish")
    c3.metric("Actual finish", f"P{actual}" if actual else "Unknown")
    st.caption(f"Threshold from Milestone 1: {out.threshold:.2f}")

    left, right = st.columns(2)
    with left:
        st.write("**Local explanation (SHAP)**")
        st.pyplot(predictor.shap_figure(out), clear_figure=True)
    with right:
        st.write(f"**Explanation** ({result['model']})")
        if ex["error"]:
            st.error(API_ERROR)
        st.write(ex["text"])
        st.caption("A large contribution means the model relies on that feature, not that it causes a podium.")


# ------------------------------------------------------------------ 7. start
if not os.path.exists(os.path.join(DATA_DIR, "races.csv")):
    st.error(f"F1 CSVs not found in {DATA_DIR}. Put them in a folder named data_raw next to app.py.")
elif not (os.path.exists(os.path.join(ROOT, "config.txt")) or os.environ.get("NEO4J_URI")):
    st.error("Neo4j login not found. Create config.txt with URI=, USERNAME= and PASSWORD= lines.")
elif state.view == "Chat":
    chat_view()
else:
    prediction_view()