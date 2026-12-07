"""M9: Gradio demo of the interpretable LogisticRegression.

    python app.py            # start the web UI
    python app.py --smoke    # predict 3 example sentences, write reports/results/demo_smoke.json
"""
import sys

import joblib
import pandas as pd

from src import config
from src.explain import contributions
from src.features import add_text_columns, apply_variants
from src.results import write_json

EXAMPLES = {
    "egyptian_tweet": "انا مبسوط اوي النهارده الحمد لله، اخيرا خلصت الامتحانات 😂",
    "msa_sentence": "شعرت بحزن عميق عندما سمعت خبر وفاة صديقي القديم.",
    "classical_verse": "وما حب الديار شغفن قلبي ولكن حب من سكن الديارا",
}
_bundle = None


def model() -> dict:
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(config.CLASSICAL_LR_MODEL)
    return _bundle


def predict(text: str) -> dict:
    bundle = model()
    df = add_text_columns(pd.DataFrame({"text_raw": [text]}))
    X = bundle["featurizer"].transform(apply_variants(df, bundle["config"].get("variants", [])))
    proba = bundle["clf"].predict_proba(X)[0]
    probs = {label: float(proba[list(bundle["clf"].classes_).index(label)]) for label in config.LABELS}
    pred = max(probs, key=probs.get)
    return {"text": text, "text_norm": df["text_norm"].iloc[0], "pred": pred, "probabilities": probs,
            "top_words": contributions(bundle, df, pred, top=5, block="word")}


def smoke() -> dict:
    out = {"model": "classical_lr", "config": model()["config"],
           "examples": {name: predict(text) for name, text in EXAMPLES.items()}}
    write_json(config.RESULTS_DIR / "demo_smoke.json", out)
    return out


def ui():
    import gradio as gr

    def run(text):
        r = predict(text or "")
        words = pd.DataFrame([(w["feature"], round(w["contribution"], 4)) for w in r["top_words"]],
                             columns=["word", "contribution"])
        return r["pred"], r["probabilities"], words

    with gr.Blocks(title="Arabic emotion detection") as demo:
        gr.Markdown("## Arabic emotion detection (interpretable logistic regression, TF-IDF word + char)")
        text = gr.Textbox(label="Arabic text", lines=4, rtl=True)
        button = gr.Button("Predict")
        pred = gr.Textbox(label="Predicted emotion")
        probs = gr.Label(label="Probability of each class", num_top_classes=len(config.LABELS))
        words = gr.Dataframe(label="Top 5 contributing words", headers=["word", "contribution"])
        button.click(run, inputs=text, outputs=[pred, probs, words])
        gr.Examples(list(EXAMPLES.values()), inputs=text)
    return demo


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        for name, r in smoke()["examples"].items():
            print(name, r["pred"], round(r["probabilities"][r["pred"]], 3), [w["feature"] for w in r["top_words"]])
    else:
        ui().launch()
