"""part_d.py -- Part D Tasks 1-4: LLM Client Demos, Ticket Classification, Extraction, and Policy RAG.

Produces:
  - outputs/ticket_classification.csv
  - outputs/ticket_extractions.jsonl
  - outputs/rag_eval.csv
"""
import glob
import json
import os
import re
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm, get_stats, reset_stats
from policy_rag import build_policy_collection, retrieve_from_collection

RAW_DIR = os.path.join("data", "raw")
POLICY_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"
VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]


class TicketRecord(BaseModel):
    """Structured schema for support ticket extraction."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def lc_messages_to_dicts(prompt_value) -> list[dict[str, str]]:
    """Convert a LangChain PromptValue into OpenAI-style message dictionaries."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": role_map.get(m.type, m.type), "content": m.content}
        for m in prompt_value.to_messages()
    ]


def invoke_mock_chain(prompt_value) -> str:
    """Plain Python callable used inside LangChain LCEL pipes."""
    return call_llm(lc_messages_to_dicts(prompt_value))


def run_task1_demos() -> None:
    """Run and print the four required client demonstrations (401/404, length, memory, 429 retries)."""
    print("=== TASK 1: CLIENT DEMONSTRATIONS ===")

    # (a) 401 and 404
    mock_llm.reset()
    r401 = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    r404 = mock_llm.post(
        "https://openrouter.ai/api/v1/wrong_endpoint",
        headers={"Authorization": "Bearer test", "Content-Type": "application/json"},
        json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    print(f"(a) Missing Authorization status={r401.status_code}, Wrong URL status={r404.status_code}")

    # (b) max_tokens=3 -> finish_reason="length"
    mock_llm.reset()
    reset_stats()
    short_text = call_llm(
        [{"role": "user", "content": "Please explain what you can help me with today."}],
        max_tokens=3,
    )
    print(f"(b) max_tokens=3 -> finish_reason={get_stats()['last_finish_reason']}, reply={short_text!r}")

    # (c) Statelessness / memory
    mock_llm.reset()
    ans_alone = call_llm([{"role": "user", "content": "What is my name?"}])
    ans_with_hist = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Hello Asha! How can I help?"},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) Alone={ans_alone!r} | With history={ans_with_hist!r}")

    # (d) 30 calls -> 3 rate limits -> 33 total post() calls
    mock_llm.reset()
    reset_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    print(
        f"(d) 30 logical calls -> retries_recovered={get_stats()['rate_limits_recovered']}, "
        f"total_post_calls={mock_llm._state['calls']}"
    )
    assert get_stats()["rate_limits_recovered"] == 3
    assert mock_llm._state["calls"] == 33


def run_task2_classification() -> None:
    """Compare weak, strong zero-shot, and few-shot prompts on the 146 readable tickets."""
    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets[tickets["text"] != "..."].copy().reset_index(drop=True)
    examples_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))
    examples_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in examples_df.iterrows()
    )

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are an experienced Tata Play support desk triage specialist. "
        "Your task is to classify each customer support ticket into exactly one of these four "
        "allowed categories: billing, signal, plan_change, cancellation. "
        "Respond with only the label and nothing else. Do not invent or create new labels."
    )
    few_sys = zero_sys + "\n\nExamples:\n" + examples_block

    results = {}
    for name, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        reset_stats()
        prompt = ChatPromptTemplate.from_messages([
            ("system", sys_prompt),
            ("human", "{ticket_text}"),
        ])
        chain = prompt | invoke_mock_chain | StrOutputParser()
        preds = [chain.invoke({"ticket_text": t}).strip() for t in readable["text"]]
        valid_count = sum(p in VALID_LABELS for p in preds)
        correct_count = sum(p == y for p, y in zip(preds, readable["true_category"]))
        acc = correct_count / len(readable) * 100
        results[name] = {
            "preds": preds,
            "valid": valid_count,
            "correct": correct_count,
            "acc": acc,
            "retries": get_stats()["rate_limits_recovered"],
        }

    print("\n=== TASK 2: TICKET CLASSIFICATION (146 READABLE TICKETS) ===")
    for name in ["weak", "zero_shot", "few_shot"]:
        r = results[name]
        print(
            f"  {name:10s}: valid={r['valid']}/146, correct={r['correct']}/146 "
            f"({r['acc']:.2f}%), rate_limits_recovered={r['retries']}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": results["zero_shot"]["preds"],
        "few_shot": results["few_shot"]["preds"],
    })
    out_path = os.path.join(OUT_DIR, "ticket_classification.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out_df)} rows).")

    wrong = readable[out_df["few_shot"] != out_df["true_category"]].copy()
    wrong["few_shot_pred"] = out_df.loc[wrong.index, "few_shot"]
    print("Misclassified by few-shot:")
    for _, row in wrong.iterrows():
        print(
            f"  {row['ticket_id']} | true={row['true_category']} | pred={row['few_shot_pred']} | "
            f"text={row['text']}"
        )


def run_task3_extraction() -> None:
    """Demonstrate Pydantic validation and run extraction with retry on all 150 tickets."""
    print("\n=== TASK 3: PYDANTIC VALIDATION DEMOS ===")
    r1 = TicketRecord(subscriber_id=None, category="signal", urgency="3", wants_refund=False)
    print(f"  Coercion ('3' -> int): urgency={r1.urgency!r} (type={type(r1.urgency).__name__})")

    for label, payload in [
        ("urgency=9", {"subscriber_id": None, "category": "signal", "urgency": 9, "wants_refund": False}),
        ("category='refund'", {"subscriber_id": None, "category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**payload)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"  {label} -> ValidationError field={err['loc']}, type={err['type']}, msg={err['msg']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract structured fields from the support ticket.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    mock_llm.reset()
    reset_stats()

    first_pass = 0
    retry_pass = 0
    manual_review = 0
    first_fail_non_json = 0
    first_fail_chatty = 0
    first_fail_unreadable = 0
    first_fail_schema = 0
    first_fail_urgency7 = 0
    first_fail_bad_cat = 0

    records_out = []
    valid_records: list[TicketRecord] = []

    for _, row in tickets.iterrows():
        tid = row["ticket_id"]
        text = str(row["text"])
        messages = lc_messages_to_dicts(prompt.invoke({"ticket_text": text}))

        parsed_rec: Optional[TicketRecord] = None
        attempts = 0
        for attempt in range(3):
            attempts = attempt + 1
            raw_reply = call_llm(messages)
            try:
                parsed_rec = parser.parse(raw_reply)
                if attempt == 0:
                    first_pass += 1
                else:
                    retry_pass += 1
                break
            except (OutputParserException, ValidationError, Exception) as exc:
                if attempt == 0:
                    try:
                        obj = json.loads(raw_reply)
                        first_fail_schema += 1
                        if obj.get("urgency") == 7:
                            first_fail_urgency7 += 1
                        elif obj.get("category") not in VALID_LABELS + ["other"]:
                            first_fail_bad_cat += 1
                    except Exception:
                        first_fail_non_json += 1
                        if text.strip() == "...":
                            first_fail_unreadable += 1
                        else:
                            first_fail_chatty += 1

                if attempt < 2:
                    messages.append({"role": "assistant", "content": raw_reply})
                    messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

        if parsed_rec is not None:
            status = "valid"
            valid_records.append(parsed_rec)
            rec_payload = json.loads(parsed_rec.model_dump_json())
        else:
            status = "manual_review"
            manual_review += 1
            rec_payload = None

        records_out.append({
            "ticket_id": tid,
            "status": status,
            "attempts": attempts,
            "record": rec_payload,
        })

    out_path = os.path.join(OUT_DIR, "ticket_extractions.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for item in records_out:
            f.write(json.dumps(item) + "\n")

    wants_refund_cnt = sum(1 for r in valid_records if r.wants_refund)
    null_sid_cnt = sum(1 for r in valid_records if r.subscriber_id is None)

    print("\n=== TASK 3: EXTRACTION RUN SUMMARY (150 TICKETS) ===")
    print(f"Valid on 1st attempt: {first_pass}")
    print(f"Valid after retry   : {retry_pass}")
    print(f"Manual review       : {manual_review}")
    print(
        f"1st-attempt failures: {first_fail_non_json + first_fail_schema} total "
        f"(non-JSON={first_fail_non_json}: chatty={first_fail_chatty}, unreadable={first_fail_unreadable}; "
        f"schema={first_fail_schema}: urgency_7={first_fail_urgency7}, bad_category={first_fail_bad_cat})"
    )
    print(f"Rate limits recovered: {get_stats()['rate_limits_recovered']}")
    print(f"Among {len(valid_records)} valid: wants_refund=True={wants_refund_cnt}, subscriber_id=None={null_sid_cnt}")
    print(f"Wrote {out_path} ({len(records_out)} lines).")


def keyword_baseline_predict(question: str, policy_texts: dict[str, str]) -> str:
    """Predict the best matching policy file by shared non-stopword token count."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = sorted(policy_texts.keys())[0]
    best_overlap = -1
    for fname in sorted(policy_texts.keys()):
        p_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & p_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


def evaluate_rag_config(
    size: int,
    overlap: int,
    collection_name: str,
    eval_df: pd.DataFrame,
    policy_texts: dict[str, str],
    save_csv: bool = False,
) -> None:
    """Index policies with given chunk config, evaluate retrieval and grounded/ungrounded QA."""
    collection, chunk_counts = build_policy_collection(
        size=size, overlap=overlap, collection_name=collection_name
    )
    total_chunks = sum(chunk_counts.values())
    print(f"\n=== TASK 4: RAG (size={size}, overlap={overlap}) ===")
    print(f"Total chunks={total_chunks}, per file={chunk_counts}")

    answerable = eval_df[eval_df["expected_file"].notna() & (eval_df["expected_file"] != "")].copy()
    unanswerable = eval_df[eval_df["expected_file"].isna() | (eval_df["expected_file"] == "")].copy()

    rows_eval = []
    for _, row in eval_df.iterrows():
        q = str(row["question"])
        exp_file = "" if pd.isna(row["expected_file"]) else str(row["expected_file"])
        exp_fact = "" if pd.isna(row["expected_fact"]) else str(row["expected_fact"])
        hits = retrieve_from_collection(collection, q, k=3)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        hit3 = int(exp_file in [h["source"] for h in hits]) if exp_file else 0
        fact_in_top3 = int(exp_fact.lower() in " ".join(h["text"] for h in hits).lower()) if exp_fact else 0
        rows_eval.append({
            "question": q,
            "expected_file": exp_file,
            "expected_fact": exp_fact,
            "top1_source": top1_src,
            "top1_similarity": top1_sim,
            "hit_at_3": hit3,
            "fact_in_top3": fact_in_top3,
            "hits": hits,
        })

    res_df = pd.DataFrame(rows_eval)
    ans_res = res_df[res_df["expected_file"] != ""]
    unans_res = res_df[res_df["expected_file"] == ""]

    top3_hits = int(ans_res["hit_at_3"].sum())
    top1_hits = int((ans_res["top1_source"] == ans_res["expected_file"]).sum())
    fact_top3_hits = int(ans_res["fact_in_top3"].sum())
    ans_sims = ans_res["top1_similarity"]
    unans_sims = unans_res["top1_similarity"].tolist()

    kw_correct = sum(
        keyword_baseline_predict(r["question"], policy_texts) == r["expected_file"]
        for _, r in ans_res.iterrows()
    )

    print(f"Answerable (12): top-3 file hits={top3_hits}/12, top-1 file hits={top1_hits}/12, fact_in_top3={fact_top3_hits}/12")
    print(f"Answerable top-1 similarity: min={ans_sims.min():.3f}, max={ans_sims.max():.3f}, mean={ans_sims.mean():.3f}")
    print(f"Unanswerable (4) top-1 similarities: {[round(s, 3) for s in unans_sims]}")
    for _, r in unans_res.iterrows():
        print(f"  unanswerable sim={r['top1_similarity']:.3f} ({r['top1_source']}) | q={r['question']}")
    print(f"Keyword baseline top-1 accuracy: {kw_correct}/12")

    # Calibrate threshold as midpoint between highest unanswerable and lowest answerable (for 400/60 ~0.32)
    threshold = round((ans_sims.min() + max(unans_sims)) / 2, 3) if size == 400 else 0.32
    print(f"Rejection threshold used: {threshold:.3f} (margin={ans_sims.min() - max(unans_sims):.3f})")

    grounded_sys = (
        "POLICY ASSISTANT. You are a Tata Play policy assistant. Answer the customer's question "
        "using ONLY the context below. If the context does not contain enough information, "
        "reply exactly: I don't have enough information to answer that."
    )
    ungrounded_sys = "POLICY ASSISTANT. Answer the question."

    mock_llm.reset()
    reset_stats()
    grounded_answers = []
    ungrounded_answers = []
    for item in rows_eval:
        if item["top1_similarity"] < threshold:
            g_ans = "I don't have enough information to answer that."
        else:
            ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in item["hits"])
            user_msg = f"CONTEXT:\n{ctx_block}\nQUESTION:\n{item['question']}"
            g_ans = call_llm([
                {"role": "system", "content": grounded_sys},
                {"role": "user", "content": user_msg},
            ])
        u_ans = call_llm([
            {"role": "system", "content": ungrounded_sys},
            {"role": "user", "content": item["question"]},
        ])
        grounded_answers.append(g_ans)
        ungrounded_answers.append(u_ans)

    res_df["grounded_answer"] = grounded_answers
    res_df["ungrounded_answer"] = ungrounded_answers

    ans_fact_ok = sum(
        r["expected_fact"].lower() in r["grounded_answer"].lower()
        for _, r in res_df[res_df["expected_file"] != ""].iterrows()
    )
    unans_fallback_ok = sum(
        r["grounded_answer"].strip() == "I don't have enough information to answer that."
        for _, r in res_df[res_df["expected_file"] == ""].iterrows()
    )
    print(f"Grounded answers with expected fact: {ans_fact_ok}/12")
    print(f"Unanswerable exact fallback: {unans_fallback_ok}/4")
    print(f"Sample ungrounded answer: {ungrounded_answers[0]!r}")

    if save_csv:
        out_cols = [
            "question",
            "expected_file",
            "top1_source",
            "top1_similarity",
            "hit_at_3",
            "grounded_answer",
            "ungrounded_answer",
        ]
        rag_out = res_df[out_cols].copy()
        rag_out["top1_similarity"] = rag_out["top1_similarity"].round(4)
        out_path = os.path.join(OUT_DIR, "rag_eval.csv")
        rag_out.to_csv(out_path, index=False)
        print(f"Wrote {out_path} ({len(rag_out)} rows).")


def run_task4_rag() -> None:
    """Run RAG evaluation at (400, 60) and compare against (200, 30)."""
    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv"))
    policy_texts = {}
    for p in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt"))):
        with open(p, "r", encoding="utf-8") as f:
            policy_texts[os.path.basename(p)] = f.read().strip()

    evaluate_rag_config(
        size=400,
        overlap=60,
        collection_name="policies_400_60",
        eval_df=eval_df,
        policy_texts=policy_texts,
        save_csv=True,
    )
    evaluate_rag_config(
        size=200,
        overlap=30,
        collection_name="policies_200_30",
        eval_df=eval_df,
        policy_texts=policy_texts,
        save_csv=False,
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    run_task1_demos()
    run_task2_classification()
    run_task3_extraction()
    run_task4_rag()


if __name__ == "__main__":
    main()
