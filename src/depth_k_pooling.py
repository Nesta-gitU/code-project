# this file does dept-k-pooling of n trec files
#after this it does llm as a judge on the pooled results
#it stores the results in a qrels file

import os
import re
import json
import time
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple
import pandas as pd
from api_cost_utils.cost_tracker import ExcelBudgetLogger
import litellm, os
from item_utils.item_utils import create_text_field
from tqdm import tqdm
import requests, base64
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from trectools import TrecRun, TrecQrel, TrecPool, TrecPoolMaker
from litellm import completion, Router  # LiteLLM will route to OpenAI using OPENAI_API_KEY


# ---------------------------
# Config (edit as needed)
# ---------------------------
TOPX = 30 #should be 30 for full run giving 90 documents per query, and thus 9000 for 100 queries
OUTDIR = Path("llm_judging")
OUTDIR.mkdir(parents=True, exist_ok=True)

# Example run files (replace with your own)
RUN_FILES = [
    os.path.join(Path(os.getenv("DATA_PATH")),"code-repository/trec_results/trec_results_dense.txt"),
    os.path.join(Path(os.getenv("DATA_PATH")), "code-repository/trec_results/trec_results_image.txt"),
    os.path.join(Path(os.getenv("DATA_PATH")), "code-repository/trec_results/trec_results_sparse.txt")
]

MODEL_A = "gpt-4.1-mini"
#MODEL_B = "gpt-4.1"
#MODEL_C = "gpt-4.1-nano"

USE_IMAGE = False

# Relevance scale (TREC-style)
LABELS = {0, 1, 2}


## log the litellm budget
logger = ExcelBudgetLogger()
litellm.success_callback = [logger]

# ---------------------------
# Helpers: content access
# ---------------------------
def get_query_text(qid: str, query_df: pd.DataFrame) -> str:
    """
    TODO: Return the actual query text for qid.
    Implement this to read from your topics file / store.
    """
    query = query_df["search_term_pt"].iloc[int(qid)]
    
    return query 

def fetch_as_base64(url: str, timeout: int = 10) -> str | None:
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return "data:image/jpeg;base64," + base64.b64encode(r.content).decode("utf-8")
    except Exception:
        return None

def get_doc_text(docid: str, item_df: pd.DataFrame) -> Tuple[str, str | None]:
    """
    Return document text and optionally base64-encoded image.
    """
    text = item_df["text_field"].iloc[int(docid)]
    img_b64 = None

    if USE_IMAGE:
        meta = json.loads(item_df.iloc[int(docid)]["itemMetadata"])
        if meta.get("images"):
            img_url = os.getenv("IMAGE_BASE_PATH") + meta["images"][0]
            img_b64 = fetch_as_base64(img_url)

    return text, img_b64

# ---------------------------
# LLM-as-Judge
# ---------------------------

JUDGE_USER_TEMPLATE_SIMPLE = """
Consider the following food item description:

—BEGIN FOOD ITEM DESCRIPTION—
{dtext}
—END FOOD ITEM DESCRIPTION—

A person typed "{qtext}" into a the search bar of a food delivery app.
Intent: "{description}".

Instruction:
Answer relevance of web content. {narrative}
Note: The query and document text are in Portuguese. Assess relevance regardless of language.

Answer 2 (highly relevant), 1 (partially relevant), or 0 (not relevant).

Your answer:
"""

JUDGE_USER_TEMPLATE_SIMPLE_IMAGE = """
Consider the following food item description, also pay close attention to the image of the food item:

—BEGIN FOOD ITEM DESCRIPTION—
{dtext}
—END FOOD ITEM DESCRIPTION—

A person typed "{qtext}" into a the search bar of a food delivery app.
Intent: "{description}".

Instruction:
Answer relevance of web content. {narrative}
Note: The query and document text are in Portuguese. Assess relevance regardless of language.

Answer 2 (highly relevant), 1 (partially relevant), or 0 (not relevant).

Your answer:
"""

JUDGE_USER_TEMPLATE_UTILITY = """
You're an expert judge. Use commonsense reasoning to determine relevance:

2: Highly relevant
1: Somewhat relevant
0: Not relevant
You can reason about the desribed food items relevance to the query in one or two sentences, but be concise. 
Provide the relevance label and reasoning in the provided JSON format.

Query: "{qtext}"
Intent: "{description} {narrative}"

Passage: "{dtext}"


Instruction:
Is the described food item relevant to the query?
Note: The query and document text are in Portuguese. Assess relevance regardless of language.

Relevance Score:
"""

#
NARATIVE = """Label 2 (highly relevant): Document directly matches the requested food item or a close variant.  
If the query is generic, any main variant counts as highly relevant.  
Label 1 (partially relevant): Document describes an item in the same general food category but differs in style, preparation, or origin.  
Label 0 (not relevant): Document does not describe the requested item or the same food category.  """

NARATIVE_IMAGE = """Label 2 (highly relevant): Document and Image directly match the requested food item or a close variant.  
If the query is generic, any main variant counts as highly relevant.  
Label 1 (partially relevant): Document and Image describe or show an item in the same general food category but differs in style, preparation, or origin.  
Label 0 (not relevant): Document and Image do not describe or show the requested item or the same food category.  """

DESCRIPTION = "Identify documents that describe the food item mentioned in the query."

SCHEMA_SIMPLE = {
        "type": "json_schema",
        "json_schema": {
            "name": "RelevanceJudgmentSimple",
            "schema": {
                "type": "object",
                "properties": {
                    "label": {"type": "integer", "enum": [0, 1, 2]},
                },
                "required": ["label"],
                "additionalProperties": False
            }
        }
    }


SCHEMA_REASONING = {
        "type": "json_schema",
        "json_schema": {
            "name": "RelevanceJudgmentReasoning",
            "schema": {
                "type": "object",
                "properties": {
                    "label": {"type": "integer", "enum": [0, 1, 2]},
                    "rationale": {"type": "string", "maxLength": 1000}
                },
                "required": ["label"],
                "additionalProperties": False
            }
        }
    }

def judge_pair(model: str, qid: str, docid: str, qtext: str, img_url: str, dtext: str, judge_user_template: str, schema: dict, router: Router, retries: int = 2) -> Dict:
    """
    Call the LLM judge for a single (qid, docid). Returns a dict with keys:
    qid, docid, label, confidence, rationale.
    """
    user_msg = judge_user_template.format(qid=qid, docid=docid, qtext=qtext, dtext=dtext, narrative=NARATIVE_IMAGE, description=DESCRIPTION)

    #for testing
    #print(img_url)
    #print(user_msg)

    for attempt in range(retries + 1):
        try:
            if img_url is not None:
                resp = router.completion(
                    model = model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an impartial Information Retrieval assessor. "
                                    "Base the decision only on Query fields and Passage. "
                                    "Be concise and deterministic."
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_msg},
                                {"type": "image_url", "image_url": {"url": img_url}},
                            ]
                        }
                    ],
                    temperature=0.0,
                    max_tokens=1000,
                    response_format=schema,     # strict JSON schema
                )
            else:
                resp = router.completion(
                    model = model,
                    messages=[
                        {"role": "system",
                        "content": ("You are an impartial Information Retrieval assessor. "
                                    "Base the decision only on Query fields and Passage. "
                                    "Be concise and deterministic.")},
                        {"role": "user", "content": user_msg}
                    ],
                    temperature=0.0,
                    max_tokens=1000,
                    response_format=schema,     # strict JSON schema
                )
            text = resp.choices[0].message["content"]
            data = json.loads(text)
            #print(data)
            label = int(data["label"])
            if "rationale" in schema.get("json_schema", {}).get("schema", {}).get("properties", {}):
                rationale = str(data.get("rationale", ""))[:200]
            else:
                rationale = ""
            return {"qid": qid, "docid": docid, "label": label, "confidence": 0, "rationale": rationale}
        except Exception as e:
            print(f"Error on judge_pair (attempt {attempt + 1}/{retries + 1}): {e}")
            pass

        time.sleep(0.2 * (attempt + 1))

    #if all fails throw an error
    raise RuntimeError(f"Failed to judge (qid={qid}, docid={docid}) after {retries + 1} attempts")
    return {"qid": qid, "docid": docid, "label": 0, "confidence": 0, "rationale": "error"}


def judge_pool(pool: Dict[str, List[str]], model: str, item_df: pd.DataFrame, query_df: pd.DataFrame, judge_user_template: str, schema: dict) -> List[Dict]:
    router = Router(
        model_list=[
            {
                "model_name": model,
                "litellm_params": {
                    "model": model,
                    "api_base": os.getenv("API_BASE")
                },
                "rpm": 290,   # requests per minute cap
                "tpm": 80000  # tokens per minute cap (optional)
            }
        ]
    )
    results = []
    for qid, docids in tqdm(pool.items()):
        qtext = get_query_text(qid, query_df)
        for docid in docids:
            dtext, img_url = get_doc_text(docid, item_df)
            results.append(judge_pair(model, qid, docid, qtext, img_url, dtext, judge_user_template, schema, router))
    return results


def write_qrels(judgments: List[Dict], out_path: Path) -> None:
    """
    TREC qrels format: qid 0 docid relevance
    """
    with out_path.open("w", encoding="utf-8") as f:
        for j in judgments:
            f.write(f"{j['qid']} 0 {j['docid']} {j['label']}\n")


# ---------------------------
# Agreement (TrecTools)
# ---------------------------
def print_agreement(qrels_a_path: Path, qrels_b_path: Path) -> None:
    qa = TrecQrel(str(qrels_a_path))
    qb = TrecQrel(str(qrels_b_path))

    print("\n=== Agreement between judges ===")
    print("Overall agreement:", qa.check_agreement(qb))
    print("Fleiss' kappa:", qa.check_kappa(qb))
    print("Confusion matrix (rows A labels 0/1/2 vs cols B 0/1/2):")
    print(qa.check_confusion_matrix(qb))


# ---------------------------
# Main
# ---------------------------
def main() -> None:
    # 1) Load runs
    runs = [TrecRun(p) for p in RUN_FILES]

    #for testing
    #runs = [runs[0]]
    base_path = Path(os.getenv("DATA_PATH"))
    items_df_path = os.path.join(base_path, "5k_items_curated.csv")
    queries_df_path = os.path.join(base_path, "queries_translated.csv")

    items_df = pd.read_csv(items_df_path)
    items_df["text_field"] = items_df.apply(create_text_field, axis=1)

    queries_df = pd.read_csv(queries_df_path)

    # 2) Build pool
    pool_tt = TrecPoolMaker().make_pool(runs, strategy="topX", topX=TOPX)
    pool = pool_tt.pool  # Dict[qid, List[docid]]

    num_pairs = sum(len(docs) for docs in pool.values())
    print(f"Pooled topics: {len(pool)}; total (qid, docid) pairs: {num_pairs}")

    # 4) Judge with two LLMs
    #do nano first cause its cheap and I know I have the budget
    #print(f"Judging with {MODEL_C} …")
    #judgments_c = judge_pool(pool, MODEL_C, items_df, queries_df, JUDGE_USER_TEMPLATE_SIMPLE, SCHEMA_SIMPLE)
    #qrels_c = OUTDIR / f"qrels_{MODEL_C.replace('/','_')}_SIMPLE.txt"
    #write_qrels(judgments_c, qrels_c)

    print(f"Judging with {MODEL_A} …")
    judgments_a = judge_pool(pool, MODEL_A, items_df, queries_df, JUDGE_USER_TEMPLATE_SIMPLE, SCHEMA_SIMPLE)
    qrels_a = OUTDIR / f"qrels_{MODEL_A.replace('/','_')}_SIMPLE_{USE_IMAGE}.txt"
    write_qrels(judgments_a, qrels_a)

    #print(f"Judging with {MODEL_B} …")
    #judgments_b = judge_pool(pool, MODEL_B, items_df, queries_df, JUDGE_USER_TEMPLATE_UTILITY, SCHEMA_REASONING)
    #qrels_b = OUTDIR / f"qrels_{MODEL_B.replace('/','_')}_UTILITY_REASONING.txt"
    #write_qrels(judgments_b, qrels_b)
    #print(f"Wrote QRELs:\n  {qrels_a}\n  {qrels_b}")

    # 6) Agreement stats
    #print_agreement(qrels_a, qrels_b)


if __name__ == "__main__":
    main()
