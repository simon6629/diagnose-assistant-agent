"""Idempotent ingestion pipeline for NIH lavita/MedQuAD + core primary-care symptom guides.

Uses round-robin sampling across MedQuAD document sources (prioritizing symptom/treatment
records) so small --limit values have broad clinical coverage instead of a single specialty.

Usage:
    uv run python scripts/ingest_medquad.py --limit 1000 --batch-size 64
"""

import argparse
import asyncio
import hashlib
from collections import defaultdict
from typing import Any

import psycopg
from datasets import load_dataset

from app.config import get_settings
from app.rag.embeddings import embed_texts

UPSERT_SQL = """
INSERT INTO knowledge_chunks (
    source_name, focus_entity, question_type, umls_cui,
    question, answer, combined_text, content_hash, embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (content_hash) DO NOTHING;
"""

PRIMARY_CARE_GUIDES: list[dict[str, str]] = [
    {
        "source_name": "PrimaryCare:SymptomGuide",
        "focus_entity": "Dry Cough and Low-Grade Fever",
        "question_type": "symptoms",
        "question": "What are common causes and self-care considerations for a dry cough lasting several days with low-grade fever?",
        "answer": (
            "A dry cough lasting 2 to 7 days accompanied by a mild or low-grade fever is commonly associated "
            "with viral upper respiratory tract infections (such as the common cold, influenza, or COVID-19), "
            "post-viral airway irritation, or mild bronchitis. General non-diagnostic self-care includes resting, "
            "staying well hydrated with warm fluids, using honey (for adults and children over 1 year) or throat lozenges "
            "to soothe throat irritation, and avoiding smoke or airway irritants. People with asthma should monitor "
            "wheezing or inhaler needs closely. Seek GP review if symptoms persist beyond 7-10 days, fever rises above "
            "38.5 C, or symptoms worsen. Seek urgent emergency care immediately for shortness of breath, chest pain, "
            "coughing up blood, or bluish lips."
        ),
    },
    {
        "source_name": "PrimaryCare:SymptomGuide",
        "focus_entity": "Sore Throat",
        "question_type": "symptoms",
        "question": "What are common causes and self-care steps for a mild to moderate sore throat?",
        "answer": (
            "Most sore throats (pharyngitis) are caused by viral infections such as the common cold or flu, "
            "though bacterial infections like streptococcal pharyngitis, dry air, or acid reflux can also contribute. "
            "Supportive self-care includes warm salt-water gargles, drinking plenty of fluids, resting the voice, "
            "and soothing lozenges. Patients with known drug allergies (such as penicillin allergy) should always "
            "inform their GP or pharmacist before taking any antibiotics or over-the-counter remedies. Consult a GP "
            "if a sore throat lasts longer than 5-7 days, is accompanied by high fever, swollen neck glands, or white "
            "patches on the tonsils. Seek immediate emergency care for difficulty swallowing saliva, drooling, muffled "
            "voice, or trouble breathing."
        ),
    },
    {
        "source_name": "PrimaryCare:SymptomGuide",
        "focus_entity": "Headache and Migraine",
        "question_type": "symptoms",
        "question": "What are common causes and warning signs for headache or migraine with photophobia?",
        "answer": (
            "Common primary headaches include tension-type headaches (often mild to moderate bilateral pressure) "
            "and migraines (frequently throbbing pain lasting 4 to 72 hours, often accompanied by sensitivity to light "
            "or sound and mild nausea). Dehydration, poor sleep, eye strain, and viral illness with fever can also "
            "trigger headaches. Supportive measures include resting in a quiet, dark room, drinking water, and applying "
            "a cool compress. See a GP if headaches last several days, recur frequently, or accompany persistent fever. "
            "Seek urgent emergency care for a sudden 'thunderclap' severe headache, stiff neck with high fever, vision "
            "loss, confusion, slurred speech, or weakness on one side of the body."
        ),
    },
    {
        "source_name": "PrimaryCare:SymptomGuide",
        "focus_entity": "Lower Back Pain",
        "question_type": "symptoms",
        "question": "What are common causes and self-care guidance for acute lower back pain with morning stiffness?",
        "answer": (
            "Acute lower back pain lasting days to a few weeks is frequently related to muscle or ligament strain, "
            "poor posture, prolonged sitting, or mild facet joint stiffness that feels worse in the morning. "
            "Evidence-based self-care emphasizes staying gently active (short walks rather than prolonged bed rest), "
            "applying heat packs for stiffness, and avoiding heavy lifting. Consult a GP or physiotherapist if pain "
            "does not improve after 2 weeks or radiates down the leg. Seek urgent medical attention immediately if "
            "back pain is accompanied by numbness in the groin/saddle area, loss of bowel or bladder control, "
            "progressive leg weakness, or unexplained fever."
        ),
    },
    {
        "source_name": "PrimaryCare:SymptomGuide",
        "focus_entity": "Acute Diarrhea and Abdominal Pain",
        "question_type": "symptoms",
        "question": "What are common causes and hydration advice for acute diarrhea with mild abdominal cramping?",
        "answer": (
            "Short-term diarrhea lasting 1 to 3 days with mild abdominal cramping and fatigue is most commonly caused "
            "by viral or bacterial gastroenteritis, food intolerance, or medication side effects. The primary supportive "
            "priority is preventing dehydration using oral rehydration solutions (ORS), water, or clear broths, along "
            "with light bland foods as appetite returns. See a GP if diarrhea lasts more than 48-72 hours, if you cannot "
            "keep fluids down, or if fever is high. Seek urgent care for bloody stools, severe constant abdominal pain, "
            "dizziness upon standing, or signs of severe dehydration (very little urine, dry mouth, confusion)."
        ),
    },
    {
        "source_name": "PrimaryCare:SymptomGuide",
        "focus_entity": "Skin Rash and Itching",
        "question_type": "symptoms",
        "question": "What are common causes and warning signs for a localized itchy skin rash?",
        "answer": (
            "A mild itchy rash on the arms or skin lasting several days may be linked to contact dermatitis (reaction "
            "to soaps, plants, metals, or fabrics), eczema flare-ups, insect bites, fungal infections, or mild viral "
            "rashes. Gentle self-care includes avoiding scratching, washing with mild fragrance-free cleansers, and "
            "applying cool compresses or plain moisturizers. Consult a GP or pharmacist if the rash spreads rapidly, "
            "blisters, oozes pus, or does not improve within a week. Seek immediate emergency care if a rash appears "
            "suddenly alongside lip/tongue/throat swelling, wheezing, dizziness, or difficulty breathing."
        ),
    },
]

PRIORITY_QTYPES = {"symptoms", "treatment", "causes", "information", "prevention"}


def _build_record(row: dict[str, Any]) -> dict[str, str | None] | None:
    question = (row.get("question") or "").strip()
    answer = (row.get("answer") or "").strip()
    if not question or not answer:
        return None

    focus = (row.get("question_focus") or row.get("focus") or "").strip() or None
    qtype = (row.get("question_type") or "").strip().lower() or None
    source = (row.get("document_source") or "MedQuAD").strip()
    umls_cui = (row.get("umls_cui") or "").strip() or None

    combined = f"Topic: {focus or 'General'}\nType: {qtype or 'general'}\nQ: {question}\nA: {answer}"
    content_hash = hashlib.sha256(combined.encode("utf-8")).hexdigest()
    return {
        "source_name": f"MedQuAD:{source}",
        "focus_entity": focus,
        "question_type": qtype,
        "umls_cui": umls_cui,
        "question": question,
        "answer": answer,
        "combined_text": combined,
        "content_hash": content_hash,
    }


def _build_primary_care_records() -> list[dict[str, str | None]]:
    out: list[dict[str, str | None]] = []
    for item in PRIMARY_CARE_GUIDES:
        combined = (
            f"Topic: {item['focus_entity']}\nType: {item['question_type']}\n"
            f"Q: {item['question']}\nA: {item['answer']}"
        )
        out.append(
            {
                "source_name": item["source_name"],
                "focus_entity": item["focus_entity"],
                "question_type": item["question_type"],
                "umls_cui": None,
                "question": item["question"],
                "answer": item["answer"],
                "combined_text": combined,
                "content_hash": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
            }
        )
    return out


async def ingest(limit: int | None, batch_size: int, include_primary_care: bool) -> None:
    settings = get_settings()
    records: list[dict[str, str | None]] = []

    if include_primary_care:
        records.extend(_build_primary_care_records())

    print("Loading lavita/MedQuAD from HuggingFace...")
    ds = load_dataset("lavita/MedQuAD", split="train")

    buckets: dict[str, list[dict[str, str | None]]] = defaultdict(list)
    for row in ds:
        rec = _build_record(row)
        if rec is None:
            continue
        key = rec["source_name"] or "MedQuAD"
        # Put symptom/treatment/causes QAs at the front of each source bucket
        if rec["question_type"] in PRIORITY_QTYPES:
            buckets[key].insert(0, rec)
        else:
            buckets[key].append(rec)

    # Round-robin across MedQuAD sources for balanced clinical coverage
    source_keys = sorted(buckets.keys())
    idx = 0
    while True:
        added = False
        for key in source_keys:
            if idx < len(buckets[key]):
                records.append(buckets[key][idx])
                added = True
                if limit and len(records) >= limit:
                    break
        if not added or (limit and len(records) >= limit):
            break
        idx += 1

    print(
        f"Prepared {len(records)} balanced QA records across {len(source_keys)} MedQuAD sources "
        f"(+ primary care guides={include_primary_care})."
    )

    async with await psycopg.AsyncConnection.connect(settings.database_url) as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT content_hash FROM knowledge_chunks;")
            existing_hashes = {r[0] for r in await cur.fetchall()}

        pending = [r for r in records if r["content_hash"] not in existing_hashes]
        print(f"Skipping {len(records) - len(pending)} existing records; ingesting {len(pending)} new.")

        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            vectors = await embed_texts([b["combined_text"] or "" for b in batch])

            async with conn.cursor() as cur:
                for rec, vec in zip(batch, vectors, strict=True):
                    vec_literal = "[" + ",".join(f"{v:.8f}" for v in vec) + "]"
                    await cur.execute(
                        UPSERT_SQL,
                        (
                            rec["source_name"],
                            rec["focus_entity"],
                            rec["question_type"],
                            rec["umls_cui"],
                            rec["question"],
                            rec["answer"],
                            rec["combined_text"],
                            rec["content_hash"],
                            vec_literal,
                        ),
                    )
            await conn.commit()
            print(f"Committed batch {i + len(batch)} / {len(pending)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest balanced MedQuAD + primary-care guides into pgvector.")
    parser.add_argument("--limit", type=int, default=1000, help="Max total rows to ingest (0 = all).")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size.")
    parser.add_argument(
        "--no-primary-care",
        action="store_true",
        help="Skip seeding the built-in common primary-care symptom guides.",
    )
    args = parser.parse_args()
    asyncio.run(
        ingest(
            limit=args.limit or None,
            batch_size=args.batch_size,
            include_primary_care=not args.no_primary_care,
        )
    )


if __name__ == "__main__":
    main()
