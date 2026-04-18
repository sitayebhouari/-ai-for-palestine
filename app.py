import gradio as gr
import groq, faiss, os, gc, re, unicodedata, numpy as np, json
import pdfplumber
from pathlib import Path
from sentence_transformers import SentenceTransformer
from collections import Counter
from typing import TypedDict, List, Literal

from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

# ══════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════
PDF_LABELS = {
    "ga_res_1941948.pdf":                        "UN Resolution 194 (1948)",
    "2024_04_20_UNRWA-final-technical_report.pdf":"UNRWA Technical Report 2024",
    "Humanitarian-Situation-Update-176-_-Gaza-Strip-_-United-Nations-Office-for-the-Coordination-of-Humanitarian-Affairs-occupied-Palestinian-territory.pdf":
                                                  "Humanitarian Situation Update 176",
    "20241106-Gaza-Update-Report-OPT.pdf":        "Gaza Update Report Nov 2024",
    "Israel-Palestine-History-Timeline-2024-25-update.pdf":
                                                  "Israel-Palestine Timeline 2024-25",
    "Palestinian-History-Calendar.pdf":           "Palestinian Historical Calendar",
    "Khalidi-Rashid-Palestinian-Identity.pdf":    "Palestinian Identity — Rashid Khalidi",
    "The Hundred Years\u2019 War on Palestine.pdf":"The Hundred Years War on Palestine",
    "books-on-palestine-1950-2024-2 (1).pdf":     "Books on Palestine 1950-2024",
    "\u0630\u0627\u0643\u0631\u0629 \u0627\u0644\u0645\u0643\u0627\u0646.pdf":
                                                  "\u0630\u0627\u0643\u0631\u0629 \u0627\u0644\u0645\u0643\u0627\u0646 \u2014 \u0627\u0644\u0642\u0631\u0649 \u0648\u0627\u0644\u0645\u062f\u0646 \u0627\u0644\u0641\u0644\u0633\u0637\u064a\u0646\u064a\u0629",
    "\u0641\u0644\u0633\u0637\u064a\u0646 \u0627\u0644\u0639\u0631\u0628\u064a\u0629.pdf":
                                                  "\u0641\u0644\u0633\u0637\u064a\u0646 \u0627\u0644\u0639\u0631\u0628\u064a\u0629",
    "\u0641\u0644\u0633\u0637\u064a\u0646.pdf":   "\u0641\u0644\u0633\u0637\u064a\u0646 \u2014 \u0648\u062b\u064a\u0642\u0629 \u062a\u0627\u0631\u064a\u062e\u064a\u0629",
    "\u0643\u062a\u0627\u0628-\u0627\u0644\u0646\u062e\u0628\u0629-\u0627\u0644\u0641\u0644\u0633\u0637\u064a\u0646\u064a\u0629-1-\u0645\u0639\u062f\u0644.pdf":
                                                  "\u0627\u0644\u0646\u062e\u0628\u0629 \u0627\u0644\u0641\u0644\u0633\u0637\u064a\u0646\u064a\u0629 \u2014 \u0627\u0644\u062c\u0632\u0621 \u0627\u0644\u0623\u0648\u0644",
    "\u0643\u062a\u0627\u0628-\u0627\u0644\u0646\u062e\u0628\u0629-2-\u0646\u0647\u0627\u0626\u064a.pdf":
                                                  "\u0627\u0644\u0646\u062e\u0628\u0629 \u0627\u0644\u0641\u0644\u0633\u0637\u064a\u0646\u064a\u0629 \u2014 \u0627\u0644\u062c\u0632\u0621 \u0627\u0644\u062b\u0627\u0646\u064a",
}

LABELS             = list(PDF_LABELS.values())
INDEX              = None
CHUNKS             = []
LLM_MODEL          = "llama-3.3-70b-versatile"
MAX_CHUNKS_PER_DOC = 120
pdfs_dir           = Path("pdfs")

ARABIC_SOURCES = {
    "\u0630\u0627\u0643\u0631\u0629 \u0627\u0644\u0645\u0643\u0627\u0646 \u2014 \u0627\u0644\u0642\u0631\u0649 \u0648\u0627\u0644\u0645\u062f\u0646 \u0627\u0644\u0641\u0644\u0633\u0637\u064a\u0646\u064a\u0629",
    "\u0641\u0644\u0633\u0637\u064a\u0646 \u0627\u0644\u0639\u0631\u0628\u064a\u0629",
    "\u0641\u0644\u0633\u0637\u064a\u0646 \u2014 \u0648\u062b\u064a\u0642\u0629 \u062a\u0627\u0631\u064a\u062e\u064a\u0629",
    "\u0627\u0644\u0646\u062e\u0628\u0629 \u0627\u0644\u0641\u0644\u0633\u0637\u064a\u0646\u064a\u0629 \u2014 \u0627\u0644\u062c\u0632\u0621 \u0627\u0644\u0623\u0648\u0644",
    "\u0627\u0644\u0646\u062e\u0628\u0629 \u0627\u0644\u0641\u0644\u0633\u0637\u064a\u0646\u064a\u0629 \u2014 \u0627\u0644\u062c\u0632\u0621 \u0627\u0644\u062b\u0627\u0646\u064a",
}

# ══════════════════════════════════════════════════════════════════════
# DEBUG
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("📁 Files in pdfs/:")
if pdfs_dir.exists():
    for f in sorted(pdfs_dir.iterdir()):
        print(f"  repr → {repr(f.name)}")
else:
    print("  ❌ pdfs/ NOT found")
print("="*60 + "\n")

# ══════════════════════════════════════════════════════════════════════
# FUZZY FILE FINDER
# ══════════════════════════════════════════════════════════════════════
def _norm(name: str) -> str:
    name = unicodedata.normalize("NFC", name)
    return re.sub(r"[\u2018\u2019\u201a\u201b'\s\-_()\.]", "", name).lower()

def find_pdf(fname: str):
    exact = pdfs_dir / fname
    if exact.exists():
        return exact
    target = _norm(fname)
    for f in pdfs_dir.iterdir():
        if _norm(f.name) == target:
            print(f"  🔄 Fuzzy: '{fname[:50]}' → '{f.name[:50]}'")
            return f
    return None

# ══════════════════════════════════════════════════════════════════════
# EMBEDDING MODEL
# ══════════════════════════════════════════════════════════════════════
print("⏳ Loading embedding model...")
model_embed = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
print("✅ Embedding model ready\n")

# ══════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════
def detect_lang(text: str) -> str:
    """
    كشف اللغة التلقائي:
    > 20% أحرف عربية  → ar
    كلمات فرنسية شائعة → fr
    غير ذلك            → en
    """
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    if arabic_chars > len(text) * 0.2:
        return "ar"
    french_markers = ["qu'est", "qu'", "est-ce", "comment", "pourquoi",
                      "quel", "quelle", "les ", "des ", "une ", "dans ",
                      "avec ", "pour ", "sur ", "qui ", "que ", "c'est",
                      "je ", "nous ", "vous ", "ils "]
    lower = text.lower()
    if sum(1 for m in french_markers if m in lower) >= 2:
        return "fr"
    return "en"

def chunk_text(text: str, size=120, overlap=25):
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i:i+size])
        if len(chunk.strip()) > 40:
            chunks.append(chunk.strip())
        i += size - overlap
    return chunks

def get_groq_client():
    key = os.environ.get("GROQ_API_KEY", "")
    return groq.Groq(api_key=key) if key else None

def get_langchain_llm():
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        return None
    return ChatGroq(api_key=key, model=LLM_MODEL, temperature=0.1)

def build_context(results):
    if not results:
        return "No relevant content found."
    return "\n\n".join(
        f"[{i+1}] Source: {r['source']} | Page: {r['page']}\n{r['text']}"
        for i, r in enumerate(results)
    )

# ══════════════════════════════════════════════════════════════════════
# BUILD FAISS INDEX
# ══════════════════════════════════════════════════════════════════════
def build_index():
    global INDEX, CHUNKS
    all_chunks = []
    if not pdfs_dir.exists():
        print("❌ pdfs/ folder not found"); return
    print("📖 Reading PDFs...")
    for fname, label in PDF_LABELS.items():
        fpath = find_pdf(fname)
        if fpath is None:
            print(f"  ⚠️  Missing: {fname[:65]}"); continue
        try:
            doc_chunks = []
            with pdfplumber.open(str(fpath)) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        text = page.extract_text()
                    except Exception:
                        continue
                    if not text or len(text.strip()) < 30:
                        continue
                    for chunk in chunk_text(text):
                        doc_chunks.append({
                            "text": chunk, "source": label,
                            "file": fpath.name, "page": page_num,
                        })
            if len(doc_chunks) > MAX_CHUNKS_PER_DOC:
                step = len(doc_chunks) / MAX_CHUNKS_PER_DOC
                doc_chunks = [doc_chunks[int(i * step)] for i in range(MAX_CHUNKS_PER_DOC)]
            all_chunks.extend(doc_chunks)
            print(f"  ✅ {label[:50]:50s} → {len(doc_chunks):3d} chunks")
        except Exception as e:
            print(f"  ❌ {fname[:50]}: {e}")
        gc.collect()

    if not all_chunks:
        print("❌ No chunks extracted."); return

    print(f"\n🔢 Encoding {len(all_chunks)} chunks...")
    texts, all_vecs = [c["text"] for c in all_chunks], []
    for i in range(0, len(texts), 64):
        vecs = model_embed.encode(
            texts[i:i+64], show_progress_bar=False,
            convert_to_numpy=True, batch_size=32,
        )
        all_vecs.append(vecs.astype("float32"))
        gc.collect()

    embeddings = np.vstack(all_vecs)
    del all_vecs; gc.collect()
    faiss.normalize_L2(embeddings)
    INDEX = faiss.IndexFlatIP(embeddings.shape[1])
    INDEX.add(embeddings)
    del embeddings; gc.collect()
    CHUNKS = all_chunks

    dist = Counter(c["source"] for c in CHUNKS)
    print(f"\n✅ FAISS ready — {INDEX.ntotal} vectors | {len(dist)} docs")
    for src, cnt in sorted(dist.items(), key=lambda x: -x[1]):
        pct = round(cnt / len(CHUNKS) * 100, 1)
        bar = "█" * int(cnt / max(dist.values()) * 15)
        print(f"   {src[:45]:45s} {cnt:4d}  {pct:5.1f}%  {bar}")
    print()

build_index()

# ══════════════════════════════════════════════════════════════════════
# RETRIEVAL — balanced + Arabic priority
# ══════════════════════════════════════════════════════════════════════
def retrieve(query: str, top_k=8) -> list:
    if INDEX is None or not CHUNKS:
        return []
    vec = model_embed.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(vec)
    k = min(top_k * 15, INDEX.ntotal)
    scores, ids = INDEX.search(vec, k)

    source_hits: dict = {}
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0 or idx >= len(CHUNKS):
            continue
        chunk = CHUNKS[idx]
        src   = chunk["source"]
        if src not in source_hits:
            source_hits[src] = []
        if len(source_hits[src]) < 3:
            source_hits[src].append((float(score), chunk))

    ranked = sorted(source_hits.items(),
                    key=lambda x: max(s for s, _ in x[1]), reverse=True)

    if detect_lang(query) == "ar":
        ranked = (
            [(s, h) for s, h in ranked if s in ARABIC_SOURCES] +
            [(s, h) for s, h in ranked if s not in ARABIC_SOURCES]
        )

    results = []
    for _, hits in ranked:
        best = max(hits, key=lambda x: x[0])
        results.append(best[1])
        if len(results) >= top_k:
            break
    return results

# ══════════════════════════════════════════════════════════════════════
# ═══ AGENTIC RAG — LangGraph Pipeline ════════════════════════════════
#
#  رسم القرار (Decision Graph):
#
#    [START]
#       │
#       ▼
#    [ROUTER] ─── "general" ──────────────────────► [GENERATE_DIRECT] ─► [END]
#       │
#    "retrieve"
#       │
#       ▼
#    [RETRIEVE]
#       │
#       ▼
#    [GRADE] ─── "not_relevant" (max 2 retries) ──► [REWRITE] ─► [RETRIEVE]
#       │
#    "relevant"
#       │
#       ▼
#    [GENERATE] ────────────────────────────────────────────────────► [END]
#
# ══════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    """حالة الوكيل — تُمرَّر بين كل خطوة"""
    question:  str
    language:  str
    rewritten: str
    documents: List[dict]
    grade:     str
    answer:    str
    route:     str
    retries:   int
    steps:     List[str]


def node_router(state: AgentState) -> AgentState:
    """
    ─── ROUTER ──────────────────────────────────────────────────────
    يقرر الوكيل: هل السؤال يحتاج وثائق؟ أم هو سؤال عام؟
    سؤال عام  → generate_direct (بدون استرجاع)
    سؤال عن فلسطين/التاريخ/الوثائق → retrieve
    """
    llm      = get_langchain_llm()
    question = state["question"]
    lang     = detect_lang(question)
    steps    = list(state.get("steps", []))
    steps.append("🔀 **الخطوة 1 — Router**: يُحدد الوكيل هل السؤال يحتاج وثائق أم لا")

    if llm is None:
        steps.append("   ↳ لا يوجد LLM — القرار الافتراضي: **retrieve**")
        return {**state, "route": "retrieve", "language": lang, "steps": steps}

    system = (
        "You are a router. Decide if the question needs document retrieval.\n"
        "Reply ONLY with valid JSON: {\"route\": \"retrieve\"} or {\"route\": \"general\"}\n"
        "Use 'retrieve' for questions about Palestine, history, documents, refugees, Gaza, UNRWA, etc.\n"
        "Use 'general' ONLY for greetings, thanks, 'who are you', or completely off-topic questions."
    )
    try:
        resp   = llm.invoke([SystemMessage(content=system), HumanMessage(content=question)])
        raw    = resp.content.strip()
        match  = re.search(r'\{.*?\}', raw, re.DOTALL)
        parsed = json.loads(match.group()) if match else {"route": "retrieve"}
        route  = parsed.get("route", "retrieve")
    except Exception:
        route = "retrieve"

    steps.append(f"   ↳ القرار: **{route}**")
    return {**state, "route": route, "language": lang, "steps": steps}


def node_retrieve(state: AgentState) -> AgentState:
    """
    ─── RETRIEVE ────────────────────────────────────────────────────
    يبحث في FAISS بالسؤال الأصلي أو المُعاد صياغته.
    """
    steps   = list(state.get("steps", []))
    retries = state.get("retries", 0)
    query   = state.get("rewritten") or state["question"]

    label = (f"🔁 **الخطوة 2 — Retrieve** (محاولة {retries + 1}): يبحث بالسؤال المُعاد صياغته"
             if retries > 0 else
             "📚 **الخطوة 2 — Retrieve**: يسترجع الوكيل أفضل chunks من الـ 14 وثيقة")
    steps.append(label)

    docs = retrieve(query, top_k=8)
    steps.append(f"   ↳ عدد النتائج: **{len(docs)}** chunk من {len(set(d['source'] for d in docs))} وثائق")
    return {**state, "documents": docs, "steps": steps}


def node_grade(state: AgentState) -> AgentState:
    """
    ─── GRADE ───────────────────────────────────────────────────────
    يُقيّم الوكيل جودة النتائج:
    relevant     → اذهب للتوليد
    not_relevant → أعد صياغة السؤال (إن لم نتجاوز محاولتين)

    هذا هو الفرق الجوهري عن Classic RAG:
    في Classic RAG لا يوجد تقييم — النتائج تُستخدم مباشرةً مهما كانت جودتها.
    """
    steps = list(state.get("steps", []))
    steps.append("⚖️ **الخطوة 3 — Grade**: يُقيّم الوكيل مدى صلة النتائج بالسؤال")

    docs = state.get("documents", [])
    if not docs:
        steps.append("   ↳ لا توجد نتائج → **not_relevant**")
        return {**state, "grade": "not_relevant", "steps": steps}

    llm = get_langchain_llm()
    if llm is None:
        steps.append("   ↳ لا يوجد LLM — القرار الافتراضي: **relevant**")
        return {**state, "grade": "relevant", "steps": steps}

    question        = state.get("rewritten") or state["question"]
    context_preview = "\n".join(d["text"][:200] for d in docs[:3])
    system = (
        "You are a relevance grader. Given a question and document excerpts, "
        "decide if the documents contain enough relevant information to answer.\n"
        "Reply ONLY with valid JSON: {\"grade\": \"relevant\"} or {\"grade\": \"not_relevant\"}"
    )
    user = f"Question: {question}\n\nDocument excerpts:\n{context_preview}"
    try:
        resp  = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        raw   = resp.content.strip()
        match = re.search(r'\{.*?\}', raw, re.DOTALL)
        parsed = json.loads(match.group()) if match else {"grade": "relevant"}
        grade  = parsed.get("grade", "relevant")
    except Exception:
        grade = "relevant"

    steps.append(f"   ↳ التقييم: **{grade}**")
    return {**state, "grade": grade, "steps": steps}


def node_rewrite(state: AgentState) -> AgentState:
    """
    ─── REWRITE ─────────────────────────────────────────────────────
    إذا كانت النتائج ضعيفة، يُعيد الوكيل صياغة السؤال
    بكلمات مفتاحية أكثر دقة لتحسين الاسترجاع.

    مثال:
    الأصلي  : "ما الذي حدث للناجين؟"
    المُعاد : "مصير الفلسطينيين بعد النكبة 1948 حق العودة التهجير"
    """
    steps   = list(state.get("steps", []))
    retries = state.get("retries", 0) + 1
    steps.append(f"✏️ **الخطوة 4 — Rewrite** (محاولة {retries}): يُعيد الوكيل صياغة السؤال")

    llm = get_langchain_llm()
    if llm is None:
        steps.append("   ↳ لا يوجد LLM — يُحتفظ بالسؤال الأصلي")
        return {**state, "rewritten": state["question"], "retries": retries, "steps": steps}

    system = (
        "You are a query optimizer for a Palestine document database. "
        "Rewrite the question to retrieve better results. "
        "Make it more specific. Add relevant keywords: Palestine, Gaza, refugees, 1948, UNRWA, etc. "
        "Reply with ONLY the rewritten question, no explanation."
    )
    try:
        resp      = llm.invoke([SystemMessage(content=system),
                                HumanMessage(content=f"Original: {state['question']}")])
        rewritten = resp.content.strip()
    except Exception:
        rewritten = state["question"]

    steps.append(f"   ↳ السؤال الجديد: *{rewritten[:120]}*")
    return {**state, "rewritten": rewritten, "retries": retries, "steps": steps}


def node_generate(state: AgentState) -> AgentState:
    """
    ─── GENERATE ────────────────────────────────────────────────────
    يُولّد الإجابة النهائية بلغة السؤال (عربي/فرنسي/إنجليزي)
    مع الاستشهاد بـ: اسم الوثيقة + رقم الصفحة.
    """
    steps    = list(state.get("steps", []))
    steps.append("✍️ **الخطوة 5 — Generate**: يُولّد الوكيل الإجابة النهائية مع الاستشهادات")

    docs     = state.get("documents", [])
    lang     = state.get("language", "en")
    question = state.get("rewritten") or state["question"]
    context  = build_context(docs)
    client   = get_groq_client()

    if not client:
        return {**state, "answer": "❌ GROQ_API_KEY not set.", "steps": steps}

    if not docs:
        msgs = {
            "ar": "❌ لم أجد معلومات كافية في الوثائق الـ 14 للإجابة على هذا السؤال.",
            "fr": "❌ Je n'ai pas trouvé suffisamment d'informations dans les 14 documents.",
            "en": "❌ I could not find sufficient information in the 14 documents.",
        }
        return {**state, "answer": msgs.get(lang, msgs["en"]), "steps": steps}

    if lang == "ar":
        system_msg = (
            "أنت مساعد أكاديمي متخصص في القضية الفلسطينية والتاريخ والقانون الدولي. "
            "أجب باللغة العربية الفصحى فقط — لا كلمة إنجليزية أو فرنسية. "
            "استشهد دائماً بـ: اسم الوثيقة + رقم الصفحة. "
            "إذا لم تجد الإجابة في الوثائق، قل ذلك صراحةً بدل الاختلاق."
        )
        user_prompt = f"""أنت مساعد متخصص في القضية الفلسطينية.

## قواعد صارمة:
- أجب باللغة العربية الفصحى فقط
- استخدم المقتطفات أدناه حصراً
- استشهد بـ: اسم الوثيقة + رقم الصفحة في كل نقطة
- لا تخترع معلومات غير موجودة في الوثائق

## مقتطفات الوثائق:
{context}

## السؤال:
{question}

## الإجابة (بالعربية الفصحى):"""

    elif lang == "fr":
        system_msg = (
            "Vous êtes un assistant académique spécialisé dans la cause palestinienne, "
            "l'histoire et le droit international. "
            "Répondez UNIQUEMENT en français. "
            "Citez toujours: nom du document + numéro de page. "
            "Si vous ne trouvez pas la réponse, dites-le explicitement."
        )
        user_prompt = f"""Vous êtes un assistant spécialisé sur la Palestine.

## Règles strictes:
- Répondez en français uniquement
- Utilisez les extraits ci-dessous
- Citez: nom du document + numéro de page pour chaque point
- N'inventez pas d'informations absentes des documents

## Extraits des documents:
{context}

## Question:
{question}

## Réponse (en français):"""

    else:
        system_msg = (
            "You are an expert academic assistant on the Palestinian cause, "
            "history, and international law. Answer ONLY in English. "
            "Always cite: document name + page number. "
            "If the answer is not in the documents, say so explicitly."
        )
        user_prompt = f"""You are an expert on Palestine.

## Strict Rules:
- Answer in English ONLY
- Use only the document excerpts below
- Cite: document name + page number for each point
- Do not fabricate information

## Document Excerpts:
{context}

## Question:
{question}

## Answer:"""

    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.1, max_tokens=1000,
        )
        answer = resp.choices[0].message.content
    except Exception as e:
        answer = f"❌ LLM Error: {e}"

    sources = list(dict.fromkeys(r["source"] for r in docs))
    src_str = "\n".join(f"• {s}" for s in sources)
    labels  = {
        "ar": "📚 **المصادر المُستخدمة:**",
        "fr": "📚 **Sources consultées:**",
        "en": "📚 **Sources consulted:**",
    }
    full_answer = f"{answer}\n\n---\n{labels.get(lang, labels['en'])}\n{src_str}"
    steps.append(f"   ↳ ✅ تمت الإجابة بـ **{lang.upper()}** من {len(docs)} نتائج")
    return {**state, "answer": full_answer, "steps": steps}


def node_generate_direct(state: AgentState) -> AgentState:
    """
    ─── GENERATE_DIRECT ─────────────────────────────────────────────
    للأسئلة العامة التي لا تحتاج وثائق (تحيات، من أنت، إلخ).
    """
    lang   = state.get("language", "en")
    client = get_groq_client()
    steps  = list(state.get("steps", []))
    steps.append("💬 **الخطوة 2 — Direct Answer**: سؤال عام — لا يحتاج وثائق")

    if not client:
        return {**state, "answer": "❌ GROQ_API_KEY not set.", "steps": steps}

    intros = {
        "ar": "أنت مساعد ذكي متخصص في القضية الفلسطينية. أجب باللغة العربية الفصحى فقط.",
        "fr": "Vous êtes un assistant spécialisé sur la cause palestinienne. Répondez en français.",
        "en": "You are an AI assistant specialized in the Palestinian cause. Answer in English.",
    }
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": intros.get(lang, intros["en"])},
                {"role": "user",   "content": state["question"]},
            ],
            temperature=0.3, max_tokens=400,
        )
        answer = resp.choices[0].message.content
    except Exception as e:
        answer = f"❌ Error: {e}"

    steps.append("   ↳ ✅ إجابة مباشرة بدون استرجاع")
    return {**state, "answer": answer, "steps": steps}


# ── Conditional Edges ────────────────────────────────────────────────
def edge_after_router(state: AgentState) -> Literal["retrieve", "generate_direct"]:
    return "retrieve" if state.get("route") == "retrieve" else "generate_direct"

def edge_after_grade(state: AgentState) -> Literal["generate", "rewrite"]:
    if state.get("grade") == "relevant" or state.get("retries", 0) >= 2:
        return "generate"
    return "rewrite"


# ── بناء الرسم البياني ────────────────────────────────────────────────
def build_agentic_graph():
    graph = StateGraph(AgentState)
    graph.add_node("router",          node_router)
    graph.add_node("retrieve",        node_retrieve)
    graph.add_node("grade",           node_grade)
    graph.add_node("rewrite",         node_rewrite)
    graph.add_node("generate",        node_generate)
    graph.add_node("generate_direct", node_generate_direct)

    graph.set_entry_point("router")
    graph.add_edge("retrieve",        "grade")
    graph.add_edge("rewrite",         "retrieve")
    graph.add_edge("generate",        END)
    graph.add_edge("generate_direct", END)
    graph.add_conditional_edges("router", edge_after_router,
                                 {"retrieve": "retrieve", "generate_direct": "generate_direct"})
    graph.add_conditional_edges("grade", edge_after_grade,
                                 {"generate": "generate", "rewrite": "rewrite"})
    return graph.compile()

print("🔧 Building Agentic RAG graph...")
try:
    AGENT_GRAPH = build_agentic_graph()
    print("✅ Agentic RAG graph ready\n")
except Exception as e:
    print(f"⚠️ LangGraph error (fallback to classic): {e}")
    AGENT_GRAPH = None

# ══════════════════════════════════════════════════════════════════════
# TAB 1 — SMART CHAT (Agentic RAG)
# ══════════════════════════════════════════════════════════════════════
def chat(message, history):
    history = history or []
    if not message.strip():
        return history, ""
    if INDEX is None or not CHUNKS:
        history.append({"role": "assistant", "content": "❌ No documents loaded."})
        return history, ""

    if AGENT_GRAPH is not None:
        initial_state: AgentState = {
            "question":  message,
            "language":  detect_lang(message),
            "rewritten": "",
            "documents": [],
            "grade":     "",
            "answer":    "",
            "route":     "",
            "retries":   0,
            "steps":     [],
        }
        try:
            final_state = AGENT_GRAPH.invoke(initial_state)
            answer      = final_state.get("answer", "❌ No answer generated.")
            steps_taken = final_state.get("steps", [])
        except Exception as e:
            answer      = f"❌ Agent error: {e}"
            steps_taken = []

        lang = detect_lang(message)
        headers = {
            "ar": "🤖 **خطوات الوكيل (Agentic RAG) — انقر للتوسيع:**",
            "fr": "🤖 **Étapes de l'agent (Agentic RAG) — cliquez pour développer:**",
            "en": "🤖 **Agent Steps (Agentic RAG) — click to expand:**",
        }
        steps_md     = "\n".join(steps_taken)
        steps_header = headers.get(lang, headers["en"])
        full_response = (
            f"{answer}\n\n"
            f"<details>\n<summary>{steps_header}</summary>\n\n"
            f"{steps_md}\n</details>"
        )
    else:
        # Classic RAG fallback
        results = retrieve(message, top_k=8)
        context = build_context(results)
        sources = list(dict.fromkeys(r["source"] for r in results))
        src_str = "\n".join(f"• {s}" for s in sources)
        client  = get_groq_client()
        if not client:
            full_response = "❌ GROQ_API_KEY not set."
        else:
            try:
                resp = client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "Expert on Palestine. Answer in the user's language."},
                        {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {message}"},
                    ],
                    temperature=0.1, max_tokens=1000,
                )
                full_response = f"{resp.choices[0].message.content}\n\n---\n📚 Sources:\n{src_str}"
            except Exception as e:
                full_response = f"❌ Error: {e}"

    history.append({"role": "user",      "content": message})
    history.append({"role": "assistant", "content": full_response})
    return history, ""


# ══════════════════════════════════════════════════════════════════════
# TAB 2 — DISCOURSE ANALYSIS
# ══════════════════════════════════════════════════════════════════════
def analyze_discourse(text):
    if not text.strip(): return "⚠️ Please enter text."
    client = get_groq_client()
    if not client: return "❌ GROQ_API_KEY not set."
    lang = detect_lang(text)

    if lang == "ar":
        prompt = f"""حلّل هذا النص المتعلق بالقضية الفلسطينية بالعربية فقط:
1. 🎯 **التوجه:** محايد / مؤيد للفلسطينيين / مؤيد لإسرائيل / إعلامي
2. 📊 **درجة التحيز:** من 0 (محايد) إلى 100 (متحيز جداً) — مع التبرير
3. 🔑 **المصطلحات الرئيسية:** 5 مصطلحات
4. 📝 **ملخص:** جملتان
5. ⚠️ **مؤشرات التحيز:** لغة مشحونة، حذف معلومات، أساليب تأطير
النص: {text[:2500]}"""
        sys_msg = "أجب باللغة العربية فقط."
    elif lang == "fr":
        prompt = f"""Analysez ce texte sur la Palestine en français:
1. 🎯 **Orientation:** Neutre / Pro-Palestinien / Pro-Israélien / Informatif
2. 📊 **Score de biais:** 0–100 (justifiez)
3. 🔑 **Termes clés:** 5 termes
4. 📝 **Résumé:** 2 phrases
5. ⚠️ **Indicateurs de biais:** langage chargé, omissions, cadrage
Texte: {text[:2500]}"""
        sys_msg = "Répondez en français uniquement."
    else:
        prompt = f"""Analyze this text about Palestine:
1. 🎯 **Orientation:** Neutral / Pro-Palestinian / Pro-Israeli / Informational
2. 📊 **Bias Score:** 0–100 (justify)
3. 🔑 **Key Terms:** 5 terms
4. 📝 **Summary:** 2 sentences
5. ⚠️ **Bias Indicators:** loaded language, omissions, framing
Text: {text[:2500]}"""
        sys_msg = "Answer in English only."

    try:
        r = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": sys_msg},
                      {"role": "user",   "content": prompt}],
            temperature=0.1, max_tokens=600,
        )
        return r.choices[0].message.content
    except Exception as e:
        return f"❌ Error: {e}"


# ══════════════════════════════════════════════════════════════════════
# TAB 3 — COMPARE
# ══════════════════════════════════════════════════════════════════════
def compare_docs(q1, q2):
    if not q1.strip() or not q2.strip(): return "⚠️ Enter two topics."
    client = get_groq_client()
    if not client: return "❌ GROQ_API_KEY not set."
    lang = detect_lang(q1)
    ctx1 = build_context(retrieve(q1, 4))
    ctx2 = build_context(retrieve(q2, 4))

    if lang == "ar":
        prompt = f"""قارن بين الموضوعين التاليين بالعربية الفصحى فقط:
## الموضوع الأول: {q1}
{ctx1}
## الموضوع الثاني: {q2}
{ctx2}
اكتب: أوجه التشابه | أوجه الاختلاف | السياق التاريخي"""
        sys_msg = "أجب باللغة العربية الفصحى فقط."
    elif lang == "fr":
        prompt = f"""Comparez ces deux sujets en utilisant les documents:
## Sujet 1: {q1}
{ctx1}
## Sujet 2: {q2}
{ctx2}
Rédigez: Similitudes | Différences | Contexte historique"""
        sys_msg = "Répondez en français uniquement."
    else:
        prompt = f"""Compare these two topics using the documents:
## Topic 1: {q1}
{ctx1}
## Topic 2: {q2}
{ctx2}
Write: Similarities | Differences | Historical Context"""
        sys_msg = "Answer in English only."

    try:
        r = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": sys_msg},
                      {"role": "user",   "content": prompt}],
            temperature=0.1, max_tokens=1000,
        )
        return r.choices[0].message.content
    except Exception as e:
        return f"❌ Error: {e}"


# ══════════════════════════════════════════════════════════════════════
# TAB 4 — SUMMARY
# ══════════════════════════════════════════════════════════════════════
def summarize_doc(doc_label):
    if not doc_label: return "⚠️ Select a document."
    client = get_groq_client()
    if not client: return "❌ GROQ_API_KEY not set."
    related = [c for c in CHUNKS if c["source"] == doc_label]
    if not related: return f"⚠️ '{doc_label}' not in database."
    sample = " ".join(c["text"] for c in related[:8])
    lang   = detect_lang(sample)

    if lang == "ar":
        prompt = f"""لخّص هذه الوثيقة أكاديمياً بالعربية الفصحى فقط:
## العنوان والجهة المصدِرة
## الأهداف الرئيسية
## 5 نقاط أساسية
## أهم الأرقام والبيانات
## الأهمية التاريخية والقانونية
النص: {sample[:3000]}"""
        sys_msg = "أجب باللغة العربية الفصحى فقط."
    elif lang == "fr":
        prompt = f"""Résumez ce document académiquement en français:
## Titre et émetteur
## Objectifs principaux
## 5 points clés
## Données importantes
## Importance historique et juridique
Texte: {sample[:3000]}"""
        sys_msg = "Répondez en français uniquement."
    else:
        prompt = f"""Summarize this document academically:
## Title & Issuing Body
## Main Objectives
## 5 Key Points
## Important Data/Figures
## Historical & Legal Significance
Text: {sample[:3000]}"""
        sys_msg = "Answer in English only."

    try:
        r = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": sys_msg},
                      {"role": "user",   "content": prompt}],
            temperature=0.1, max_tokens=800,
        )
        return r.choices[0].message.content
    except Exception as e:
        return f"❌ Error: {e}"


# ══════════════════════════════════════════════════════════════════════
# TAB 5 — MAP
# ══════════════════════════════════════════════════════════════════════
PLACES = [
    {"name":"Gaza City",     "ar":"\u0645\u062f\u064a\u0646\u0629 \u063a\u0632\u0629",  "lat":31.5017,"lon":34.4674,"type":"city",   "doc":"Gaza Update 2024"},
    {"name":"Jerusalem",     "ar":"\u0627\u0644\u0642\u062f\u0633",       "lat":31.7683,"lon":35.2137,"type":"city",   "doc":"UN Resolution 194"},
    {"name":"Haifa",         "ar":"\u062d\u064a\u0641\u0627",         "lat":32.7940,"lon":34.9896,"type":"city",   "doc":"Palestinian Identity"},
    {"name":"Jaffa",         "ar":"\u064a\u0627\u0641\u0627",         "lat":32.0504,"lon":34.7503,"type":"city",   "doc":"Palestinian Identity"},
    {"name":"Ramallah",      "ar":"\u0631\u0627\u0645 \u0627\u0644\u0644\u0647",    "lat":31.9038,"lon":35.2034,"type":"city",   "doc":"UNRWA 2024"},
    {"name":"Nablus",        "ar":"\u0646\u0627\u0628\u0644\u0633",        "lat":32.2211,"lon":35.2544,"type":"city",   "doc":"UNRWA 2024"},
    {"name":"Hebron",        "ar":"\u0627\u0644\u062e\u0644\u064a\u0644",        "lat":31.5326,"lon":35.0998,"type":"city",   "doc":"UNRWA 2024"},
    {"name":"Rafah",         "ar":"\u0631\u0641\u062d",          "lat":31.2889,"lon":34.2472,"type":"city",   "doc":"OCHA 2024"},
    {"name":"Khan Yunis",    "ar":"\u062e\u0627\u0646 \u064a\u0648\u0646\u0633",     "lat":31.3457,"lon":34.3064,"type":"city",   "doc":"OCHA 2024"},
    {"name":"Jabalia",       "ar":"\u062c\u0628\u0627\u0644\u064a\u0627",       "lat":31.5305,"lon":34.4826,"type":"camp",   "doc":"OCHA 2024"},
    {"name":"Acre",          "ar":"\u0639\u0643\u0627",           "lat":32.9239,"lon":35.0726,"type":"city",   "doc":"Palestinian Calendar"},
    {"name":"Nazareth",      "ar":"\u0627\u0644\u0646\u0627\u0635\u0631\u0629",     "lat":32.7021,"lon":35.2978,"type":"city",   "doc":"Palestinian Calendar"},
    {"name":"Bethlehem",     "ar":"\u0628\u064a\u062a \u0644\u062d\u0645",     "lat":31.7054,"lon":35.2024,"type":"city",   "doc":"UN Resolution 194"},
    {"name":"Jenin",         "ar":"\u062c\u0646\u064a\u0646",          "lat":32.4597,"lon":35.2966,"type":"city",   "doc":"UNRWA 2024"},
    {"name":"Deir Yassin",   "ar":"\u062f\u064a\u0631 \u064a\u0627\u0633\u064a\u0646",   "lat":31.7880,"lon":35.1660,"type":"village","doc":"\u0630\u0627\u0643\u0631\u0629 \u0627\u0644\u0645\u0643\u0627\u0646"},
    {"name":"Lifta",         "ar":"\u0644\u0641\u062a\u0627",          "lat":31.7994,"lon":35.1893,"type":"village","doc":"\u0630\u0627\u0643\u0631\u0629 \u0627\u0644\u0645\u0643\u0627\u0646"},
    {"name":"Saffuriyya",    "ar":"\u0635\u0641\u0648\u0631\u064a\u0629",    "lat":32.7537,"lon":35.2713,"type":"village","doc":"\u0630\u0627\u0643\u0631\u0629 \u0627\u0644\u0645\u0643\u0627\u0646"},
    {"name":"Deir al-Balah", "ar":"\u062f\u064a\u0631 \u0627\u0644\u0628\u0644\u062d",   "lat":31.4167,"lon":34.3500,"type":"city",   "doc":"Gaza Update 2024"},
    {"name":"Tulkarm",       "ar":"\u0637\u0648\u0644\u0643\u0631\u0645",       "lat":32.3100,"lon":35.0286,"type":"city",   "doc":"UNRWA 2024"},
    {"name":"Beersheba",     "ar":"\u0628\u0626\u0631 \u0627\u0644\u0633\u0628\u0639",   "lat":31.2530,"lon":34.7915,"type":"city",   "doc":"\u0641\u0644\u0633\u0637\u064a\u0646"},
]

def build_map():
    try:
        import folium, base64
        m = folium.Map(location=[31.8, 35.0], zoom_start=8, tiles="CartoDB positron")
        colors = {"city": "#1a472a", "village": "#ce1126", "camp": "#e67e22"}
        for p in PLACES:
            c = colors.get(p["type"], "#1a472a")
            folium.CircleMarker(
                location=[p["lat"], p["lon"]],
                radius=8 if p["type"] == "city" else 5,
                color=c, fill=True, fill_color=c, fill_opacity=0.8,
                popup=folium.Popup(
                    f"<b style='color:#1a472a'>{p['name']}</b><br>"
                    f"<b style='color:#ce1126'>{p['ar']}</b><br>"
                    f"<small>📄 {p['doc']}<br>🏷️ {p['type'].title()}</small>",
                    max_width=220),
                tooltip=f"{p['name']} ({p['ar']})",
            ).add_to(m)
        m.get_root().html.add_child(folium.Element("""
        <div style="position:fixed;bottom:20px;left:20px;z-index:9999;
                    background:white;padding:10px 14px;border-radius:8px;
                    border:2px solid #1a472a;font-size:12px;">
            <b>Legend</b><br>
            <span style="color:#1a472a">●</span> City<br>
            <span style="color:#ce1126">●</span> Destroyed Village<br>
            <span style="color:#e67e22">●</span> Refugee Camp
        </div>"""))
        tmp = "/tmp/map.html"
        m.save(tmp)
        with open(tmp, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        return (f'<iframe src="data:text/html;base64,{b64}" '
                f'width="100%" height="560px" frameborder="0" '
                f'style="border-radius:10px;border:2px solid #1a472a;"></iframe>')
    except ImportError as e:
        return f"<p style='color:red;padding:20px'>❌ {e}</p>"
    except Exception as e:
        return f"<p style='color:red;padding:20px'>❌ Map error: {e}</p>"


# ══════════════════════════════════════════════════════════════════════
# TAB 6 — TIMELINE
# ══════════════════════════════════════════════════════════════════════
def build_timeline():
    client = get_groq_client()
    if not client: return "<p style='color:red'>❌ GROQ_API_KEY not set.</p>"
    if not CHUNKS:  return "<p style='color:red'>❌ No documents loaded.</p>"
    sample = " ".join(c["text"] for c in CHUNKS[:50])
    prompt = (
        "Extract exactly 15 important historical events related to Palestine.\n"
        "Return ONLY a valid JSON array, no explanation:\n"
        '[{"year": "1917", "event": "Balfour Declaration issued"}]\n'
        f"Text:\n{sample[:3000]}"
    )
    try:
        r = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Return only a valid JSON array. No explanation."},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.1, max_tokens=1000,
        )
        raw   = r.choices[0].message.content
        match = re.search(r"\[.*?\]", raw, re.DOTALL)
        if not match:
            return "<p style='color:red'>❌ Could not parse timeline.</p>"
        data = json.loads(match.group())
        data.sort(key=lambda x: str(x.get("year", "0")))
        html = """<div style="font-family:Arial,sans-serif;padding:20px;
                    max-height:520px;overflow-y:auto;background:#fafafa;
                    border-radius:10px;">
        <h3 style="color:#1a472a;text-align:center;margin-bottom:20px;">
            📅 Palestinian History Timeline</h3>"""
        for i, item in enumerate(data):
            color = "#1a472a" if i % 2 == 0 else "#ce1126"
            align = "flex-start" if i % 2 == 0 else "flex-end"
            html += (
                f'<div style="display:flex;justify-content:{align};margin:8px 0;">'
                f'<div style="background:{color};color:white;padding:12px 18px;'
                f'border-radius:10px;max-width:48%;box-shadow:0 3px 10px rgba(0,0,0,0.15);">'
                f'<div style="font-size:1.1rem;font-weight:bold;'
                f'border-bottom:1px solid rgba(255,255,255,0.4);padding-bottom:4px;margin-bottom:5px;">'
                f'📌 {item.get("year","?")}</div>'
                f'<div style="font-size:0.9rem;line-height:1.4;">{item.get("event","")}</div>'
                f'</div></div>'
            )
        return html + "</div>"
    except Exception as e:
        return f"<p style='color:red'>❌ Error: {e}</p>"


# ══════════════════════════════════════════════════════════════════════
# TAB 7 — WORD CLOUD
# ══════════════════════════════════════════════════════════════════════
def build_wordcloud(doc_label):
    try:
        from wordcloud import WordCloud
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import io, base64
        related = [c for c in CHUNKS if c["source"] == doc_label]
        if not related:
            return "<p style='color:orange'>⚠️ Document not in database.</p>"
        text = " ".join(c["text"] for c in related)
        text = " ".join(w for w in text.split() if len(w) > 3 and not w.isdigit())
        wc = WordCloud(
            width=900, height=420, background_color="white",
            colormap="Greens", max_words=150, collocations=False,
            prefer_horizontal=0.85,
        ).generate(text)
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
        ax.set_title(f"Word Cloud — {doc_label}", color="#1a472a", fontsize=12, pad=10)
        fig.patch.set_facecolor("white")
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(); buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode()
        return (f'<img src="data:image/png;base64,{b64}" '
                f'style="width:100%;border-radius:10px;border:2px solid #1a472a;">')
    except ImportError:
        return "<p style='color:red'>❌ Add <b>wordcloud matplotlib</b> to requirements.txt</p>"
    except Exception as e:
        return f"<p style='color:red'>❌ {e}</p>"


# ══════════════════════════════════════════════════════════════════════
# TAB 8 — STATS
# ══════════════════════════════════════════════════════════════════════
def get_stats():
    if not CHUNKS: return "⚠️ No documents loaded."
    dist  = Counter(c["source"] for c in CHUNKS)
    total = len(CHUNKS)
    mode  = "🤖 **Agentic RAG** (LangGraph)" if AGENT_GRAPH else "📚 Classic RAG (Fallback)"
    md    = f"### 📊 Database Statistics\n\n| Metric | Value |\n|---|---|\n"
    md   += f"| **Mode** | {mode} |\n"
    md   += f"| **Total Chunks** | {total} |\n"
    md   += f"| **Docs Loaded** | {len(dist)} / {len(PDF_LABELS)} |\n"
    md   += f"| **LLM** | `{LLM_MODEL}` |\n"
    md   += f"| **Embeddings** | `all-MiniLM-L6-v2` |\n"
    md   += f"| **Languages** | 🇸🇦 Arabic · 🇬🇧 English · 🇫🇷 French |\n"
    md   += f"| **Max chunks/doc** | {MAX_CHUNKS_PER_DOC} |\n\n"
    md   += "### 📚 Document Coverage\n\n| Document | Chunks | % |\n|---|---|---|\n"
    for src, cnt in sorted(dist.items(), key=lambda x: -x[1]):
        pct = round(cnt / total * 100, 1)
        bar = "█" * min(14, max(1, int(pct / 2)))
        md += f"| {src} | {cnt} | {pct}% `{bar}` |\n"
    return md


# ══════════════════════════════════════════════════════════════════════
# TAB 9 — UPLOAD PDF
# ══════════════════════════════════════════════════════════════════════
def add_pdf(file_obj):
    global INDEX, CHUNKS
    if file_obj is None: return "⚠️ No file selected."
    try:
        new_chunks, fname = [], Path(file_obj.name).name
        with pdfplumber.open(file_obj.name) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                try:
                    text = page.extract_text()
                except Exception:
                    continue
                if not text or len(text.strip()) < 30:
                    continue
                for chunk in chunk_text(text):
                    new_chunks.append({
                        "text": chunk, "source": fname,
                        "file": fname, "page": page_num,
                    })
        if not new_chunks:
            return "⚠️ No text extracted — PDF may be scanned."
        vecs = model_embed.encode(
            [c["text"] for c in new_chunks],
            convert_to_numpy=True, batch_size=32,
        ).astype("float32")
        faiss.normalize_L2(vecs)
        if INDEX is None:
            INDEX = faiss.IndexFlatIP(vecs.shape[1])
        INDEX.add(vecs)
        CHUNKS.extend(new_chunks)
        gc.collect()
        return (
            f"✅ **{fname}** added!\n\n"
            f"- New chunks: {len(new_chunks)}\n"
            f"- Total chunks: {len(CHUNKS)}\n\n"
            f"💬 Ask about it in **Smart Chat** now!"
        )
    except Exception as e:
        return f"❌ Error: {e}"

# ══════════════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════════════
CSS = """
body, .gradio-container { background: #f0f4f0 !important; }
.main-header {
    background: linear-gradient(135deg,#1a472a 0%,#2d6a4f 55%,#ce1126 100%);
    padding: 26px 20px 20px; border-radius: 14px;
    text-align: center; margin-bottom: 16px;
    box-shadow: 0 6px 24px rgba(0,0,0,0.18);
}
.info-card {
    background: #e8f5e9; border-left: 5px solid #1a472a;
    padding: 10px 14px; margin-bottom: 12px;
    color: #1a472a; font-weight: 500; border-radius: 0 6px 6px 0;
}
.agent-card {
    background: #fff8e1; border-left: 5px solid #f9a825;
    padding: 10px 14px; margin-bottom: 12px;
    color: #5d4037; font-weight: 500; border-radius: 0 6px 6px 0;
}
footer { display: none !important; }
"""

# ══════════════════════════════════════════════════════════════════════
# GRADIO APP — 10 TABS
# ══════════════════════════════════════════════════════════════════════
with gr.Blocks(css=CSS, theme=gr.themes.Soft(), title="🇵🇸 AI for Palestine") as app:

    gr.HTML("""<div class="main-header">
        <h1 style="color:white;margin:0;font-size:1.85rem;">
            🇵🇸 AI for Palestine — Smart Library
        </h1>
        <p style="color:rgba(255,255,255,0.88);margin:7px 0 0;font-size:0.97rem;">
            🤖 Agentic RAG (LangGraph) · 14 Documents (AR &amp; EN)
            · LLaMA 3.3 70B · 🇸🇦 Arabic · 🇬🇧 English · 🇫🇷 Français
        </p>
    </div>""")

    with gr.Tabs():

        # ── TAB 1: CHAT ───────────────────────────────────────────────
        with gr.TabItem("💬 Smart Chat"):
            gr.HTML("""<div class="info-card">
                🤖 <b>Agentic RAG</b> — الوكيل يُفكّر ويقرر ويسترجع ويتحقق قبل الإجابة.<br>
                اسأل بالعربية أو الإنجليزية أو الفرنسية — الاكتشاف تلقائي.<br>
                انقر على <b>"خطوات الوكيل"</b> في الإجابة لترى كيف تفكر الـ AI!
            </div>""")
            gr.HTML("""<div class="agent-card">
                ⚙️ <b>كيف يعمل الوكيل؟</b>
                Router → Retrieve → Grade → (Rewrite if needed) → Generate
            </div>""")
            chatbot_ui = gr.Chatbot(
                height=460, type="messages",
                show_copy_button=True, label="",
                render_markdown=True,
            )
            with gr.Row():
                msg_box  = gr.Textbox(
                    placeholder="What is Resolution 194? | ما هو قرار 194؟ | Qu'est-ce que la résolution 194?",
                    label="", scale=5, lines=1,
                )
                send_btn = gr.Button("Send ▶", variant="primary", scale=1)
            clear_btn = gr.Button("🗑️ Clear", size="sm")
            gr.Examples(
                examples=[
                    ["What is UN Resolution 194 and the right of return?"],
                    ["How many Palestinians were displaced in Gaza in 2024?"],
                    ["What does Rashid Khalidi say about Palestinian identity?"],
                    ["ما هو قرار 194 وما هو حق العودة؟"],
                    ["ما هي القرى الفلسطينية المذكورة في كتاب ذاكرة المكان؟"],
                    ["كم عدد النازحين الفلسطينيين في غزة عام 2024؟"],
                    ["ما الذي تتحدث عنه كتب النخبة الفلسطينية؟"],
                    ["Qu'est-ce que la résolution 194 de l'ONU?"],
                    ["Quel est le rôle de l'UNRWA en Palestine?"],
                    ["Combien de Palestiniens ont été déplacés à Gaza en 2024?"],
                    ["Que dit Rashid Khalidi sur l'identité palestinienne?"],
                ],
                inputs=msg_box,
                label="📌 أمثلة / Examples / Exemples",
            )
            send_btn.click(chat, [msg_box, chatbot_ui], [chatbot_ui, msg_box])
            msg_box.submit(chat,  [msg_box, chatbot_ui], [chatbot_ui, msg_box])
            clear_btn.click(lambda: ([], ""), outputs=[chatbot_ui, msg_box])

        # ── TAB 2: DISCOURSE ──────────────────────────────────────────
        with gr.TabItem("🔍 Discourse Analysis"):
            gr.HTML('<div class="info-card">📰 AR / EN / FR — Detect bias and framing in any text.</div>')
            with gr.Row():
                with gr.Column():
                    da_txt = gr.Textbox(
                        lines=10, label="Text to Analyze",
                        placeholder="Paste any article, speech, or report (Arabic, English, or French)...")
                    da_btn = gr.Button("🔍 Analyze", variant="primary")
                with gr.Column():
                    da_out = gr.Markdown("*Results will appear here...*")
            da_btn.click(analyze_discourse, da_txt, da_out)
            gr.Examples(
                examples=[
                    ["Israel launched a defensive operation targeting Hamas in Gaza."],
                    ["تواصل قوات الاحتلال قصف المناطق السكنية في قطاع غزة."],
                    ["Les forces israéliennes ont bombardé des zones résidentielles à Gaza."],
                ],
                inputs=da_txt,
            )

        # ── TAB 3: COMPARE ────────────────────────────────────────────
        with gr.TabItem("⚖️ Compare"):
            gr.HTML('<div class="info-card">🔎 Compare two topics from the documents (AR / EN / FR).</div>')
            with gr.Row():
                c1 = gr.Textbox(label="Topic 1 | الموضوع الأول | Sujet 1",
                                 placeholder="e.g: Resolution 194 | قرار 194 | Résolution 194")
                c2 = gr.Textbox(label="Topic 2 | الموضوع الثاني | Sujet 2",
                                 placeholder="e.g: Gaza 2024 | غزة 2024 | Gaza 2024")
            cmp_out = gr.Markdown("*Comparison will appear here...*")
            gr.Button("⚖️ Compare", variant="primary").click(compare_docs, [c1, c2], cmp_out)
            gr.Examples(
                examples=[
                    ["Resolution 194 right of return", "Gaza displacement 2024"],
                    ["النكبة 1948", "الوضع الإنساني في غزة 2024"],
                    ["النخبة الفلسطينية الجزء الأول", "النخبة الفلسطينية الجزء الثاني"],
                    ["La Nakba 1948", "La situation humanitaire à Gaza 2024"],
                ],
                inputs=[c1, c2],
            )

        # ── TAB 4: SUMMARY ────────────────────────────────────────────
        with gr.TabItem("📝 Summary"):
            gr.HTML('<div class="info-card">📖 Academic summary of any loaded document (AR / EN / FR).</div>')
            doc_dd  = gr.Dropdown(choices=LABELS, value=LABELS[0], label="Select Document")
            sum_out = gr.Markdown("*Summary will appear here...*")
            gr.Button("📝 Summarize", variant="primary").click(summarize_doc, doc_dd, sum_out)

        # ── TAB 5: MAP ────────────────────────────────────────────────
        with gr.TabItem("🗺️ Map"):
            gr.HTML('<div class="info-card">🗺️ Interactive map — Palestinian cities and villages. Click any marker for details.</div>')
            map_btn = gr.Button("🗺️ Load Map", variant="primary")
            map_out = gr.HTML(
                "<div style='text-align:center;padding:60px;color:gray;'>"
                "🗺️ Click above to load the interactive map...</div>"
            )
            map_btn.click(fn=build_map, inputs=[], outputs=map_out)

        # ── TAB 6: TIMELINE ───────────────────────────────────────────
        with gr.TabItem("📅 Timeline"):
            gr.HTML('<div class="info-card">📅 Auto-generated historical timeline extracted from documents.</div>')
            tl_btn = gr.Button("📅 Generate Timeline", variant="primary")
            tl_out = gr.HTML(
                "<div style='text-align:center;padding:60px;color:gray;'>"
                "Click above to generate the timeline...</div>"
            )
            tl_btn.click(fn=build_timeline, inputs=[], outputs=tl_out)

        # ── TAB 7: WORD CLOUD ─────────────────────────────────────────
        with gr.TabItem("☁️ Word Cloud"):
            gr.HTML('<div class="info-card">☁️ Visual word frequency per document.</div>')
            wc_dd  = gr.Dropdown(choices=LABELS, value=LABELS[0], label="Select Document")
            wc_btn = gr.Button("☁️ Generate Word Cloud", variant="primary")
            wc_out = gr.HTML(
                "<div style='text-align:center;padding:60px;color:gray;'>"
                "Select a document and click above...</div>"
            )
            wc_btn.click(fn=build_wordcloud, inputs=wc_dd, outputs=wc_out)

        # ── TAB 8: STATS ──────────────────────────────────────────────
        with gr.TabItem("📊 Stats"):
            gr.HTML('<div class="info-card">📈 Document coverage and database overview.</div>')
            stats_md = gr.Markdown()
            gr.Button("🔄 Refresh", variant="primary").click(get_stats, outputs=stats_md)
            app.load(fn=get_stats, outputs=stats_md)

        # ── TAB 9: UPLOAD ─────────────────────────────────────────────
        with gr.TabItem("📎 Upload PDF"):
            gr.HTML('<div class="info-card">🔐 Upload a new PDF — indexed instantly and available in Smart Chat.</div>')
            up_file = gr.File(label="Choose PDF", file_types=[".pdf"])
            up_btn  = gr.Button("➕ Add to Database", variant="primary")
            up_out  = gr.Markdown("*Result will appear here...*")
            up_btn.click(add_pdf, up_file, up_out)
            gr.Markdown("> 🔐 **Evaluators:** this tab is for the **secret PDF test**.")

        # ── TAB 10: ABOUT ─────────────────────────────────────────────
        with gr.TabItem("ℹ️ About"):
            gr.Markdown(f"""
## 🇵🇸 AI for Palestine — Smart Library (Agentic RAG Edition)

### ⚙️ Stack
| Component | Technology |
|---|---|
| **Agent Framework** | LangGraph (StateGraph) |
| **LLM** | `{LLM_MODEL}` via Groq |
| **Embeddings** | `all-MiniLM-L6-v2` |
| **Vector Search** | FAISS IndexFlatIP (in-memory, free) |
| **PDF Parser** | pdfplumber |
| **UI** | Gradio 5.x |
| **Languages** | 🇸🇦 Arabic · 🇬🇧 English · 🇫🇷 French |

### ✅ What's New vs Classic RAG
| Feature | Classic RAG | Agentic RAG (This App) |
|---|---|---|
| **Router** | ❌ Always retrieves | ✅ Decides if retrieval is needed |
| **Grader** | ❌ Uses results blindly | ✅ Evaluates retrieval quality |
| **Rewriter** | ❌ Fixed query | ✅ Reformulates weak queries (max 2×) |
| **Transparency** | ❌ Black box | ✅ Shows agent steps in each answer |
| **French** | ❌ Not supported | ✅ Full AR / EN / FR support |

### 🔀 Agent Decision Graph
```
[START]
   │
   ▼
[ROUTER] ── general ──────────────────► [GENERATE_DIRECT] ──► [END]
   │
retrieve
   │
   ▼
[RETRIEVE]
   │
   ▼
[GRADE] ── not_relevant (≤2 retries) ──► [REWRITE] ──► [RETRIEVE]
   │
relevant
   │
   ▼
[GENERATE] ────────────────────────────────────────────────► [END]
```

### 📚 Documents (14)
| # | Document | Lang |
|---|---|---|
| 1 | UN Resolution 194 (1948) | 🇬🇧 |
| 2 | UNRWA Technical Report 2024 | 🇬🇧 |
| 3 | Humanitarian Situation Update 176 | 🇬🇧 |
| 4 | Gaza Update Report Nov 2024 | 🇬🇧 |
| 5 | Israel-Palestine Timeline 2024-25 | 🇬🇧 |
| 6 | Palestinian Historical Calendar | 🇬🇧 |
| 7 | Palestinian Identity — Rashid Khalidi | 🇬🇧 |
| 8 | The Hundred Years War on Palestine | 🇬🇧 |
| 9 | Books on Palestine 1950-2024 | 🇬🇧 |
| 10 | ذاكرة المكان | 🇸🇦 |
| 11 | فلسطين العربية | 🇸🇦 |
| 12 | فلسطين — وثيقة تاريخية | 🇸🇦 |
| 13 | النخبة الفلسطينية — الجزء الأول | 🇸🇦 |
| 14 | النخبة الفلسطينية — الجزء الثاني | 🇸🇦 |
""")

app.launch()