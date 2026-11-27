"""
LibreChat Evaluation, Checkpointing, and Export Script
======================================================
This script:
1. Runs the complete RAG pipeline on all 16 competition questions.
2. Implements Checkpointing (incremental saving) to resume safely upon interruption.
3. Implements Rate Limit (HTTP 429) handling and exponential backoff retry.
4. Generates:
   - answers.json: Exact competition format required by Quera judge.
   - evaluation_log.json & evaluation_log.csv: Detailed logs (question, reasoning, sources, answer) for debugging.
   - result.zip: Final packaged submission bundle.
5. Runs an automated validation suite to guarantee compliance with all competition constraints:
   - Exactly 16 questions (1 to 16)
   - Non-empty answers
   - Maximum 4 words per answer
   - Strict "بله" or "خیر" for yes/no questions
"""

import os
import sys
import re
import json
import time
import csv
import zipfile
from typing import List, Dict, Any, Optional

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"

from dotenv import load_dotenv
load_dotenv()

# Add current dir to sys.path
curr_dir = os.path.dirname(os.path.abspath(__file__))
if curr_dir not in sys.path:
    sys.path.append(curr_dir)

from advanced_retriever import AdvancedLibreRetriever
from rag_pipeline import answer_question, build_rag_chain


# ==============================================================================
# 1. Official 16 Competition Questions
# ==============================================================================

COMPETITION_QUESTIONS = [
    {
        "number": 1,
        "query": "پرسش ۱: توروالدز برای کار در چه موسسه‌ای دانشگاه هلسینکی را ترک گفت؟",
        "type": "entity"
    },
    {
        "number": 2,
        "query": "پرسش ۲: آندرو تاننباوم استاد کدام دانشگاه است؟",
        "type": "entity"
    },
    {
        "number": 3,
        "query": "پرسش ۳: در سال ۲۰۰۶ چند درصد از هسته لینوکس توسط توروالدز نوشته شد (به عدد)؟",
        "type": "number"
    },
    {
        "number": 4,
        "query": "پرسش ۴: چه کسی بنیاد نرم‌افزارهای آزاد را بنا نهاد؟",
        "type": "entity"
    },
    {
        "number": 5,
        "query": "پرسش ۵: ریچارد استالمن در ۲۱ سالگی در کدام شرکت کار می‌کرد؟",
        "type": "entity"
    },
    {
        "number": 6,
        "query": "پرسش ۶: یکی از مشهورترین پروژه‌هایی که در ابتدا پروژه‌ی آزاد و آکادمیک بود اما بعد وارد محیط بسته‌ی تجاری شد چه بود؟",
        "type": "entity"
    },
    {
        "number": 7,
        "query": "پرسش ۷: لینکدین در سانسور کردن حساب‌ها به درخواست چه کشوری مشهور است؟",
        "type": "entity"
    },
    {
        "number": 8,
        "query": "پرسش ۸: ریچارد استالمن پیشنهاد می‌کند به‌جای گوگل مپ از چه سرویسی استفاده کنیم؟",
        "type": "entity"
    },
    {
        "number": 9,
        "query": "پرسش ۹: آزادی صفرم در نرم‌افزار آزاد چه عنوانی دارد؟",
        "type": "entity"
    },
    {
        "number": 10,
        "query": "پرسش ۱۰: آیا یک نرم‌افزار آزاد لزوماً رایگان است (بله یا خیر)؟",
        "type": "yes_no"
    },
    {
        "number": 11,
        "query": "پرسش ۱۱: استاندارد ناظر بر فایل‌ها و دایرکتوری‌ها به‌اختصار چه نامیده می‌شود؟",
        "type": "entity"
    },
    {
        "number": 12,
        "query": "پرسش ۱۲: اولین ریپلای به ایمیل درخواست کار چیست؟",
        "type": "entity"
    },
    {
        "number": 13,
        "query": "پرسش ۱۳: اگر امروز که از شنبه ورزش می‌کنم در واقع دچار چه بایاسی شده‌ایم؟",
        "type": "entity"
    },
    {
        "number": 14,
        "query": "پرسش ۱۴: دنبال یاد گرفتن کدوم یکی باشیم: برنامه‌نویسی یا دستور زبان یک زبان خاص؟",
        "type": "entity"
    },
    {
        "number": 15,
        "query": "پرسش ۱۵: اگه هدف‌مون اینه که بریم گوگل کار کنیم اول از همه چه‌چیزی رو سرچ کنیم؟",
        "type": "entity"
    },
    {
        "number": 16,
        "query": "پرسش ۱۶: در بیانیه‌ی هکرها گفته شده که جرم آن‌ها در یک کلمه چیست؟",
        "type": "entity"
    }
]


# ==============================================================================
# 2. Robust Pipeline Execution with Retry & Checkpointing
# ==============================================================================

def execute_with_retry(
    query: str,
    q_num: int,
    retriever: AdvancedLibreRetriever,
    chain: Any,
    max_retries: int = 4,
    base_delay: float = 3.0
) -> Dict[str, Any]:
    """Executes answer_question with exponential backoff on rate limits or API errors."""
    for attempt in range(1, max_retries + 1):
        try:
            res = answer_question(
                query=query,
                retriever=retriever,
                rag_chain=chain,
                question_number=q_num,
                top_k=10,
                rerank=False
            )
            return res
        except Exception as e:
            err_msg = str(e)
            print(f"  ⚠️ Error answering Q{q_num} (attempt {attempt}/{max_retries}): {err_msg}")
            if attempt == max_retries:
                # Return placeholder on fatal failure
                return {
                    "question_number": q_num,
                    "answer": "نامشخص",
                    "reasoning": f"Failed after {max_retries} attempts: {err_msg}",
                    "context_sources": []
                }
            sleep_time = base_delay * (2 ** (attempt - 1))
            print(f"  ⏳ Waiting {sleep_time:.1f}s before retry...")
            time.sleep(sleep_time)


def run_evaluation_suite(
    output_dir: Optional[str] = None,
    force_restart: bool = False
) -> Dict[str, Any]:
    """
    Runs the full evaluation, checkpointing results progressively to disk.
    """
    if output_dir is None:
        output_dir = os.path.join(curr_dir, "librechat")
    os.makedirs(output_dir, exist_ok=True)
    
    checkpoint_file = os.path.join(output_dir, "evaluation_checkpoint.json")
    answers_json_file = os.path.join(output_dir, "answers.json")
    log_json_file = os.path.join(output_dir, "evaluation_log.json")
    log_csv_file = os.path.join(output_dir, "evaluation_log.csv")
    
    # 1. Load Checkpoint if present
    saved_results: Dict[int, Dict[str, Any]] = {}
    if os.path.exists(checkpoint_file) and not force_restart:
        try:
            with open(checkpoint_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                saved_results = {item["question_number"]: item for item in data}
            print(f"🔄 Checkpoint found with {len(saved_results)} answered questions.")
        except Exception:
            saved_results = {}
            
    # 2. Initialize Retriever & LLM
    print("🚀 Initializing Retriever and Chain...")
    retriever = AdvancedLibreRetriever()
    chain = build_rag_chain()
    
    # 3. Process Questions
    print("\n" + "=" * 80)
    print("📋 شروع ارزیابی ۱۶ پرسش مسابقه LibreChat:")
    print("=" * 80)
    
    for q_meta in COMPETITION_QUESTIONS:
        num = q_meta["number"]
        query = q_meta["query"]
        q_type = q_meta["type"]
        
        if num in saved_results and saved_results[num].get("answer"):
            ans = saved_results[num]["answer"]
            print(f"⏩ [سوال {num:02d}/16] از چک‌پوینت بارگذاری شد: «{ans}»")
            continue
            
        print(f"\n▶️ [سوال {num:02d}/16] در حال پردازش: {query}")
        start_t = time.time()
        res = execute_with_retry(query, num, retriever, chain)
        elapsed = time.time() - start_t
        
        # Post-validation for special types
        final_ans = res["answer"].strip()
        if q_type == "yes_no":
            if "بله" in final_ans:
                final_ans = "بله"
            elif "خیر" in final_ans or "نه" in final_ans:
                final_ans = "خیر"
            res["answer"] = final_ans
            
        # Store detailed metadata
        res["question"] = query
        res["question_type"] = q_type
        res["elapsed_sec"] = round(elapsed, 2)
        saved_results[num] = res
        
        print(f"  💡 استدلال: {res['reasoning']}")
        print(f"  🎯 پاسخ نهایی: «{res['answer']}» ({len(res['answer'].split())} کلمه) | زمان: {elapsed:.2f}s")
        
        # Progressive Checkpoint Save
        all_ordered = [saved_results[i] for i in sorted(saved_results.keys())]
        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(all_ordered, f, ensure_ascii=False, indent=2)
            
        # Short cooldown to prevent bursting
        time.sleep(1.0)
        
    # 4. Export Official answers.json (Strict Quera format)
    final_ordered = [saved_results[i] for i in sorted(saved_results.keys()) if i in range(1, 17)]
    quera_answers = [
        {
            "question_number": item["question_number"],
            "answer": item["answer"]
        }
        for item in final_ordered
    ]
    with open(answers_json_file, "w", encoding="utf-8") as f:
        json.dump(quera_answers, f, ensure_ascii=False, indent=4)
    print(f"\n✅ فایل رسمی answers.json ذخیره شد: {answers_json_file}")
    
    # 5. Export Detailed Evaluation Logs (JSON & CSV)
    with open(log_json_file, "w", encoding="utf-8") as f:
        json.dump(final_ordered, f, ensure_ascii=False, indent=2)
    print(f"✅ فایل لاگ جامع evaluation_log.json ذخیره شد: {log_json_file}")
    
    # Export CSV with UTF-8 BOM for perfect Excel support
    with open(log_csv_file, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question_number", "question", "answer", "words_count", "reasoning", "sources", "elapsed_sec"])
        for item in final_ordered:
            writer.writerow([
                item.get("question_number"),
                item.get("question"),
                item.get("answer"),
                len(item.get("answer", "").split()),
                item.get("reasoning"),
                " | ".join(item.get("context_sources", [])),
                item.get("elapsed_sec")
            ])
    print(f"✅ فایل لاگ اکسل evaluation_log.csv ذخیره شد: {log_csv_file}")
    
    # 6. Package result.zip
    notebook_path = os.path.join(output_dir, "librechat.ipynb")
    zip_path = os.path.join(output_dir, "result.zip")
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(answers_json_file, "answers.json")
        if os.path.exists(notebook_path):
            zf.write(notebook_path, "librechat.ipynb")
    print(f"📦 پکیج نهایی داوری ساخته شد: {zip_path}")
    
    # 7. Run Validation Suite
    validate_results(quera_answers, final_ordered)
    return {
        "answers": quera_answers,
        "logs": final_ordered,
        "zip_path": zip_path
    }


# ==============================================================================
# 3. Automated Validation Suite
# ==============================================================================

def validate_results(quera_answers: List[Dict[str, Any]], logs: List[Dict[str, Any]]) -> bool:
    """
    Validates output compliance with Quera competition rules:
    - Exactly 16 questions
    - Non-empty answer
    - Max 4 words per answer
    - Strict yes/no values for question 10
    """
    print("\n" + "=" * 80)
    print("🔍 اجرای اعتبارسنجی نهایی (Validation Suite):")
    print("=" * 80)
    
    all_passed = True
    issues = []
    
    if len(quera_answers) != 16:
        issues.append(f"❌ تعداد پاسخ‌ها باید ۱۶ باشد اما {len(quera_answers)} است.")
        all_passed = False
        
    for item in quera_answers:
        q_num = item.get("question_number")
        ans = str(item.get("answer", "")).strip()
        word_count = len(ans.split())
        
        # Rule 1: Non-empty
        if not ans or ans in ["None", "null", "نامشخص"]:
            issues.append(f"⚠️ سوال {q_num}: پاسخ خالی یا نامشخص است («{ans}»).")
            all_passed = False
            
        # Rule 2: Word limit (max 4 words)
        if word_count > 4:
            issues.append(f"❌ سوال {q_num}: تعداد کلمات بیش از ۴ کلمه است ({word_count} کلمه): «{ans}»")
            all_passed = False
            
        # Rule 3: Yes/No check for Q10
        if q_num == 10 and ans not in ["بله", "خیر"]:
            issues.append(f"❌ سوال ۱۰ (بله/خیر): پاسخ باید منحصراً 'بله' یا 'خیر' باشد اما «{ans}» است.")
            all_passed = False
            
    # Print formatted status table
    print(f"{'سوال':<6} | {'پاسخ نهایی':<25} | {'تعداد کلمات':<12} | {'وضعیت'}")
    print("-" * 60)
    for item in quera_answers:
        q_num = item["question_number"]
        ans = item["answer"]
        w_cnt = len(ans.split())
        status = "✅ تایید" if (ans and w_cnt <= 4 and (q_num != 10 or ans in ["بله", "خیر"])) else "❌ خطا"
        print(f"#{q_num:<5} | {ans:<25} | {w_cnt:<12} | {status}")
        
    print("-" * 60)
    if all_passed:
        print("🎉 تمام ۱۶ پاسخ کاملاً منطبق بر قوانین داوری و فرمت مورد انتظار هستند!")
    else:
        print(f"⚠️ موارد نیازمند بازبینی ({len(issues)} مورد):")
        for iss in issues:
            print(f"   • {iss}")
            
    return all_passed


if __name__ == "__main__":
    run_evaluation_suite()
