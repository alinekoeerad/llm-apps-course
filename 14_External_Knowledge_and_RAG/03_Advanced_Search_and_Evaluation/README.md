# بخش ۳: جست‌وجوی پیشرفته و ارزیابی (Advanced Search and Evaluation)

این پوشه شامل مباحث پیشرفته‌تر معماری RAG، چت‌بات‌های دارای حافظه و تعاملی و ابزارهای ارزیابی است.

---

## 🗂️ فهرست درسنامه‌ها و نت‌بوک‌ها

### ۱. [`01_conversational_rag.ipynb`](./01_conversational_rag.ipynb)
* **مفاهیم اصلی:**
  * چالش بزرگ سیستم‌های بدون حالت (Stateless RAG) در درک ضمایر و پرسش‌های وابسته در مکالمات چندنوبته (Multi-Turn).
  * معماری دو مرحله‌ای RAG تعاملی: تفکیک بازنویسی سوال از بازیابی اسناد.
  * پیاده‌سازی **`create_history_aware_retriever`** برای بازنویسی هوشمند سوال کاربر به یک سوال مستقل و قابل فهم (Standalone Question Reformulation).
  * زنجیره تلفیق و پاسخ نهایی با **`create_stuff_documents_chain`** و **`create_retrieval_chain`**.
  * شبیه‌سازی مکالمات و آپدیت تاریخچه با کلاس‌های استاندارد **`HumanMessage`** و **`AIMessage`**.
  * مدیریت وضعیت و نشست‌های چندکاربره (Session Management) با استفاده از **`RunnableWithMessageHistory`** و نگهداری حافظه اختصاصی بر اساس `session_id`.
  * تحلیل چالش‌های عملیاتی در محیط‌های پروداکشن: مدیریت تاخیر مضاعف (Latency Trade-offs)، پیشگیری از سرریز کانتکست (Context Overflow) و پیاده‌سازی استریمینگ (`stream()`).

---

### ۲. [`02_reranking_cross_encoders.ipynb`](./02_reranking_cross_encoders.ipynb)
* **مفاهیم اصلی:**
  * محدودیت‌های بنیادین Bi-Encoderها در از دست دادن جزئیات معنایی بردارها در برابر دقت فوق‌العاده مکانیزم توجه جفتی در Cross-Encoderها.
  * استراتژی بازیابی دو مرحله‌ای (Two-Stage Retrieval): تولید سریع کاندیداها با Bi-Encoder (تعداد بالا، مثلاً $k=20$) و سپس بازرتبه‌بندی دقیق با Cross-Encoder ($top\_n=3$).
  * پیاده‌سازی رتبه‌بندی مجدد با مدلهای **`FlashRank`**، **`HuggingFaceCrossEncoder`** (`BAAI/bge-reranker-base`) و ماژول تجاری **`CohereRerank`** (`rerank-multilingual-v3.0`).
  * کالبدشکافی پدیده **Lost in the Middle** و انتقال برترین اسناد مرتبط به ابتدای پرامپت (جایگاه طلایی) برای افزایش چشمگیر دقت تولید پاسخ LLM.
  * راستی‌آزمایی بر روی متون زبان فارسی و کوئری‌های معنایی مبهم (نمونه پرسش ارباب حلقه‌ها و سیاست).

