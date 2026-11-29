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
