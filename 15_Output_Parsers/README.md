# فصل ۱۵: پردازش خروجی‌ها (Output Parsers)

ابزارها و تکنیک‌های تبدیل متن خام مدل‌های زبانی به انواع داده‌ای استاندارد، ساختاریافته و قابل پردازش در اپلیکیشن‌ها (Strings, Lists, JSON, Pydantic).

## 📂 بخش‌ها و سرفصل‌ها

- **[بخش ۱: خروجی‌های ساختاریافته و JSON (01_JSON_and_Structured_Output)](./01_JSON_and_Structured_Output)**
  - درس اول: مبانی پردازش خروجی (`StrOutputParser`, `CommaSeparatedListOutputParser`, `partial_variables`)
  - درس دوم: خروجی JSON و مهار اسکیما (`JsonOutputParser`, `Schema Enforcement`, `JSON Mode`)
  - درس سوم: خروجی ساختاریافته با پایدانتیک (`PydanticOutputParser`, `BaseModel`, `Nested Structures`)
  - درس چهارم: خروجی بدون پارسر (`.with_structured_output()`, Native Tool Calling, Retry & Resilience)
