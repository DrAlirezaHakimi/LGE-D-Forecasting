# راهنمای آپلود در GitHub و گرفتن DOI از Zenodo

1. فایل ZIP را باز کنید.
2. داخل پوشه `LGE-D-Forecasting_GitHub_Ready` بروید.
3. در ریپازیتوری GitHub با نام `LGE-D-Forecasting`، فایل‌ها و پوشه‌های همین پوشه را آپلود کنید.

روش پیشنهادی با Git:

```bash
git init
git add .
git commit -m "Initial LGE-D reproducibility package"
git branch -M main
git remote add origin https://github.com/DrAlirezaHakimi/LGE-D-Forecasting.git
git push -u origin main
```

بعد از آپلود:

1. در GitHub از بخش Releases یک release با tag `v1.0.0` بسازید.
2. در Zenodo با حساب GitHub وارد شوید.
3. repository را در Zenodo فعال کنید.
4. release را publish کنید تا Zenodo DOI بسازد.
5. DOI را در مقاله و فایل `CITATION.cff` جایگزین کنید.
