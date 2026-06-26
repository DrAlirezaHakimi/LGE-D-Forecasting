# مخزن LGE-D Forecasting

این مخزن شامل کد پایتون، تعریف بنچمارک‌ها، جدول‌های خروجی، شکل‌ها و فایل‌های تکمیلی مقاله LGE-D است.

عنوان مقاله:

**When Is Model Complexity Necessary? A Conservative Zero-Training Diagnostic Gatekeeper for Time-Series Forecasting**

## محتوای مخزن

- `src/`: پیاده‌سازی LGE، شاخص LGS، مدل‌های baseline، ارزیابی، آزمون‌های آماری و رسم شکل‌ها.
- `run_eswa_final.py`: اسکریپت اصلی بازتولید آزمایش‌ها.
- `results/`: خروجی‌های نهایی مقاله شامل CSV و XLSX.
- `figures/`: شکل‌های استفاده‌شده در مقاله و Supplement.
- `data/custom_csv/`: محل قرار دادن دیتاست‌های واقعی اختیاری با فرمت CSV.
- `manuscript/`: نسخه نهایی مقاله با Expanded Methods.
- `supplementary/`: فایل Supplementary Materials.
- `docs/`: یادداشت‌های ارسال، بازتولید و Data Availability.

## نصب

```bash
pip install -r requirements.txt
```

## اجرای سریع

```bash
python run_eswa_final.py --mode quick
```

یا در ویندوز:

```bash
run_quick_test.bat
```

## اجرای کامل مشابه مقاله

```bash
python run_eswa_final.py --mode full --repeats 5 --train_sizes 3 5 10 20 50 100 --horizons 1 2 3 5 10
```

یا در ویندوز:

```bash
run_full_eswa.bat
```

اگر زمان اجرا زیاد بود:

```bash
python run_eswa_final.py --mode full --repeats 5 --train_sizes 3 5 10 20 50 100 --horizons 1 2 3 5 10 --skip_ml
```

## خروجی‌های نهایی موجود در مخزن

خروجی‌های نهایی اجرای مقاله داخل پوشه `results/` قرار گرفته‌اند. مهم‌ترین فایل‌ها:

- `ESWA_Final_Tables.xlsx`
- `metrics_all.csv`
- `submission_numbers_summary.txt`
- `group_summary.csv`
- `real_dataset_summary.csv`
- `diagnostic_correlation.csv`
- `lgs_threshold_sensitivity.csv`
- `multilead_stress_summary.csv`
- `pairwise_lge_tests_all.csv`
- `pairwise_lge_tests_geometric.csv`
- `friedman_tests.csv`
- `ablation_local_methods.csv`
- `run_manifest.json`

## دیتاست‌های سفارشی

اگر دیتاست واقعی خودتان را اضافه می‌کنید، فایل CSV را داخل مسیر زیر قرار دهید:

```text
data/custom_csv/
```

فایل بهتر است ستون `value` داشته باشد. سپس اجرا کنید:

```bash
python run_eswa_final.py --mode full --include_custom_csv
```

## نکته بازتولید

اجرای نهایی مقاله 31,850 ردیف نتیجه، 76 دیتاست، 14 مدل، 6 اندازه cold-start و 5 افق پیش‌بینی تولید کرده است. زمان اجرا به سخت‌افزار و مدل‌های انتخابی وابسته است.
