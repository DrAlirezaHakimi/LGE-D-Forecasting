# گزارش تغییرات نسخه Expanded Methods

این نسخه برای حل ایراد «کوتاه بودن مقاله و ناکافی بودن جزئیات Methods / Experimental Setup» آماده شده است.

## تغییرات اصلی

1. بخش 4 از یک توضیح کوتاه به چند زیربخش رسمی تبدیل شد:
   - 4.1 Forecasting problem and causal information set
   - 4.2 Local Geometric Extrapolation rule
   - 4.3 Numerical safeguards and admissibility conditions
   - 4.4 Local Geometric Score
   - 4.5 Decision rule, threshold, and recommendation output
   - Algorithm 1

2. بخش 5 به یک Experimental Protocol کامل تبدیل شد:
   - Dataset groups and rationale
   - Cold-start rolling-origin protocol
   - Baseline models and implementation details
   - Metrics, ranks, and computational cost
   - Diagnostic correlation and statistical tests
   - Threshold sensitivity and regret calculation
   - Reproducibility and outputs

3. مواردی که داور ممکن بود مبهم بداند روشن شده است:
   - تعریف دقیق LGS
   - پنجره تشخیص min(50,t)
   - مقدار epsilon=1e-8
   - منطق tau=0.65
   - نحوه محاسبه regret
   - جایگاه multi-lead به عنوان stress test
   - تنظیمات baselineها و محدودیت fast classical baselines

## نکته باقی‌مانده

بخش Data and code availability هنوز باید با لینک نهایی GitHub/Zenodo جایگزین شود.
