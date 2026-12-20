---
title: "Supplementary tables"
author: "Amaan Shaikh · MSc Data Science, Berliner Hochschule für Technik (BHT)"
subtitle: "Decision Thresholds and Estimated Business Cost in Credit-Card Fraud Detection"
---

These tables complement Appendix C of the report. All are generated from the result files in `results/` by `scripts/04_render_report.py`. Policy names follow the report: Default 0.5; F1-tuned threshold; Searched cost threshold (empirical cost search); Value rule = transaction-value rule (amount-dependent rule on Platt-calibrated scores; "Value rule, raw" on raw scores); Cost-derived = cost-derived global threshold (Elkan's *t*\*). *p* is the raw score, *q* the Platt-calibrated score. Rounded values may not add up exactly; computations use unrounded costs.

| Model | Scores | Predicted p bin | Transactions | Frauds | Mean predicted | Observed rate |
|:------|:------|------:|------:|------:|------:|------:|
| LR | raw | 0–0.001 | 97,645 | 8 | 0.03% | 0.01% |
| LR | raw | 0.001–0.01 | 15,587 | 13 | 0.24% | 0.08% |
| LR | raw | 0.01–0.05 | 475 | 7 | 1.85% | 1.47% |
| LR | raw | 0.05–0.1 | 66 | 7 | 7.21% | 10.61% |
| LR | raw | 0.1–0.2 | 30 | 13 | 14.53% | 43.33% |
| LR | raw | 0.2–0.5 | 29 | 16 | 33.50% | 55.17% |
| LR | raw | 0.5–1 | 91 | 68 | 82.79% | 74.73% |
| LR | Platt | 0–0.001 | 101,458 | 12 | 0.02% | 0.01% |
| LR | Platt | 0.001–0.01 | 11,482 | 10 | 0.26% | 0.09% |
| LR | Platt | 0.01–0.05 | 751 | 7 | 1.79% | 0.93% |
| LR | Platt | 0.05–0.1 | 67 | 5 | 6.91% | 7.46% |
| LR | Platt | 0.1–0.2 | 32 | 13 | 14.14% | 40.62% |
| LR | Platt | 0.2–0.5 | 29 | 14 | 29.47% | 48.28% |
| LR | Platt | 0.5–1 | 104 | 71 | 85.49% | 68.27% |
| RF | raw | 0–0.001 | 96,778 | 11 | 0.00% | 0.01% |
| RF | raw | 0.001–0.01 | 14,666 | 6 | 0.37% | 0.04% |
| RF | raw | 0.01–0.05 | 2,160 | 10 | 1.70% | 0.46% |
| RF | raw | 0.05–0.1 | 126 | 0 | 7.16% | 0.00% |
| RF | raw | 0.1–0.2 | 58 | 5 | 13.60% | 8.62% |
| RF | raw | 0.2–0.5 | 38 | 12 | 32.35% | 31.58% |
| RF | raw | 0.5–1 | 97 | 88 | 80.02% | 90.72% |
| RF | Platt | 0–0.001 | 102,170 | 12 | 0.00% | 0.01% |
| RF | Platt | 0.001–0.01 | 10,754 | 10 | 0.28% | 0.09% |
| RF | Platt | 0.01–0.05 | 777 | 4 | 1.86% | 0.51% |
| RF | Platt | 0.05–0.1 | 68 | 3 | 6.63% | 4.41% |
| RF | Platt | 0.1–0.2 | 31 | 5 | 14.91% | 16.13% |
| RF | Platt | 0.2–0.5 | 31 | 13 | 34.85% | 41.94% |
| RF | Platt | 0.5–1 | 92 | 85 | 80.05% | 92.39% |
| GB | raw | 0–0.001 | 113,470 | 26 | 0.00% | 0.02% |
| GB | raw | 0.001–0.01 | 280 | 5 | 0.27% | 1.79% |
| GB | raw | 0.01–0.05 | 37 | 1 | 2.07% | 2.70% |
| GB | raw | 0.05–0.1 | 9 | 0 | 6.60% | 0.00% |
| GB | raw | 0.1–0.2 | 6 | 1 | 15.49% | 16.67% |
| GB | raw | 0.2–0.5 | 10 | 2 | 30.14% | 20.00% |
| GB | raw | 0.5–1 | 111 | 97 | 95.64% | 87.39% |
| GB | Platt | 0–0.001 | 107,792 | 13 | 0.02% | 0.01% |
| GB | Platt | 0.001–0.01 | 5,697 | 12 | 0.22% | 0.21% |
| GB | Platt | 0.01–0.05 | 269 | 6 | 1.91% | 2.23% |
| GB | Platt | 0.05–0.1 | 25 | 0 | 6.93% | 0.00% |
| GB | Platt | 0.1–0.2 | 15 | 1 | 15.26% | 6.67% |
| GB | Platt | 0.2–0.5 | 14 | 4 | 36.52% | 28.57% |
| GB | Platt | 0.5–1 | 111 | 96 | 92.69% | 86.49% |

: Table S1. Reliability bins (predicted probability) on the pooled test windows.

| Model | Rule | Raw scores | Platt scores | Platt − raw | 95% interval |
|:------|:------|------:|------:|------:|------:|
| LR | Default 0.5 | 13,169 | 12,702 | −466 | \[−1,575; +425\] |
| LR | F1-tuned | 8,426 | 8,414 | −12 | \[−62; +38\] |
| LR | Searched cost | 11,686 | 11,711 | +25 | \[0; +62\] |
| LR | Cost-derived | 8,630 | 8,684 | +54 | \[−176; +232\] |
| LR | Value rule | 8,425 | 7,807 | −618 | \[−2,297; +375\] |
| RF | Default 0.5 | 10,363 | 10,335 | −28 | \[−67; −1\] |
| RF | F1-tuned | 8,869 | 8,869 | 0 | \[−38; +38\] |
| RF | Searched cost | 8,081 | 8,104 | +23 | \[−25; +75\] |
| RF | Cost-derived | 8,308 | 7,820 | −488 | \[−650; −327\] |
| RF | Value rule | 9,501 | 9,425 | −76 | \[−1,650; +2,146\] |
| GB | Default 0.5 | 7,900 | 7,931 | +31 | \[−34; +110\] |
| GB | F1-tuned | 7,928 | 7,928 | 0 | \[0; 0\] |
| GB | Searched cost | 8,197 | 8,197 | 0 | \[0; 0\] |
| GB | Cost-derived | 7,737 | 7,850 | +113 | \[−12; +225\] |
| GB | Value rule | 7,531 | 7,574 | +43 | \[−1,370; +813\] |

: Table S2. Every rule on raw and Platt scores; difference with 95% paired-bootstrap interval.

| Model | Comparison A − B | Difference | 95% interval | Per fold 1–4 | A cheaper |
|:------|:-----------------------------|--------:|------------:|-------------------:|------:|
| LR | Searched cost − Default | −1,482 | \[−4,112; +184\] | +66, −8, −1,058, −482 | 3/4 |
| LR | Searched cost − F1-tuned | +3,260 | \[+881; +6,726\] | 0, +3,088, 0, +172 | 0/4 |
| LR | Value rule − Searched cost | −3,880 | \[−7,544; −1,044\] | −481, −2,966, −178, −255 | 4/4 |
| LR | Value rule − Value rule (raw) | −618 | \[−2,297; +375\] | −546, +30, −89, −13 | 3/4 |
| LR | Cost-derived − Default | −4,485 | \[−8,708; −1,107\] | +178, −2,985, −1,071, −607 | 3/4 |
| LR | Cost-derived − Searched cost | −3,002 | \[−6,271; −614\] | +112, −2,977, −12, −125 | 3/4 |
| LR | Cost-derived − F1-tuned | +258 | \[−53; +660\] | +112, +111, −12, +47 | 1/4 |
| RF | Searched cost − Default | −2,282 | \[−5,363; +213\] | −21, −921, −1,402, +62 | 3/4 |
| RF | Searched cost − F1-tuned | −788 | \[−2,972; +681\] | −26, −591, −170, 0 | 3/4 |
| RF | Value rule − Searched cost | +1,344 | \[+977; +1,712\] | +154, +68, +490, +633 | 0/4 |
| RF | Value rule − Value rule (raw) | −76 | \[−1,650; +2,146\] | +724, −338, −550, +88 | 2/4 |
| RF | Cost-derived − Default | −2,543 | \[−5,606; −60\] | +43, −1,434, −1,365, +212 | 2/4 |
| RF | Cost-derived − Searched cost | −261 | \[−461; −61\] | +64, −512, +38, +150 | 1/4 |
| RF | Cost-derived − F1-tuned | −1,049 | \[−3,290; +430\] | +38, −1,104, −133, +150 | 2/4 |
| GB | Searched cost − Default | +297 | \[+148; +438\] | +124, +12, +38, +123 | 0/4 |
| GB | Searched cost − F1-tuned | +269 | \[+123; +411\] | +124, +32, +38, +75 | 0/4 |
| GB | Value rule − Searched cost | −623 | \[−2,305; +444\] | +53, −258, +81, −499 | 2/4 |
| GB | Value rule − Value rule (raw) | +43 | \[−1,370; +813\] | +150, +112, +162, −382 | 1/4 |
| GB | Cost-derived − Default | −50 | \[−806; +382\] | +87, −285, +25, +123 | 1/4 |
| GB | Cost-derived − Searched cost | −347 | \[−1,029; +25\] | −38, −297, −12, 0 | 3/4 |
| GB | Cost-derived − F1-tuned | −79 | \[−785; +349\] | +87, −265, +25, +75 | 1/4 |

: Table S3. All paired comparisons: observed difference, 95% interval, per-fold differences and windows in which A was cheaper.

Table S4 gives the total estimated cost (EUR) in every model–scenario combination; bold marks the cheapest rule.

| c~f~ (EUR) | λ | Default 0.5 | F1-tuned | Searched cost | Value rule, raw | Value rule | Cost-derived |
|------:|------:|------:|------:|------:|------:|------:|------:|
| 0 | 0.5 | 6,583 | 4,142 | 4,462 | **3,734** | 3,853 | 4,199 |
| 0 | 1 | 12,939 | 7,916 | 8,256 | 7,390 | **6,832** | 7,439 |
| 0 | 2 | 25,650 | 15,465 | 15,175 | 13,659 | **13,464** | 14,505 |
| 0 | 3 | 38,361 | 23,014 | 21,798 | 19,328 | **19,233** | 20,606 |
| 2.5 | 0.5 | 6,641 | 4,269 | 5,864 | 3,899 | **3,880** | 4,460 |
| 2.5 | 1 | 12,996 | 8,044 | 8,664 | **7,341** | 7,589 | 8,141 |
| 2.5 | 2 | 25,707 | 15,592 | 16,252 | 14,650 | **13,527** | 14,618 |
| 2.5 | 3 | 38,419 | 23,141 | 23,466 | 20,344 | **20,178** | 21,236 |
| 5 | 0.5 | 6,698 | 4,397 | 6,032 | 4,258 | **4,086** | 4,498 |
| 5 | 1 | 13,054 | 8,171 | 11,814 | 7,654 | **7,585** | 8,372 |
| 5 | 2 | 25,765 | 15,720 | 16,177 | 14,615 | **13,578** | 15,979 |
| 5 | 3 | 38,476 | 23,269 | 24,248 | 21,899 | **20,222** | 21,792 |
| 10 | 0.5 | 6,813 | 4,652 | 6,121 | **4,512** | 4,622 | 6,107 |
| 10 | 1 | 13,169 | 8,426 | 11,686 | 8,425 | **7,807** | 8,684 |
| 10 | 2 | 25,880 | 15,975 | 17,957 | 15,116 | **15,073** | 16,509 |
| 10 | 3 | 38,591 | 23,524 | 24,581 | 21,819 | **20,996** | 23,824 |
| 20 | 0.5 | 7,043 | 5,162 | 6,551 | **4,625** | 4,693 | 6,938 |
| 20 | 1 | 13,399 | 8,936 | 11,932 | **8,886** | 9,104 | 11,528 |
| 20 | 2 | 26,110 | 16,485 | 22,995 | 16,669 | **15,107** | 17,175 |
| 20 | 3 | 38,821 | 24,034 | 34,997 | 22,740 | **22,499** | 24,690 |
| 50 | 0.5 | 7,733 | 6,692 | 8,708 | 5,389 | **5,274** | 7,966 |
| 50 | 1 | 14,089 | 10,466 | 15,761 | **9,301** | 9,501 | 13,809 |
| 50 | 2 | 26,800 | 18,015 | 23,983 | **17,703** | 18,234 | 23,907 |
| 50 | 3 | 39,511 | **25,564** | 35,644 | 26,480 | 26,194 | 26,348 |

: Table S4a. Logistic regression, 24 scenarios.

| c~f~ (EUR) | λ | Default 0.5 | F1-tuned | Searched cost | Value rule, raw | Value rule | Cost-derived |
|------:|------:|------:|------:|------:|------:|------:|------:|
| 0 | 0.5 | 5,258 | 4,487 | 4,382 | 4,375 | 4,078 | **4,061** |
| 0 | 1 | 10,273 | 8,689 | 7,816 | 7,739 | **6,697** | 7,928 |
| 0 | 2 | 20,303 | 17,092 | 12,493 | 14,233 | **11,663** | 15,348 |
| 0 | 3 | 30,333 | 25,496 | 17,438 | 19,525 | **16,899** | 19,197 |
| 2.5 | 0.5 | 5,280 | 4,532 | 4,077 | 4,796 | 4,828 | **4,031** |
| 2.5 | 1 | 10,295 | 8,734 | 8,501 | 8,643 | 8,020 | **7,888** |
| 2.5 | 2 | 20,325 | 17,137 | 15,370 | 15,422 | **13,256** | 15,624 |
| 2.5 | 3 | 30,355 | 25,541 | 19,773 | 21,991 | **19,275** | 23,637 |
| 5 | 0.5 | 5,303 | 4,577 | 4,259 | 5,224 | 4,813 | **4,056** |
| 5 | 1 | 10,318 | 8,779 | **7,716** | 9,533 | 9,502 | 7,846 |
| 5 | 2 | 20,348 | 17,182 | 16,055 | 15,935 | **14,980** | 15,621 |
| 5 | 3 | 30,378 | 25,586 | 22,924 | 23,052 | **19,803** | 23,302 |
| 10 | 0.5 | 5,348 | 4,667 | 4,700 | 5,365 | 4,606 | **4,243** |
| 10 | 1 | 10,363 | 8,869 | 8,081 | 9,501 | 9,425 | **7,820** |
| 10 | 2 | 20,393 | 17,272 | 15,566 | 17,366 | 18,721 | **15,413** |
| 10 | 3 | 30,423 | 25,676 | 24,294 | 23,962 | **22,462** | 23,294 |
| 20 | 0.5 | 5,438 | 4,847 | 4,860 | 5,243 | 4,523 | **4,362** |
| 20 | 1 | 10,453 | 9,049 | 9,130 | 10,738 | 9,274 | **8,275** |
| 20 | 2 | 20,483 | 17,452 | 15,724 | 18,821 | 18,894 | **15,432** |
| 20 | 3 | 30,513 | 25,856 | **22,681** | 28,306 | 28,283 | 23,086 |
| 50 | 0.5 | 5,708 | 5,387 | 5,190 | 5,451 | **5,121** | 5,650 |
| 50 | 1 | 10,723 | 9,589 | 9,610 | 10,594 | 9,297 | **8,582** |
| 50 | 2 | 20,753 | 17,992 | 18,151 | 21,294 | 18,039 | **16,775** |
| 50 | 3 | 30,783 | 26,396 | 25,945 | 30,697 | 28,474 | **23,251** |

: Table S4b. Random forest, 24 scenarios.

| c~f~ (EUR) | λ | Default 0.5 | F1-tuned | Searched cost | Value rule, raw | Value rule | Cost-derived |
|------:|------:|------:|------:|------:|------:|------:|------:|
| 0 | 0.5 | 4,019 | 4,025 | 4,070 | 3,805 | **3,714** | 3,995 |
| 0 | 1 | 7,760 | 7,768 | 7,787 | 7,430 | 7,436 | **6,861** |
| 0 | 2 | 15,243 | 15,254 | 15,222 | **12,889** | 13,351 | 13,487 |
| 0 | 3 | 22,725 | 22,740 | 22,656 | 19,224 | **12,429** | 20,193 |
| 2.5 | 0.5 | 4,054 | 4,065 | 4,172 | **3,815** | 3,848 | 4,037 |
| 2.5 | 1 | 7,795 | 7,808 | 7,890 | 7,475 | **7,284** | 7,752 |
| 2.5 | 2 | 15,278 | 15,294 | 15,324 | 14,727 | 14,734 | **13,464** |
| 2.5 | 3 | 22,760 | 22,780 | 22,758 | 21,125 | 22,115 | **20,047** |
| 5 | 0.5 | 4,089 | 4,105 | 4,275 | 3,835 | **3,810** | 4,085 |
| 5 | 1 | 7,830 | 7,848 | 7,992 | 7,496 | **7,252** | 7,775 |
| 5 | 2 | 15,313 | 15,334 | 15,426 | 14,790 | 14,572 | **13,447** |
| 5 | 3 | 22,795 | 22,820 | 22,861 | 22,011 | 22,017 | **20,075** |
| 10 | 0.5 | 4,159 | 4,185 | 4,385 | **3,867** | 4,140 | 4,157 |
| 10 | 1 | 7,900 | 7,928 | 8,197 | **7,531** | 7,574 | 7,850 |
| 10 | 2 | 15,383 | 15,414 | 15,632 | 14,825 | **14,402** | 15,272 |
| 10 | 3 | 22,865 | 22,900 | 23,066 | 22,126 | 21,750 | **20,819** |
| 20 | 0.5 | 4,299 | 4,345 | 4,611 | **3,910** | 4,140 | 4,302 |
| 20 | 1 | 8,040 | 8,088 | 8,607 | **7,579** | 7,622 | 8,083 |
| 20 | 2 | 15,523 | 15,574 | 16,042 | **14,931** | 15,043 | 15,417 |
| 20 | 3 | 23,005 | 23,060 | 23,476 | 22,206 | **21,470** | 22,820 |
| 50 | 0.5 | 4,719 | 4,825 | 4,568 | **4,002** | 4,129 | 4,779 |
| 50 | 1 | 8,460 | 8,568 | 9,197 | **7,751** | 8,284 | 8,840 |
| 50 | 2 | 15,943 | 16,054 | 16,876 | **15,156** | 16,204 | 15,946 |
| 50 | 3 | 23,425 | 23,540 | 24,706 | 22,499 | **22,372** | 23,367 |

: Table S4c. Gradient boosting, 24 scenarios.

| c~r~ (EUR) | Default | Searched cost | Cost-derived | Reduction, search | Reduction, cost-derived | Search thresholds by fold |
|-------:|--------:|--------:|--------:|--------:|--------:|:--------------------|
| 1 | 10,217 | 7,840 | 7,675 | 23.3% | 24.9% | 0.260, 0.046, 0.170, 0.280 |
| 2.5 | 10,363 | 8,081 | 7,820 | 22.0% | 24.5% | 0.450, 0.046, 0.170, 0.280 |
| 5 | 10,605 | 8,518 | 8,113 | 19.7% | 23.5% | 0.450, 0.046, 0.170, 0.280 |
| 10 | 11,090 | 9,780 | 8,950 | 11.8% | 19.3% | 0.650, 0.590, 0.170, 0.280 |

: Table S5. Random forest: review cost per alert (friction and *λ* at base values).

| Model | Rule | e = 1 | e = 0.75 | e = 0.5 |
|:------|:------|------:|------:|------:|
| LR | Default 0.5 | 13,169 | 14,981 | 16,793 |
| LR | F1-tuned | 8,426 | 11,529 | 14,632 |
| LR | Searched cost | 11,686 | 14,017 | 16,101 |
| LR | Value rule, raw | 8,425 | 11,636 | 14,492 |
| LR | Value rule | 7,807 | 11,088 | 14,602 |
| LR | Cost-derived | 8,684 | 11,679 | 16,087 |
| RF | Default 0.5 | 10,363 | 12,845 | 15,328 |
| RF | F1-tuned | 8,869 | 11,758 | 14,647 |
| RF | Searched cost | 8,081 | 11,584 | 14,680 |
| RF | Value rule, raw | 9,501 | 12,692 | 15,345 |
| RF | Value rule | 9,425 | 12,186 | 14,586 |
| RF | Cost-derived | 7,820 | 10,967 | 14,223 |
| GB | Default 0.5 | 7,900 | 11,019 | 14,139 |
| GB | F1-tuned | 7,928 | 11,047 | 14,166 |
| GB | Searched cost | 8,197 | 11,328 | 14,365 |
| GB | Value rule, raw | 7,531 | 10,696 | 13,847 |
| GB | Value rule | 7,574 | 10,658 | 14,120 |
| GB | Cost-derived | 7,850 | 11,000 | 14,137 |

: Table S6. Total estimated cost (EUR) by prevention effectiveness *e*.

| Budget basis | Share | Model | Ranking | Budget | Alerts used | TP | FP | Cost (EUR) | Fraud value flagged (EUR) |
|:---------|-----:|:-----|:------------|------:|------:|----:|----:|-------:|---------:|
| Cost-derived | 25% | GB | Raw score | 52 | 52 | 43 | 9 | 15,407 | 4,773 |
| Cost-derived | 25% | GB | Expected loss | 52 | 52 | 29 | 23 | 9,532 | 10,788 |
| Cost-derived | 25% | GB | Net benefit | 52 | 52 | 31 | 21 | 9,461 | 10,839 |
| Cost-derived | 25% | LR | Raw score | 53 | 53 | 38 | 15 | 17,731 | 2,512 |
| Cost-derived | 25% | LR | Expected loss | 53 | 53 | 25 | 28 | 11,838 | 8,535 |
| Cost-derived | 25% | LR | Net benefit | 53 | 53 | 25 | 28 | 11,838 | 8,535 |
| Cost-derived | 25% | RF | Raw score | 60 | 60 | 49 | 11 | 15,163 | 5,058 |
| Cost-derived | 25% | RF | Expected loss | 60 | 60 | 24 | 36 | 10,053 | 10,418 |
| Cost-derived | 25% | RF | Net benefit | 60 | 60 | 27 | 33 | 9,839 | 10,601 |
| Cost-derived | 50% | GB | Raw score | 102 | 102 | 62 | 40 | 13,374 | 7,241 |
| Cost-derived | 50% | GB | Expected loss | 102 | 102 | 42 | 60 | 7,924 | 12,891 |
| Cost-derived | 50% | GB | Net benefit | 102 | 87 | 43 | 44 | 7,722 | 12,896 |
| Cost-derived | 50% | LR | Raw score | 105 | 105 | 59 | 46 | 16,357 | 4,326 |
| Cost-derived | 50% | LR | Expected loss | 105 | 105 | 34 | 71 | 8,894 | 12,038 |
| Cost-derived | 50% | LR | Net benefit | 105 | 99 | 37 | 62 | 9,010 | 11,818 |
| Cost-derived | 50% | RF | Raw score | 120 | 120 | 68 | 52 | 13,926 | 6,855 |
| Cost-derived | 50% | RF | Expected loss | 120 | 120 | 38 | 82 | 8,244 | 12,836 |
| Cost-derived | 50% | RF | Net benefit | 120 | 91 | 37 | 54 | 8,806 | 11,922 |
| Cost-derived | 100% | GB | Raw score | 204 | 204 | 90 | 114 | 9,715 | 11,895 |
| Cost-derived | 100% | GB | Expected loss | 204 | 204 | 48 | 156 | 8,635 | 13,395 |
| Cost-derived | 100% | GB | Net benefit | 204 | 126 | 54 | 72 | 7,562 | 13,433 |
| Cost-derived | 100% | LR | Raw score | 209 | 209 | 84 | 125 | 13,350 | 8,383 |
| Cost-derived | 100% | LR | Expected loss | 209 | 209 | 44 | 165 | 8,982 | 13,151 |
| Cost-derived | 100% | LR | Net benefit | 209 | 113 | 45 | 68 | 7,814 | 13,109 |
| Cost-derived | 100% | RF | Raw score | 238 | 238 | 99 | 139 | 10,416 | 11,530 |
| Cost-derived | 100% | RF | Expected loss | 238 | 238 | 46 | 192 | 8,158 | 14,317 |
| Cost-derived | 100% | RF | Net benefit | 238 | 152 | 44 | 108 | 8,503 | 12,917 |
| Searched cost | 25% | GB | Raw score | 51 | 51 | 42 | 9 | 15,998 | 4,180 |
| Searched cost | 25% | GB | Expected loss | 51 | 51 | 28 | 23 | 10,122 | 10,195 |
| Searched cost | 25% | GB | Net benefit | 51 | 51 | 30 | 21 | 10,051 | 10,246 |
| Searched cost | 25% | LR | Raw score | 53 | 53 | 39 | 14 | 17,743 | 2,490 |
| Searched cost | 25% | LR | Expected loss | 53 | 53 | 24 | 29 | 12,576 | 7,807 |
| Searched cost | 25% | LR | Net benefit | 53 | 53 | 24 | 29 | 12,576 | 7,807 |
| Searched cost | 25% | RF | Raw score | 61 | 61 | 52 | 9 | 14,330 | 5,873 |
| Searched cost | 25% | RF | Expected loss | 61 | 61 | 28 | 33 | 9,147 | 11,296 |
| Searched cost | 25% | RF | Net benefit | 61 | 61 | 29 | 32 | 9,126 | 11,307 |
| Searched cost | 50% | GB | Raw score | 102 | 102 | 60 | 42 | 14,123 | 6,512 |
| Searched cost | 50% | GB | Expected loss | 102 | 102 | 40 | 62 | 8,195 | 12,640 |
| Searched cost | 50% | GB | Net benefit | 102 | 85 | 41 | 44 | 7,968 | 12,645 |
| Searched cost | 50% | LR | Raw score | 106 | 106 | 59 | 47 | 17,168 | 3,527 |
| Searched cost | 50% | LR | Expected loss | 106 | 106 | 32 | 74 | 9,640 | 11,325 |
| Searched cost | 50% | LR | Net benefit | 106 | 94 | 34 | 60 | 9,696 | 11,099 |
| Searched cost | 50% | RF | Raw score | 121 | 121 | 75 | 46 | 11,460 | 9,263 |
| Searched cost | 50% | RF | Expected loss | 121 | 121 | 37 | 84 | 8,717 | 12,386 |
| Searched cost | 50% | RF | Net benefit | 121 | 98 | 38 | 60 | 8,365 | 12,441 |
| Searched cost | 100% | GB | Raw score | 204 | 204 | 87 | 117 | 9,754 | 11,886 |
| Searched cost | 100% | GB | Expected loss | 204 | 204 | 48 | 156 | 8,635 | 13,395 |
| Searched cost | 100% | GB | Net benefit | 204 | 121 | 53 | 68 | 7,518 | 13,425 |
| Searched cost | 100% | LR | Raw score | 211 | 211 | 82 | 129 | 14,640 | 7,138 |
| Searched cost | 100% | LR | Expected loss | 211 | 211 | 41 | 170 | 9,708 | 12,480 |
| Searched cost | 100% | LR | Net benefit | 211 | 106 | 42 | 64 | 8,121 | 12,744 |
| Searched cost | 100% | RF | Raw score | 241 | 241 | 94 | 147 | 10,514 | 11,519 |
| Searched cost | 100% | RF | Expected loss | 241 | 241 | 47 | 194 | 8,146 | 14,356 |
| Searched cost | 100% | RF | Net benefit | 241 | 167 | 44 | 123 | 8,690 | 12,917 |

: Table S7. Alert-budget results for both budget bases (cost-derived threshold, used in Table V of the report, and searched cost threshold): budget summed over the four windows, alerts used, flagged frauds and false alarms, cost and fraud value flagged.

| Model | Rule | 0–10 | 10–50 | 50–200 | 200–1,000 | ≥ 1,000 |
|:------|:------------------|--------------:|--------------:|--------------:|--------------:|------------:|
| LR | Default 0.5 | 20 / 38,731 | 1 / 36,869 | 0 / 26,213 | 1 / 10,710 | 1 / 1,268 |
| LR | F1-tuned | 36 / 38,731 | 5 / 36,869 | 1 / 26,213 | 4 / 10,710 | 5 / 1,268 |
| LR | Searched cost | 48 / 38,731 | 4 / 36,869 | 5 / 26,213 | 6 / 10,710 | 4 / 1,268 |
| LR | Value rule, raw | 0 / 38,731 | 1 / 36,869 | 3 / 26,213 | 21 / 10,710 | 46 / 1,268 |
| LR | Value rule | 0 / 38,731 | 1 / 36,869 | 2 / 26,213 | 28 / 10,710 | 43 / 1,268 |
| LR | Cost-derived | 48 / 38,731 | 6 / 36,869 | 6 / 26,213 | 5 / 10,710 | 4 / 1,268 |
| RF | Default 0.5 | 7 / 38,731 | 1 / 36,869 | 0 / 26,213 | 0 / 10,710 | 1 / 1,268 |
| RF | F1-tuned | 15 / 38,731 | 1 / 36,869 | 1 / 26,213 | 0 / 10,710 | 1 / 1,268 |
| RF | Searched cost | 46 / 38,731 | 3 / 36,869 | 3 / 26,213 | 13 / 10,710 | 8 / 1,268 |
| RF | Value rule, raw | 0 / 38,731 | 1 / 36,869 | 5 / 26,213 | 87 / 10,710 | 214 / 1,268 |
| RF | Value rule | 0 / 38,731 | 0 / 36,869 | 1 / 26,213 | 51 / 10,710 | 132 / 1,268 |
| RF | Cost-derived | 37 / 38,731 | 4 / 36,869 | 1 / 26,213 | 4 / 10,710 | 6 / 1,268 |
| GB | Default 0.5 | 11 / 38,731 | 1 / 36,869 | 1 / 26,213 | 0 / 10,710 | 1 / 1,268 |
| GB | F1-tuned | 12 / 38,731 | 1 / 36,869 | 1 / 26,213 | 1 / 10,710 | 1 / 1,268 |
| GB | Searched cost | 26 / 38,731 | 2 / 36,869 | 3 / 26,213 | 7 / 10,710 | 3 / 1,268 |
| GB | Value rule, raw | 0 / 38,731 | 1 / 36,869 | 2 / 26,213 | 5 / 10,710 | 8 / 1,268 |
| GB | Value rule | 0 / 38,731 | 1 / 36,869 | 2 / 26,213 | 34 / 10,710 | 36 / 1,268 |
| GB | Cost-derived | 26 / 38,731 | 2 / 36,869 | 2 / 26,213 | 7 / 10,710 | 2 / 1,268 |

: Table S8. False alarms / legitimate transactions by amount band (EUR), pooled test windows. Each band includes its lower and excludes its upper bound (e.g. 200–1,000 means 200 ≤ A < 1,000; ≥ 1,000 means A ≥ 1,000).

| Model | Rule | 0–10 | 10–50 | 50–200 | 200–1,000 | ≥ 1,000 |
|:------|:------------------|--------------:|--------------:|--------------:|--------------:|------------:|
| LR | Default 0.5 | 44 / 70 | 4 / 15 | 11 / 21 | 8 / 22 | 1 / 4 |
| LR | F1-tuned | 56 / 70 | 6 / 15 | 18 / 21 | 14 / 22 | 2 / 4 |
| LR | Searched cost | 51 / 70 | 6 / 15 | 15 / 21 | 11 / 22 | 1 / 4 |
| LR | Value rule, raw | 4 / 70 | 6 / 15 | 17 / 21 | 15 / 22 | 2 / 4 |
| LR | Value rule | 5 / 70 | 6 / 15 | 17 / 21 | 16 / 22 | 2 / 4 |
| LR | Cost-derived | 57 / 70 | 7 / 15 | 18 / 21 | 14 / 22 | 2 / 4 |
| RF | Default 0.5 | 49 / 70 | 8 / 15 | 19 / 21 | 10 / 22 | 2 / 4 |
| RF | F1-tuned | 53 / 70 | 9 / 15 | 19 / 21 | 13 / 22 | 2 / 4 |
| RF | Searched cost | 56 / 70 | 9 / 15 | 19 / 21 | 16 / 22 | 2 / 4 |
| RF | Value rule, raw | 5 / 70 | 9 / 15 | 19 / 21 | 18 / 22 | 2 / 4 |
| RF | Value rule | 5 / 70 | 8 / 15 | 19 / 21 | 16 / 22 | 2 / 4 |
| RF | Cost-derived | 57 / 70 | 9 / 15 | 19 / 21 | 16 / 22 | 2 / 4 |
| GB | Default 0.5 | 53 / 70 | 9 / 15 | 19 / 21 | 14 / 22 | 2 / 4 |
| GB | F1-tuned | 53 / 70 | 9 / 15 | 19 / 21 | 14 / 22 | 2 / 4 |
| GB | Searched cost | 55 / 70 | 10 / 15 | 19 / 21 | 14 / 22 | 2 / 4 |
| GB | Value rule, raw | 7 / 70 | 9 / 15 | 19 / 21 | 15 / 22 | 2 / 4 |
| GB | Value rule | 7 / 70 | 10 / 15 | 19 / 21 | 16 / 22 | 2 / 4 |
| GB | Cost-derived | 55 / 70 | 10 / 15 | 19 / 21 | 15 / 22 | 2 / 4 |

: Table S9. Flagged frauds / frauds by amount band (EUR), pooled test windows; bands as in Table S8.

| Model | Comparison A − B | A − B | Row bootstrap | Block 10 min | Block 30 min | p | Holm p |
|:--------|:---------------------|-------:|--------------:|--------------:|--------------:|-------:|-------:|
| LR | Searched cost − Default | −1,482 | \[−4,112; +184\] | \[−4,083; +130\] | \[−3,413; +37\] | 0.184 | 1.000 |
| LR | Searched cost − F1-tuned | +3,260 | \[+881; +6,726\] | \[+980; +6,450\] | \[+1,140; +5,747\] | 0.000 | 0.009 |
| LR | Value rule − Searched cost | −3,880 | \[−7,544; −1,044\] | \[−7,229; −1,217\] | \[−6,620; −1,380\] | 0.004 | 0.076 |
| LR | Value rule − Value rule (raw) | −618 | \[−2,297; +375\] | \[−2,227; +393\] | \[−2,160; +400\] | 0.677 | 1.000 |
| LR | Cost-derived − Default | −4,485 | \[−8,708; −1,107\] | \[−8,473; −1,482\] | \[−7,789; −1,770\] | 0.005 | 0.076 |
| LR | Cost-derived − Searched cost | −3,002 | \[−6,271; −614\] | \[−6,195; −669\] | \[−5,473; −897\] | 0.007 | 0.107 |
| LR | Cost-derived − F1-tuned | +258 | \[−53; +660\] | \[−51; +659\] | \[−55; +626\] | 0.154 | 1.000 |
| RF | Searched cost − Default | −2,282 | \[−5,363; +213\] | \[−5,423; +169\] | \[−5,451; +42\] | 0.150 | 1.000 |
| RF | Searched cost − F1-tuned | −788 | \[−2,972; +681\] | \[−2,840; +640\] | \[−2,787; +576\] | 0.671 | 1.000 |
| RF | Value rule − Searched cost | +1,344 | \[+977; +1,712\] | \[+984; +1,730\] | \[+961; +1,734\] | 0.000 | 0.001 |
| RF | Value rule − Value rule (raw) | −76 | \[−1,650; +2,146\] | \[−1,665; +2,129\] | \[−1,678; +1,907\] | 0.806 | 1.000 |
| RF | Cost-derived − Default | −2,543 | \[−5,606; −60\] | \[−5,601; −75\] | \[−5,711; −186\] | 0.077 | 0.996 |
| RF | Cost-derived − Searched cost | −261 | \[−461; −61\] | \[−448; −72\] | \[−424; −86\] | 0.009 | 0.129 |
| RF | Cost-derived − F1-tuned | −1,049 | \[−3,290; +430\] | \[−3,081; +404\] | \[−3,080; +354\] | 0.328 | 1.000 |
| GB | Searched cost − Default | +297 | \[+148; +438\] | \[+137; +460\] | \[+138; +456\] | 0.000 | 0.001 |
| GB | Searched cost − F1-tuned | +269 | \[+123; +411\] | \[+112; +432\] | \[+119; +423\] | 0.000 | 0.003 |
| GB | Value rule − Searched cost | −623 | \[−2,305; +444\] | \[−2,343; +458\] | \[−2,201; +456\] | 0.499 | 1.000 |
| GB | Value rule − Value rule (raw) | +43 | \[−1,370; +813\] | \[−1,383; +825\] | \[−1,308; +813\] | 1.000 | 1.000 |
| GB | Cost-derived − Default | −50 | \[−806; +382\] | \[−781; +385\] | \[−743; +373\] | 1.000 | 1.000 |
| GB | Cost-derived − Searched cost | −347 | \[−1,029; +25\] | \[−1,016; +12\] | \[−1,004; +12\] | 0.340 | 1.000 |
| GB | Cost-derived − F1-tuned | −79 | \[−785; +349\] | \[−815; +358\] | \[−773; +356\] | 1.000 | 1.000 |

: Table S10. Exploratory inference sensitivity (added after the main study) for the 21 paired comparisons of Table S3: 95% row bootstrap (as in Table S3), 95% circular moving-block bootstrap within test windows with blocks of 10 and 30 minutes, p: two-sided sign-flip permutation p-value (20,000 permutations); Holm p: Holm-adjusted p-value over all 21 comparisons.

| Model | Rule | Cost (EUR) | vs value rule | Frauds < 10 | Legit. ≥ 1,000 | Alerts |
|:------|:------|------:|------:|------:|------:|------:|
| LR | Value rule | 7,807 | — | 5 | 43 | 120 |
| LR | Cost-derived | 8,684 | — | 57 | 4 | 167 |
| LR | Hybrid | 8,493 | +686 | 57 | 43 | 231 |
| RF | Value rule | 9,425 | — | 5 | 132 | 234 |
| RF | Cost-derived | 7,820 | — | 57 | 6 | 155 |
| RF | Hybrid | 9,982 | +557 | 57 | 132 | 328 |
| GB | Value rule | 7,574 | — | 7 | 36 | 127 |
| GB | Cost-derived | 7,850 | — | 55 | 2 | 140 |
| GB | Hybrid | 7,981 | +406 | 55 | 36 | 202 |

: Table S11. Exploratory hybrid rule (flag if either the transaction-value rule or the cost-derived threshold flags; nothing tuned), reference costs, pooled test windows. "vs value rule": additional estimated cost of the hybrid. Frauds < 10: flagged frauds below EUR 10; Legit. ≥ 1,000: flagged legitimate transactions of at least EUR 1,000.
