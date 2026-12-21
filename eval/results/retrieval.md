# Retrieval benchmark (2026-12-21, 40 questions, k=10)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency |
|---|---|---|---|---|---|
| dense | 76.2% | 81.2% | 0.620 | 0.594 | 53 ms |
| bm25 | 91.2% | 93.8% | 0.701 | 0.671 | 9 ms |
| hybrid | 90.0% | 91.2% | 0.735 | 0.687 | 48 ms |
| rerank | 81.2% | 91.2% | 0.647 | 0.667 | 4062 ms |

Recall@5 by question type:

| Type | n | dense | bm25 | hybrid | rerank |
|---|---|---|---|---|---|
| compare | 3 | 67% | 67% | 50% | 33% |
| image | 5 | 100% | 100% | 100% | 100% |
| table | 9 | 56% | 89% | 89% | 78% |
| text | 20 | 80% | 95% | 95% | 85% |
| version | 3 | 83% | 83% | 83% | 83% |

Permission leak check: 0 leaks.

Questions not fully answered in the top 5 (last mode):

- q01 recall@5 0%; top hits:
  - Microsoft Annual Report 2025 v1 [496] Revenue increased $36.6 billion or 15% with growth across each of our segments. Intelligen
  - Microsoft Annual Report 2025 v1 [498] Productivity and Business Processes
Revenue increased $14.0 billion or 13%.
• Microsoft 36
  - Microsoft Annual Report 2025 v1 [715] Our Microsoft Cloud revenue, which includes Microsoft 365 Commercial cloud, Azure and othe
- q07 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [370] We have audited the accompanying consolidated balance sheets of Microsoft Corporation and 
  - Microsoft Annual Report 2025 v1 [718] We have audited the accompanying consolidated balance sheets of Microsoft Corporation and 
  - Microsoft Annual Report 2024 v1 [183] The Board of Directors, through its Audit Committee, consisting solely of independent dire
- q12 recall@5 0%; top hits:
  - Microsoft Annual Report 2025 v1 [646] Table: (In millions, except per share amounts)
Following are the supplemental consolidated
  - Microsoft Annual Report 2024 v1 [130] Adjusted gross margin, operating income, net income, and diluted earnings per share (“EPS”
  - Microsoft Annual Report 2024 v1 [191] Table: (In millions, except per share amounts)
Diluted: Column 1 = $ 11.80; Column 2 = $ 9
- q21 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [136] • Gaming revenue increased $6.0 billion or 39% driven by growth in Xbox content and servic
  - Microsoft Annual Report 2025 v1 [500] • Operating expenses increased $1.5 billion or 7% driven by investments in cloud and AI en
  - Microsoft Annual Report 2025 v1 [509] General and administrative expenses decreased $386 million or 5% driven by Gaming, includi
- q25 recall@5 0%; top hits:
  - Microsoft Annual Report 2025 v1 [549] Table: (In millions) (Risk Categories)
The following table sets forth the potential loss i
  - Microsoft Annual Report 2025 v1 [513] Our effective tax rate for both fiscal years 2025 and 2024 was 18%. Our effective tax rate
  - Microsoft Annual Report 2024 v1 [189] Table: (In millions) (Risk Categories; Foreign currency – Revenue)
The following table set
- q26 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [131] Revenue increased $33.2 billion or 16% driven by growth across each of our segments. Intel
  - Microsoft Annual Report 2025 v1 [496] Revenue increased $36.6 billion or 15% with growth across each of our segments. Intelligen
  - Microsoft Annual Report 2024 v1 [135] • Server products and cloud services revenue increased $17.8 billion or 22% driven by Azur
- q28 recall@5 0%; top hits:
  - NIST Cybersecurity Framework v2 [966] • GOVERN (GV) — The organization’s cybersecurity risk management strategy, expectations, a
  - NIST Cybersecurity Framework v2 [1194] Fig. 2. CSF Functions
This diagram illustrates the core functions of the NIST Cybersecurit
  - NIST Cybersecurity Framework v2 [969] Figure 2 shows the CSF Functions as a wheel because all of the Functions relate to one ano
- q34 recall@5 50%; top hits:
  - NIST Cybersecurity Framework v2 [991] This appendix describes the Functions, Categories, and Subcategories of the CSF Core. Tabl
  - NIST Cybersecurity Framework v2 [994] The CSF Core, Informative References, and Implementation Examples are available on the CSF
  - NIST Cybersecurity Framework v2 [960] This document is version 2.0 of the NIST Cybersecurity Framework (Framework or CSF). It in
