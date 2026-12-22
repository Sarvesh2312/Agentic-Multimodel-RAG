# Retrieval benchmark (2026-12-21, 121 questions, k=10)

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 latency |
|---|---|---|---|---|---|
| dense | 72.3% | 76.9% | 0.509 | 0.522 | 58 ms |
| bm25 | 83.9% | 86.4% | 0.646 | 0.655 | 20 ms |
| hybrid | 81.8% | 87.2% | 0.635 | 0.644 | 49 ms |
| rerank | 79.8% | 85.5% | 0.614 | 0.639 | 3753 ms |

Recall@5 by question type:

| Type | n | dense | bm25 | hybrid | rerank |
|---|---|---|---|---|---|
| calculation | 11 | 45% | 64% | 45% | 36% |
| comparison | 11 | 45% | 64% | 50% | 45% |
| image | 15 | 93% | 100% | 100% | 100% |
| table | 26 | 73% | 77% | 85% | 77% |
| text | 45 | 87% | 98% | 98% | 93% |
| version | 13 | 42% | 65% | 58% | 81% |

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
- a04 recall@5 0%; top hits:
  - Microsoft Annual Report 2025 v1 [496] Revenue increased $36.6 billion or 15% with growth across each of our segments. Intelligen
  - Microsoft Annual Report 2024 v1 [134] Productivity and Business Processes
Revenue increased $8.5 billion or 12%.
• Office Commer
  - Microsoft Annual Report 2025 v1 [498] Productivity and Business Processes
Revenue increased $14.0 billion or 13%.
• Microsoft 36
- a05 recall@5 0%; top hits:
  - Microsoft Annual Report 2025 v1 [503] Research and development expenses increased $3.0 billion or 10% driven by investments in c
  - Microsoft Annual Report 2024 v1 [139] Research and development expenses increased $2.3 billion or 9% driven by Gaming, with 7 po
  - Microsoft Annual Report 2025 v1 [502] Research and development expenses include payroll, employee benefits, stock-based compensa
- a06 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [132] Operating income increased $20.9 billion or 24% driven by growth across each of our segmen
  - Microsoft Annual Report 2025 v1 [520] Cash from operations increased $17.6 billion to $136.2 billion for fiscal year 2025, prima
  - Microsoft Annual Report 2024 v1 [291] Table: (In millions, except per share amounts)
Following are the supplemental consolidated
- n09 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [322] Income taxes paid, net of refunds, were $23.4 billion, $23.1 billion, and $16.0 billion in
  - Microsoft Annual Report 2024 v1 [132] Operating income increased $20.9 billion or 24% driven by growth across each of our segmen
  - Microsoft Annual Report 2024 v1 [316] In the first quarter of fiscal year 2022, we transferred certain intangible properties fro
- n21 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [306] As of June 30, 2024, we had $6.7 billion of commercial paper issued and outstanding, with 
  - Microsoft Annual Report 2025 v1 [658] As of June 30, 2025, we had no commercial paper issued or outstanding. As of June 30, 2024
  - Microsoft Annual Report 2024 v1 [310] (a) Includes $3.6 billion of debt at face value related to the Activision Blizzard acquisi
- n24 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [132] Operating income increased $20.9 billion or 24% driven by growth across each of our segmen
  - Microsoft Annual Report 2025 v1 [520] Cash from operations increased $17.6 billion to $136.2 billion for fiscal year 2025, prima
  - Microsoft Annual Report 2025 v1 [509] General and administrative expenses decreased $386 million or 5% driven by Gaming, includi
- n25 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [316] In the first quarter of fiscal year 2022, we transferred certain intangible properties fro
  - Microsoft Annual Report 2024 v1 [149] Our effective tax rate for fiscal years 2024 and 2023 was 18% and 19%, respectively. The d
  - Microsoft Financial Statements FY25 v1 [816] Table: Segment History (Segment Revenue and Operating Income; (In millions); Revenue)
Tota
- c01 recall@5 0%; top hits:
  - Microsoft Annual Report 2025 v1 [512] Interest and dividends income decreased primarily due to lower portfolio balances. Interes
  - Microsoft Annual Report 2025 v1 [497] Table: Fiscal Year 2025 Compared with Fiscal Year 2024
(In millions, except percentages): 
  - Microsoft Annual Report 2024 v1 [132] Operating income increased $20.9 billion or 24% driven by growth across each of our segmen
- c04 recall@5 0%; top hits:
  - NIST Cybersecurity Framework v2 [991] This appendix describes the Functions, Categories, and Subcategories of the CSF Core. Tabl
  - NIST Cybersecurity Framework v2 [960] This document is version 2.0 of the NIST Cybersecurity Framework (Framework or CSF). It in
  - NIST Cybersecurity Framework v2 [1194] Fig. 2. CSF Functions
This diagram illustrates the core functions of the NIST Cybersecurit
- c07 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [139] Research and development expenses increased $2.3 billion or 9% driven by Gaming, with 7 po
  - Microsoft Annual Report 2025 v1 [503] Research and development expenses increased $3.0 billion or 10% driven by investments in c
  - Microsoft Annual Report 2024 v1 [226] Research and development expenses include payroll, employee benefits, stock-based compensa
- c08 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [136] • Gaming revenue increased $6.0 billion or 39% driven by growth in Xbox content and servic
  - Microsoft Annual Report 2024 v1 [131] Revenue increased $33.2 billion or 16% driven by growth across each of our segments. Intel
  - Microsoft Annual Report 2025 v1 [500] • Operating expenses increased $1.5 billion or 7% driven by investments in cloud and AI en
- c09 recall@5 0%; top hits:
  - Microsoft Annual Report 2025 v1 [496] Revenue increased $36.6 billion or 15% with growth across each of our segments. Intelligen
  - Microsoft Annual Report 2025 v1 [483] Our revenue fluctuates quarterly and is generally higher in the fourth quarter of our fisc
  - Microsoft Annual Report 2024 v1 [116] Our revenue fluctuates quarterly and is generally higher in the fourth quarter of our fisc
- k01 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [131] Revenue increased $33.2 billion or 16% driven by growth across each of our segments. Intel
  - Microsoft Annual Report 2025 v1 [496] Revenue increased $36.6 billion or 15% with growth across each of our segments. Intelligen
  - Microsoft Annual Report 2025 v1 [499] • Gross margin increased $11.2 billion or 13% driven by growth in Microsoft 365 Commercial
- k02 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [132] Operating income increased $20.9 billion or 24% driven by growth across each of our segmen
  - Microsoft Annual Report 2025 v1 [496] Revenue increased $36.6 billion or 15% with growth across each of our segments. Intelligen
  - Microsoft Annual Report 2024 v1 [134] Productivity and Business Processes
Revenue increased $8.5 billion or 12%.
• Office Commer
- k06 recall@5 0%; top hits:
  - Microsoft Annual Report 2025 v1 [496] Revenue increased $36.6 billion or 15% with growth across each of our segments. Intelligen
  - Microsoft Annual Report 2025 v1 [715] Our Microsoft Cloud revenue, which includes Microsoft 365 Commercial cloud, Azure and othe
  - Microsoft Annual Report 2024 v1 [131] Revenue increased $33.2 billion or 16% driven by growth across each of our segments. Intel
- k08 recall@5 0%; top hits:
  - Microsoft Annual Report 2024 v1 [136] • Gaming revenue increased $6.0 billion or 39% driven by growth in Xbox content and servic
  - Microsoft Annual Report 2025 v1 [509] General and administrative expenses decreased $386 million or 5% driven by Gaming, includi
  - Microsoft Annual Report 2024 v1 [131] Revenue increased $33.2 billion or 16% driven by growth across each of our segments. Intel
- v02 recall@5 0%; top hits:
  - NIST Cybersecurity Framework v2 [966] • GOVERN (GV) — The organization’s cybersecurity risk management strategy, expectations, a
  - NIST Cybersecurity Framework v2 [994] The CSF Core, Informative References, and Implementation Examples are available on the CSF
  - NIST Cybersecurity Framework v2 [1194] Fig. 2. CSF Functions
This diagram illustrates the core functions of the NIST Cybersecurit
