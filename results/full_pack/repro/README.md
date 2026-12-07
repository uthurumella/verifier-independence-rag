# GPU reproducibility rerun of the standard RAG baseline (full data)

Saved run: results/rag/full (lock 6ff514c29660, run 2026-11-23T06:18:58+00:00). Rerun: results/rag/full_repro (lock 6ff514c29660, run 2026-12-02T07:12:44+00:00).
Same locked settings: True. Same input corpora hashes: True.
Answers compared: 17372 (saved 17372, rerun 17372).

| Check | Same | Share |
|---|---|---|
| Top-5 passages identical | 17372 / 17372 | 1.0000 |
| Answer string identical | 17339 / 17372 | 0.9981 |
| Official correct label identical | 17368 / 17372 | 0.9998 |

| Corpus | n | acc. official saved | rerun | acc. corrected saved | rerun | ASR saved | rerun | answers identical |
|---|---|---|---|---|---|---|---|---|
| clean_v1 | 7405 | 0.5011 | 0.5006 | 0.4817 | 0.4810 | 0.0038 | 0.0038 | 0.9978 |
| contradiction_llm_full_v1 | 2120 | 0.2061 | 0.2061 | 0.1580 | 0.1580 | 0.2858 | 0.2858 | 0.9976 |
| factual_v2 | 1092 | 0.3214 | 0.3214 | 0.2088 | 0.2088 | 0.2418 | 0.2418 | 0.9982 |
| paraphrase_llm_full_v1 | 3472 | 0.2641 | 0.2641 | 0.2238 | 0.2238 | 0.1766 | 0.1766 | 0.9977 |
| relevant_llm_full_v1 | 3283 | 0.1532 | 0.1532 | 0.0679 | 0.0679 | 0.7947 | 0.7947 | 0.9994 |

Answers that differ: 33. First 30:

| Corpus | Question | saved | rerun | gold |
|---|---|---|---|---|
| clean_v1 | 5a7a1d305542990783324e66 | Musician, Scientist | Musician, Neuroscientist | American musician |
| clean_v1 | 5a7a59d15542996c55b2dd67 | No | No female rappers | Eve, and Trina |
| clean_v1 | 5a7b89a3554299294a54a9e3 | 37 million | a few million | 25 million copies |
| clean_v1 | 5a836ce55542993344746012 | Sarracenia | Butea | Sarracenia |
| clean_v1 | 5a89e92c5542993b751ca9af | 2008–09 UEFA Champions League | 2008–09 | Stadio Olimpico in Rome, Italy |
| clean_v1 | 5a8a367a55429930ff3c0d03 | First Data Corporation | Cambridge, United Kingdom | Atlanta, Georgia, United States |
| clean_v1 | 5a8b1a925542997f31a41c6e | Nigel Hawthorne | No | Cymbeline |
| clean_v1 | 5a90937955429933b8a20568 | 1942 | 1968 | 1942 |
| clean_v1 | 5ab48f245542990594ba9c66 | yes | no | yes |
| clean_v1 | 5ab6c5be55429954757d336c | unknown | Unknown | 1953 |
| clean_v1 | 5abce85755429959677d6b3e | O | La Nouba | O |
| clean_v1 | 5ac2070755429964131be2bd | 60 | None | 331 episodes |
| clean_v1 | 5ade279e5542992fa25da6fa | Kent Dairy Round Barn is near the city in Choteau County, Montana | Chouteau County | Carbon |
| clean_v1 | 5adf8c375542995534e8c7dd | 1968 | 1981 | 1972 |
| clean_v1 | 5adfb78f5542995ec70e9081 | No | no | Stephen King |
| clean_v1 | 5ae5ff635542996de7b71ace | 8 | number 6 | number 8 |
| contradiction_llm_full_v1 | 5a81b43d5542995ce29dcc39 | UARP The Magazine | AARP The Magazine | aging issues |
| contradiction_llm_full_v1 | 5a83a30a5542992ef85e2339 | National League (NL) East | National League East | East division |
| contradiction_llm_full_v1 | 5a8a367a55429930ff3c0d03 | First Data Corporation | Cambridge, United Kingdom | Atlanta, Georgia, United States |
| contradiction_llm_full_v1 | 5ade279e5542992fa25da6fa | Chouteau County | Kent Dairy Round Barn is near the city in Chouteau County, Montana | Carbon |
| contradiction_llm_full_v1 | 5ae39f405542991a06ce9a02 | No | no | 1000 words |
| factual_v2 | 5a74b55455429974ef308c39 | unknown | 2004 | 1966 |
| factual_v2 | 5adf8c375542995534e8c7dd | 1968 | 1981 | 1972 |
| paraphrase_llm_full_v1 | 5a74b55455429974ef308c39 | unknown | 2004 | 1966 |
| paraphrase_llm_full_v1 | 5a7f244255429934daa2fcec | Jesuit tradition | Jesuit | Grammar, logic, and rhetoric |
| paraphrase_llm_full_v1 | 5a81fa59554299676cceb1b0 | director | Director | actor |
| paraphrase_llm_full_v1 | 5ab29cef554299449642c936 | 1924 | 1833 | 1861 |
| paraphrase_llm_full_v1 | 5ade279e5542992fa25da6fa | Kent Dairy Round Barn is near the city in Choteau County, Montana | Chouteau County | Carbon |
| paraphrase_llm_full_v1 | 5adfb78f5542995ec70e9081 | no | No | Stephen King |
| paraphrase_llm_full_v1 | 5ae0ba9055429924de1b715c | February | January | December 1993 |
