# Freeze record

Written before `ontoxai/shared_rules.py` existed. The benchmark and the provisional
reference labels were authored first so that the shared rule set could not be tuned
to them. Any later change to these files must be recorded below with a reason.

| File | SHA-256 | Frozen |
|---|---|---|
| data/benchmark.json | 15697e29028235e4e2b8f7b72267ea6a56d7614afecea264928c7322f256fbf8 | 2026-12-28T18:01:33Z |
| data/reference_labels.json | 75d77f5fc4a084d02ab973f92bcd1a66f198663b64585639803c3ecf33b004e1 | 2026-12-28T18:01:33Z |
| data/algorithms.json | 42a73a02b544d6815486f0b430ac55752a75d492c72d18076b4d5dc28d818566 | 2026-12-28T18:01:33Z |
| ontoxai/shared_rules.py | 71463330159a4a046dcce2d025dbf70d06e3334d1ca5da563b875c0b5706b620 | 2026-12-28T18:09:46Z |

## Change log

- shared_rules.py frozen after the data files and before any experiment run.
- The 'original' (Approach 1) ontology was removed from the experimental conditions at the user's instruction: only three ontologies (MHv4 manual, Approach 2 LLM, Approach 3 hybrid). Data files unchanged.

## Final-recommendation rule (added 2026-12-28)

| file | sha256 |
|---|---|
| ontoxai/final.py | 23f251a515c9e7ce1a659cc62b37ebae682e912679387d107396ab86f754938e |

Honest chronology: the combination rule was designed after the factorial results were known, and
evaluated once (results/final.json) before this hash was recorded. It has no fitted parameters.
Every later analysis uses this frozen version. tests/test_core.py checks the hash.
- 2026-12-28: every citation that shared_rules.py marks "(verify)" was checked against publisher or library records (Talbi 2009, Rothlauf 2006, Deb 2001, Coello Coello 2002, Mezura-Montes & Coello Coello 2011, Jin & Branke 2005, Glover & Laguna 1997, Blum et al. 2011, Eiben et al. 1999). All details match. shared_rules.py itself is left unchanged to keep its hash; the "(verify)" marker is dropped only when the rule table is rendered for the paper.
- 2026-12-28, release clean-up (two frozen files, no logic change):
  - `shared_rules.py`: the "(verify)" suffixes were removed from the citation strings and from
    the module docstring, the citations having been checked (entry above). Hash before:
    `b5c04d38f9caae463dc1fcbadfe063a7730a6813e68a885695ffa3c1ee02649c`. A field-by-field
    comparison of all 23 rules (2 gates, 21 scoring rules), old against new, shows them
    identical except for the `source` string.
  - `final.py`: the natural-language parser helper moved from `llm_baseline.py` to `llm.py`
    (one import line), two unused imports were dropped and the module docstring was reworded.
    `combine()` and the confidence rule are unchanged. Hash before:
    `abd82dc3b6e924c9663aa9332113355bd04af096e85d1cb2a8e9c8f676db015f`.
