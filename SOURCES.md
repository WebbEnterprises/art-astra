# ART Astra v2 source and dependencies

This repository contains the standalone CPU experiments and their recorded evidence. No license has been specified for the new Astra code or original lesson material. The bundled upstream components retain their own licenses and notices.

## Included components

| Component | Origin and scope |
|---|---|
| Dot V2 numerical baseline | Seven Python modules in `art-duet/art_server/dot_art_trainer_v2/` come from the [public ART Dot R4.2 release](https://github.com/WebbEnterprises/art-dot/tree/dac8db45e09e07aa36bc5d86728315a67fcc4986/art_server/dot_art_trainer_v2). They retain the release’s original modification notices. The seven hashes match the corresponding public preview entries in `dot-notices/UPSTREAM.json`. |
| Dot attribution | Apache License 2.0. Keep `dot-notices/LICENSE`, `dot-notices/NOTICE`, `dot-notices/UPSTREAM.md`, `dot-notices/UPSTREAM.json` and `dot-notices/third_party/duet/` together. These notices cover the inherited Duet V9 lineage and include upstream history for components outside this subset. |
| Shared learner and Duet V11 helpers | The remaining Python modules under `art-duet/art_server/` match [public ART Duet revision 4ffcab0](https://github.com/WebbEnterprises/art-duet/tree/4ffcab0d5ab4e42074ddbe00488f9184577547ec). Keep `art-duet/LICENSE` and `art-duet/NOTICE` with the Apache-2.0 material. |
| Public example loader | `bench.py` loads the model and bundled examples, scores responses, checks retention and saves local JSON records. |

**Modified public data files.** The Duet `assets/everyday.json` fixture is reduced to the first 42 public examples. The Duet V11 `chapters/01-anatomy-quinn.json` fixture keeps four concepts with ten practice wordings each, their names, accepted forms and rivals. These reductions preserve the original experiment indices. The matching terms and wording checks are development examples. Previously examined questions do not qualify as fresh exam evidence. The prior-output controls in `examples/retention-preview.json` measure behavioral changes and do not provide factual answer keys.

## Separate downloads and scope

- The local reference parent is [Qwen/Qwen3.5-0.8B at revision 2fc0636](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). See `model-lock.json` for the complete revision and checksums. Obtain the model under its own terms. The package omits weights, tokenizer files, adapters and checkpoints.
- `requirements.txt` lists Python packages for the CPU environment. Install CPU PyTorch separately as directed in the setup instructions. The reference Linux environment used Python 3.12.16 and PyTorch 2.16.0+cpu. `linux-cpu-constraints.txt` records the installed package versions. Each package retains its own license. These pins do not guarantee matching wheels on every platform.
- The local comparison uses the public Dot numerical modules with the shared Duet learner. The vendored subset excludes the native geometry workflow, provider agents and transaction service. Keep those modes disabled. Run the documented commands from the project root in an isolated Python environment.
