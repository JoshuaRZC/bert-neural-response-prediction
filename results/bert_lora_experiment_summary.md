# BERT LoRA Experiment Summary

This file is a compact record of the BERT LoRA experiments in Lab 3.2.
It keeps a few subject-specific metrics for each experiment instead of averaging across the two subjects.

- `MLM loss`: fine-tuned held-out MLM loss
- `S2 mean CC`, `S3 mean CC`: mean voxel correlations for subject 2 and subject 3
- `S2 top 1% CC`, `S3 top 1% CC`: top-1% voxel correlations for subject 2 and subject 3
- `S2 top 5% CC`, `S3 top 5% CC`: top-5% voxel correlations for subject 2 and subject 3

## Baseline

| Setting | Value |
| --- | --- |
| `base_model_name` | `bert-base-uncased` |
| `r` | `8` |
| `lora_alpha` | `16` |
| `lora_dropout` | `0.1` |
| `target_modules` | `query, value` |
| `learning_rate` | `2e-4` |
| `epochs` | `3` |
| `stride` | `256` |
| `weight_decay` | `0.01` |
| `seed` | `214` |

## Stage 1: Rank

| Experiment | Main change | MLM loss | S2 mean CC | S3 mean CC | S2 top 1% CC | S3 top 1% CC | S2 top 5% CC | S3 top 5% CC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp001` | baseline `r=8, alpha=16` | `2.5243` | `0.06986` | `0.07494` | `0.28017` | `0.29901` | `0.20566` | `0.21703` |
| `exp002` | `r=4, alpha=8` | `2.5565` | `0.06982` | `0.07481` | `0.27968` | `0.29812` | `0.20485` | `0.21623` |
| `exp003` | `r=16, alpha=32` | `2.4778` | `0.06948` | `0.07441` | `0.28021` | `0.29875` | `0.20535` | `0.21669` |

Current conclusion: after rerunning Stage 1 with the bug fix, `exp001 (r=8)` is now the strongest and most balanced rank setting overall. The gap is still small, but `r=8` is the clearest Stage 1 winner, while `r=16` remains weaker overall.

## Stage 2: Alpha and Learning Rate (Fix `r=8`)

| Experiment | Main change | MLM loss | S2 mean CC | S3 mean CC | S2 top 1% CC | S3 top 1% CC | S2 top 5% CC | S3 top 5% CC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp004` | smaller alpha (`8`) | `2.5590` | `0.06983` | `0.07488` | `0.27962` | `0.29843` | `0.20527` | `0.21655` |
| `exp005` | larger alpha (`32`) | `2.4852` | `0.06974` | `0.07480` | `0.28121` | `0.29965` | `0.20604` | `0.21751` |
| `exp006` | smaller lr (`1e-4`) | `2.5735` | `0.06958` | `0.07462` | `0.27838` | `0.29720` | `0.20429` | `0.21554` |
| `exp007` | larger lr (`5e-4`) | `2.4414` | `0.07004` | `0.07498` | `0.28293` | `0.30126` | `0.20739` | `0.21853` |

Current conclusion: after rerunning the `r=8` branch with the bug fix, `exp007` is still the strongest setting. It has the best MLM loss and the strongest subject-specific mean, top-1%, and top-5% CC values among `exp004-007`.

## Stage 3: Epochs, Structure, and Stride (Fix `exp007` Setting)

| Experiment | Main change | MLM loss | S2 mean CC | S3 mean CC | S2 top 1% CC | S3 top 1% CC | S2 top 5% CC | S3 top 5% CC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp008` | fewer epochs (`2`) | `2.4687` | `0.07024` | `0.07489` | `0.28271` | `0.30076` | `0.20733` | `0.21820` |
| `exp009` | more epochs (`5`) | `2.4174` | `0.07094` | `0.07547` | `0.28434` | `0.30245` | `0.20870` | `0.21959` |
| `exp010` | add `key` | `2.4269` | `0.07036` | `0.07467` | `0.28299` | `0.30061` | `0.20799` | `0.21859` |
| `exp011` | more overlap (`stride=128`) | `2.3829` | `0.07001` | `0.07437` | `0.28430` | `0.30204` | `0.20838` | `0.21798` |
| `exp012` | less overlap (`stride=384`) | `2.4692` | `0.07055` | `0.07768` | `0.28324` | `0.30275` | `0.20841` | `0.22186` |

Current conclusion: after rerunning Stage 3 with the bug fix, `exp012` is the strongest and most balanced setting overall. `exp009` is the main runner-up and looks strongest on subject 2, but `exp012` is better on subject 3 and gives the clearest top-5% improvement, so stride remains the most promising direction.

## Stage 4: Stride and Epoch Refinement (Fix `r=8`, `alpha=16`, `lr=5e-4`, `query,value`)

| Experiment | Main change | MLM loss | S2 mean CC | S3 mean CC | S2 top 1% CC | S3 top 1% CC | S2 top 5% CC | S3 top 5% CC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp013` | `stride=320, epochs=3` | `2.4642` | `0.06916` | `0.07417` | `0.28257` | `0.30088` | `0.20801` | `0.21946` |
| `exp014` | `stride=320, epochs=4` | `2.4320` | `0.06956` | `0.07428` | `0.28367` | `0.30105` | `0.20900` | `0.21983` |
| `exp015` | `stride=320, epochs=5` | `2.4060` | `0.06944` | `0.07412` | `0.28350` | `0.30075` | `0.20893` | `0.21940` |
| `exp016` | `stride=384, epochs=4` | `2.4583` | `0.07071` | `0.07784` | `0.28397` | `0.30370` | `0.20893` | `0.22263` |
| `exp017` | `stride=384, epochs=5` | `2.4348` | `0.07127` | `0.07847` | `0.28498` | `0.30462` | `0.20982` | `0.22342` |
| `exp018` | `stride=448, epochs=3` | `2.5131` | `0.07335` | `0.07981` | `0.28529` | `0.30433` | `0.21086` | `0.22347` |
| `exp019` | `stride=448, epochs=4` | `2.4710` | `0.07386` | `0.08035` | `0.28634` | `0.30452` | `0.21164` | `0.22399` |
| `exp020` | `stride=448, epochs=5` | `2.4370` | `0.07396` | `0.08028` | `0.28665` | `0.30534` | `0.21199` | `0.22456` |

Current conclusion: after rerunning Stage 4 with the bug fix, the larger-stride region is clearly stronger than `320`, and `exp020` is now the strongest overall candidate. In this rerun, `stride=448` continued to help, and `epochs=5` gave the best overall downstream performance.

## Stage 5: Key Module Epoch Check (Fix `r=8`, `alpha=16`, `lr=5e-4`, `stride=256`)

| Experiment | Main change | MLM loss | S2 mean CC | S3 mean CC | S2 top 1% CC | S3 top 1% CC | S2 top 5% CC | S3 top 5% CC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp021` | `q,v,k`, `epochs=4` | `2.4050` | `0.07047` | `0.07490` | `0.28345` | `0.30129` | `0.20852` | `0.21932` |
| `exp022` | `q,v,k`, `epochs=5` | `2.3661` | `0.07113` | `0.07525` | `0.28483` | `0.30193` | `0.20940` | `0.21995` |

Current conclusion: longer training still helped `query,value,key`, and `exp022` is the stronger `key`-module candidate. However, it does not beat the new Stage 4 winner `exp020`, so it remains a useful structural follow-up rather than the main model.

## Stage 6: Combined Candidate Models

| Experiment | Main change | MLM loss | S2 mean CC | S3 mean CC | S2 top 1% CC | S3 top 1% CC | S2 top 5% CC | S3 top 5% CC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp023` | `q,v,k`, `stride=384, epochs=4` | `2.4394` | `0.07088` | `0.07774` | `0.28395` | `0.30287` | `0.20907` | `0.22213` |
| `exp024` | `q,v,k`, `stride=384, epochs=5` | `2.4155` | `0.07114` | `0.07799` | `0.28451` | `0.30308` | `0.20970` | `0.22239` |
| `exp025` | `q,v,k`, `stride=448, epochs=4` | `2.4422` | `0.07306` | `0.07943` | `0.28578` | `0.30413` | `0.21142` | `0.22369` |
| `exp026` | `q,v,k`, `stride=448, epochs=5` | `2.4320` | `0.07318` | `0.07978` | `0.28564` | `0.30457` | `0.21081` | `0.22344` |

Current conclusion: after rerunning Stage 6 with the bug fix, the combined `key + large stride` branch still does not beat `exp020`. `exp025` and `exp026` are very close, but `exp020` remains stronger overall and stays the main model candidate.

## Stage 7: Stability

| Experiment | Main change | MLM loss | S2 mean CC | S3 mean CC | S2 top 1% CC | S3 top 1% CC | S2 top 5% CC | S3 top 5% CC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp027` | `exp020 + seed=213` | `2.3394` | `0.07348` | `0.07977` | `0.28617` | `0.30463` | `0.21171` | `0.22373` |
| `exp028` | `exp020 + seed=215` | `2.4188` | `0.07332` | `0.08004` | `0.28538` | `0.30404` | `0.21086` | `0.22382` |

Current conclusion: the stability reruns stay very close to `exp020`, and neither rerun beats it on the main downstream metrics. The seed sensitivity is small, so `exp020` remains the strongest and most stable overall model.

## Final Takeaway

| Role | Experiment | MLM loss | S2 mean CC | S3 mean CC | S2 top 1% CC | S3 top 1% CC | S2 top 5% CC | S3 top 5% CC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main final model | `exp020` | `2.4370` | `0.07396` | `0.08028` | `0.28665` | `0.30534` | `0.21199` | `0.22456` |
| Backup candidate | `exp022` | `2.3661` | `0.07113` | `0.07525` | `0.28483` | `0.30193` | `0.20940` | `0.21995` |
