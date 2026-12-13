# Graph Report - engine  (2026-12-13)

## Corpus Check
- Large corpus: 3068 files · ~8,497,572 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 95142 nodes · 224645 edges · 1942 communities (1809 shown, 133 thin omitted)
- Extraction: 86% EXTRACTED · 14% INFERRED · 0% AMBIGUOUS · INFERRED: 30940 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- llama.cpp Graph Context
- SYCL Kernel Utilities
- CUDA Core Runtime
- Poly Engine Class
- SYCL Native Expert Layout
- GGUF Metadata Readers
- Qwen4 Metal Toggles
- miniaudio CoreAudio
- llama.cpp KV Cache Context
- miniaudio Backends
- ggml SYCL Buffers
- miniaudio Win32 Types
- miniaudio Decoder Notify
- Metal MTP Draft Engine
- CUDA IQ Quant Kernels
- Metal Memory Growth Tests
- ggml CUDA Backend Pool
- ggml HIP MUSA Compat
- SYCL Intel Matrix Kernels
- ggml Tensor Ops API
- llama.cpp Graph Builders
- strata-ggml Public API
- ggml BLAS Backend
- Inkling2 Qwen4 CUDA Kernels
- miniaudio dr_libs SIMD
- Strata Core Session State
- miniaudio Converters
- Generate Auto Cache
- ggml SYCL oneDNN
- Hy4Flash CPU Experts
- Inkling2 Model
- CUDA Native Embedding
- strata-llama ggml API
- Poly Attention Kernels
- Poly Engine Memory Probes
- SYCL Session Planner
- Core Sampler Session
- Metal Engine Core
- ggml CPU Arch Quants
- SYCL ggml Shared Types
- third_party/strata-llama/ggml #40
- src/poly/basinkv.cu #41
- include/strata/core #42
- metal/setup_mac.py #43
- third_party/strata-ggml/ggml #44
- src/poly/qwen4.cu #45
- src/kernels/cpu #46
- src/poly/laguna.hpp #47
- include/strata/prefill #48
- src/core/conversation_file.cpp #49
- third_party/strata-llama/src #50
- src/hy4flash/run #51
- third_party/strata-llama/vendor #52
- third_party/strata-llama/tools #53
- third_party/strata-llama/src #54
- third_party/strata-llama/src #55
- third_party/strata-ggml/ggml #56
- include/strata/core #57
- src/hy4flash/metal #58
- src/hy4flash/sycl #59
- src/kernels/cpu #60
- sycl/src/poly #61
- third_party/strata-llama/ggml #62
- third_party/strata-llama/src #63
- third_party/strata-ggml/ggml #64
- src/kernels/cuda #65
- third_party/strata-llama/tools #66
- third_party/strata-llama/src #67
- third_party/strata-llama/ggml #68
- src/core/verify.cpp #69
- third_party/strata-gguf-py/converter #70
- third_party/strata-llama/ggml #71
- third_party/strata-gguf-py/gguf #72
- src/kernels/cuda #73
- src/prefill/prefill.cpp #74
- src/kernels/cuda #75
- third_party/strata-gguf-py/converter #76
- src/qwen35/q36_engine.cu #77
- third_party/strata-llama/src #78
- src/program/generate.cpp #79
- sycl/include/strata #80
- src/hy4flash/run #81
- src/poly/qwen4_qsa_tc.cu #82
- src/prefill/kernels.cu #83
- src/core/expert_source.cpp #84
- sycl/include/strata #85
- sycl/src/kernels #86
- src/split/src #87
- third_party/strata-gguf-py/converter #88
- metal/src/poly #89
- metal/kernels/moe_mm.metal #90
- src/hy4flash/run #91
- src/prefill/prefill.cpp #92
- src/poly/conversations.hpp #93
- include/strata/prefill #94
- src/split/src #95
- include/strata/core #96
- src/poly/inkling2_test.cu #97
- include/strata/core #98
- third_party/strata-llama/src #99
- third_party/strata-llama/vendor #100
- sycl/src/kernels #101
- sycl/src/kernels #102
- include/strata/kernels #103
- src/poly/basinkv.cpp #104
- src/split/src #105
- src/poly/dmtp_poly.cu #106
- src/poly/moe_grouped.cu #107
- third_party/strata-llama/ggml #108
- include/strata/core #109
- sycl/src/program #110
- src/split/src #111
- third_party/strata-llama/ggml #112
- src/hy4flash/metal #113
- sycl/src/prefill #114
- src/core/conversation_snapshot.cpp #115
- third_party/strata-llama/ggml #116
- third_party/strata-llama/src #117
- src/hy4flash/run #118
- third_party/zstd-dec/common #119
- metal/src/poly #120
- metal/src/poly #121
- metal/src/poly #122
- third_party/strata-ggml/ggml #123
- misc #124
- third_party/strata-ggml/ggml #125
- src/poly/engine.hpp #126
- src/split/src #127
- third_party/strata-ggml/ggml #128
- sycl/src/poly #129
- third_party/strata-gguf-py/gguf #130
- metal/src/mtl_rt.h #131
- third_party/strata-gguf-py/converter #132
- src/poly/qwen35.hpp #133
- third_party/strata-llama/src #134
- metal/src/engine #135
- src/hy4flash/sycl #136
- third_party/strata-llama/src #137
- third_party/strata-llama/ggml #138
- src/hy4flash/run #139
- src/poly/dflash2_poly.cu #140
- sycl/src/poly #141
- src/poly/engine.hpp #142
- sycl/include/strata #143
- third_party/strata-gguf-py/converter #144
- src/poly/ink_flash_test.cu #145
- third_party/strata-llama/src #146
- src/kernels/cuda #147
- src/poly/gemma4.hpp #148
- include/strata/core #149
- third_party/strata-llama/ggml #150
- src/poly/glm5next.hpp #151
- third_party/strata-llama/ggml #152
- src/hy4flash/run #153
- sycl/include/strata #154
- sycl/src/kernels #155
- src/kernels/cuda #156
- src/hy4flash/run #157
- src/poly/dmtp_poly.cu #158
- third_party/strata-llama/ggml #159
- src/poly/engine.hpp #160
- src/poly/conversation_disk_store.cpp #161
- metal/src/poly #162
- sycl/src/poly #163
- sycl/src/prefill #164
- third_party/strata-llama/ggml #165
- sycl/src/core #166
- include/strata/kernels #167
- src/split/src #168
- src/split/src #169
- src/hy4flash/run #170
- third_party/strata-llama/src #171
- src/hy4flash/run #172
- sycl/src/prefill #173
- src/hy4flash/sycl #174
- third_party/strata-ggml/ggml #175
- third_party/strata-llama/ggml #176
- sycl/src/prefill #177
- metal/src/poly #178
- include/strata/core #179
- include/strata/core #180
- src/poly/basinkv.cu #181
- src/hy4flash/sycl #182
- include/strata/poly #183
- metal/src/engine #184
- third_party/strata-llama/tools #185
- third_party/zstd-dec/decompress #186
- third_party/strata-llama/ggml #187
- third_party/strata-llama/ggml #188
- third_party/strata-ggml/ggml #189
- third_party/strata-llama/src #190
- third_party/strata-llama/tools #191
- metal/include/metal_compat #192
- src/kernels/cpu #193
- src/poly/dflash2_poly.cu #194
- src/hy4flash/run #195
- third_party/strata-ggml/ggml #196
- third_party/strata-llama/src #197
- src/split/src #198
- metal/src/engine #199
- third_party/strata-llama/ggml #200
- metal/kernels/units.metal #201
- sycl/src/program #202
- third_party/strata-llama/tools #203
- metal/kernels/moe.metal #204
- src/poly/engine.hpp #205
- third_party/strata-llama/tools #206
- sycl/src/kernels #207
- src/hy4flash/sycl #208
- src/kernels/cuda #209
- third_party/strata-llama/ggml #210
- src/image/dit #211
- third_party/strata-llama/src #212
- src/poly/dmtp_poly.hpp #213
- misc #214
- third_party/strata-llama/src #215
- third_party/strata-ggml/ggml #216
- include/strata/core #217
- src/image/vae #218
- metal/src/poly #219
- src/hy4flash/run #220
- src/poly/engine.hpp #221
- src/poly/fattn.cu #222
- third_party/strata-llama/ggml #223
- third_party/strata-ggml/ggml #224
- src/split/src #225
- third_party/strata-llama/src #226
- metal/src/gpu #227
- third_party/strata-llama/ggml #228
- third_party/strata-llama/vendor #229
- third_party/strata-llama/ggml #230
- src/split/src #231
- metal/poly_tests/basinkv_paged_test.cpp #232
- third_party/zstd-dec/decompress #233
- metal/src/engine #234
- src/poly/dflash2_poly.hpp #235
- src/poly/deepseek4.hpp #236
- third_party/strata-ggml/ggml #237
- third_party/strata-gguf-py/converter #238
- third_party/strata-gguf-py/converter #239
- src/hy4flash/sycl #240
- src/poly/dflash2_poly.cu #241
- src/hy4flash/metal #242
- third_party/strata-llama/ggml #243
- third_party/strata-llama/ggml #244
- src/split/src #245
- src/poly/qwen4_gdn_prompt.cu #246
- include/strata/core #247
- include/strata/poly #248
- src/poly/mmq_own.cu #249
- src/poly/lfm2moe.hpp #250
- third_party/strata-ggml/ggml #251
- third_party/strata-llama/ggml #252
- src/kernels/cuda #253
- src/prefill/prefill.cpp #254
- include/strata/spec #255
- metal/poly_tests/basinkv_parity.cpp #256
- src/hy4flash/sycl #257
- third_party/strata-llama/vendor #258
- third_party/strata-llama/ggml #259
- metal/src/poly #260
- src/prefill/prefill.cpp #261
- third_party/strata-llama/ggml #262
- src/split/src #263
- third_party/strata-llama/ggml #264
- metal/src/poly #265
- metal/src/engine #266
- third_party/strata-llama/src #267
- third_party/strata-llama/tools #268
- third_party/strata-llama/ggml #269
- src/kernels/cuda #270
- third_party/strata-llama/src #271
- third_party/zstd-dec/decompress #272
- src/poly/fattn_mma.cuh #273
- third_party/strata-llama/src #274
- metal/src/q36 #275
- metal/src/poly #276
- src/poly/sampler.hpp #277
- sycl/src/poly #278
- src/core/mtp.cpp #279
- src/split/src #280
- third_party/strata-llama/tools #281
- sycl/src/poly #282
- third_party/strata-llama/src #283
- third_party/strata-llama/src #284
- metal/src/gpu #285
- src/core/vmm.cpp #286
- include/strata/artifact #287
- third_party/strata-llama/vendor #288
- sycl/src/poly #289
- third_party/strata-llama/vendor #290
- sycl/src/core #291
- third_party/strata-gguf-py/gguf #292
- third_party/strata-ggml/ggml #293
- src/kernels/cpu #294
- src/program/generate.cpp #295
- third_party/strata-llama/vendor #296
- sycl/include/dpct #297
- sycl/src/kernels #298
- src/kernels/cuda #299
- metal/src/poly #300
- sycl/include/poly_compat #301
- third_party/strata-llama/ggml #302
- third_party/strata-llama/tools #303
- src/kernels/cuda #304
- third_party/strata-llama/src #305
- sycl/include/dpct #306
- sycl/include/dpct #307
- src/kernels/spec_proposal_parity.cpp #308
- include/strata/core #309
- include/strata/kernels #310
- src/poly/dense_tc.hpp #311
- src/poly/shared_prefix_writer.hpp #312
- sycl/include/poly_compat #313
- third_party/strata-llama/tools #314
- include/strata/quant #315
- src/hy4flash/sycl #316
- sycl/include/dpct #317
- sycl/src/core #318
- third_party/strata-llama/ggml #319
- sycl/serve/server_intel.py #320
- third_party/strata-gguf-py/gguf #321
- metal/src/gpu #322
- sycl/src/kernels #323
- sycl/src/poly #324
- src/quant/dequant.cpp #325
- third_party/strata-llama/src #326
- src/poly/qwen4_lm_head_sm120.cu #327
- sycl/include/dpct #328
- src/poly/hip_prefill_fp32_test.cu #329
- src/poly/conversation_disk_store.hpp #330
- third_party/strata-llama/src #331
- third_party/strata-llama/ggml #332
- sycl/include/dpct #333
- third_party/strata-llama/tools #334
- src/prefill/dense_fp4_tc.cu #335
- src/poly/spill.hpp #336
- third_party/strata-llama/ggml #337
- src/split/src #338
- src/image/te #339
- sycl/src/kernels #340
- src/hy4flash/sycl #341
- sycl/src/kernels #342
- src/hy4flash/run #343
- include/strata/core #344
- src/kernels/cpu #345
- src/poly/guesses.hpp #346
- src/poly/prefill_ttft_test.cpp #347
- third_party/strata-llama/ggml #348
- src/poly/kolibri1.hpp #349
- third_party/strata-gguf-py/converter #350
- third_party/strata-llama/ggml #351
- third_party/strata-llama/src #352
- include/strata/core #353
- metal/include/metal_compat #354
- src/qwen35/q36_engine.cu #355
- sycl/include/strata #356
- src/poly/conversation_disk_store.hpp #357
- sycl/src/poly #358
- third_party/strata-llama/src #359
- third_party/strata-llama/ggml #360
- sycl/include/dpct #361
- sycl/include/dpct #362
- metal/src/poly #363
- src/split/src #364
- third_party/strata-llama/tools #365
- third_party/strata-llama/tools #366
- src/core/nv_defaults.cpp #367
- include/strata/core #368
- third_party/strata-llama/ggml #369
- src/poly/qwen4.hpp #370
- src/prefill/prefill.cpp #371
- sycl/include/dpct #372
- sycl/src/poly #373
- sycl/src/prefill #374
- third_party/strata-ggml/ggml #375
- include/strata/core #376
- tests/core/model_family_test.cpp #377
- third_party/stb/stb_image.h #378
- third_party/strata-llama/ggml #379
- third_party/strata-llama/ggml #380
- src/poly/main.cpp #381
- src/hy4flash/run #382
- src/core/native_dense.cpp #383
- metal/tests/expert_parity.cpp #384
- third_party/strata-llama/ggml #385
- sycl/include/dpct #386
- sycl/include/dpct #387
- src/platform/memory.cpp #388
- src/split/src #389
- src/poly/engine.hpp #390
- src/quant/x86 #391
- include/strata/core #392
- src/poly/main.cpp #393
- sycl/include/dpct #394
- sycl/include/dpct #395
- src/kernels/cuda #396
- src/split/src #397
- metal/poly_tests/qwen4_gr_fused_metal_test.cpp #398
- metal/src/poly #399
- src/poly/mmq_nvfp4_x2.cu #400
- src/poly/qwen4_qsa_select.cu #401
- sycl/src/kernels #402
- third_party/strata-gguf-py/converter #403
- third_party/strata-llama/ggml #404
- src/qwen35/q36_engine.cu #405
- src/kernels/cpu #406
- src/qwen35/q36ref.cu #407
- sycl/include/dpct #408
- third_party/strata-ggml/ggml #409
- third_party/strata-ggml/ggml #410
- third_party/strata-llama/ggml #411
- third_party/strata-llama/src #412
- sycl/include/dpct #413
- include/strata/spec #414
- src/kernels/cuda #415
- include/strata/quant #416
- metal/src/poly #417
- sycl/src/kernels #418
- src/poly/mmq_paths_test.cu #419
- src/prefill/moe_fused_iq.cu #420
- src/split/src #421
- sycl/include/dpct #422
- third_party/strata-llama/src #423
- src/kernels/cuda #424
- sycl/src/core #425
- include/strata/core #426
- src/kernels/cuda #427
- src/kernels/cuda #428
- src/ngram/ple_reader.cpp #429
- sycl/include/strata #430
- third_party/stb/stb_image.h #431
- third_party/strata-gguf-py/converter #432
- third_party/strata-gguf-py/converter #433
- include/strata/program #434
- include/strata/poly #435
- metal/include/strata #436
- src/kernels/iq_nibble_parity.cpp #437
- src/poly/kernels_dsv4.cu #438
- sycl/include/dpct #439
- third_party/strata-llama/src #440
- third_party/strata-ggml/ggml #441
- src/core/conversation_copy.hpp #442
- metal/src/poly #443
- sycl/include/dpct #444
- sycl/src/kernels #445
- third_party/strata-llama/tools #446
- sycl/include/dpct #447
- src/image/te #448
- include/strata/kernels #449
- src/poly/draft_head_screen.cu #450
- src/poly/conversations.hpp #451
- src/qwen35/q36_engine.cu #452
- sycl/src/kernels #453
- sycl/include/strata #454
- third_party/strata-llama/src #455
- third_party/strata-llama/vendor #456
- include/strata/kernels #457
- src/hy4flash/sycl #458
- src/program/generate.cpp #459
- tests/cuda/prefill_fused_moe_test.cpp #460
- sycl/include/dpct #462
- include/strata/core #463
- include/strata/platform #464
- sycl/include/dpct #465
- src/hy4flash/cpu #466
- sycl/src/kernels #467
- sycl/include/dpct #468
- third_party/strata-llama/ggml #469
- third_party/strata-llama/src #470
- third_party/strata-llama/vendor #471
- src/program/generate.cpp #472
- src/qwen35/q36_metadata_test.cpp #473
- include/strata/spec #474
- src/poly/qwen35.hpp #475
- src/quant/x86 #476
- third_party/strata-llama/vendor #477
- sycl/include/dpct #478
- include/strata/platform #479
- metal/src/poly #480
- src/kernels/native_grouped_parity.cpp #481
- src/poly/engine.cpp #482
- src/prefill/moe_fused.cu #483
- sycl/src/ngram #484
- sycl/include/dpct #485
- src/core/conversation_memory.cpp #486
- include/strata/ngram #487
- metal/src/poly #488
- src/hy4flash/run #489
- src/kernels/cpu #490
- src/kernels/qsa_parity.cpp #491
- sycl/setup_intel.py #492
- sycl/src/kernels #493
- third_party/strata-llama/ggml #494
- third_party/strata-llama/vendor #495
- src/kernels/cuda #496
- metal/src/gpu #497
- src/poly/conv_disk_writer.hpp #498
- third_party/strata-llama/src #499
- sycl/include/strata #500
- third_party/strata-llama/ggml #501
- include/strata/core #502
- sycl/include/b60_layout_host.hpp #503
- include/strata/core #504
- third_party/strata-llama/ggml #505
- src/hy4flash/sycl #506
- src/kernels/cuda #507
- sycl/src/kernels #508
- third_party/strata-llama/ggml #510
- sycl/include/dpct #511
- include/strata/core #512
- src/kernels/expdec_bench.cpp #513
- include/strata/ngram #514
- include/strata/program #515
- src/hy4flash/metal #516
- src/poly/qwen4.hpp #517
- sycl/include/dpct #518
- sycl/include/dpct #519
- third_party/strata-llama/ggml #520
- third_party/strata-llama/vendor #521
- metal/src/poly #522
- src/kernels/cuda #523
- src/kernels/qsa_merge_daily_parity.cpp #524
- src/ngram/ple_reader_stress_test.cpp #525
- src/poly/basinkv.cu #526
- sycl/include/dpct #527
- sycl/src/poly #528
- tests/cuda/prefill_fused_iq_test.cpp #529
- third_party/strata-llama/ggml #531
- third_party/strata-llama/tools #532
- include/strata/spec #533
- sycl/include/dpct #534
- src/image/dit #535
- metal/src/poly #536
- src/qwen35/q36_engine.cu #537
- src/split/src #538
- sycl/include/dpct #539
- tests/quant/quant_parity.cpp #540
- metal/src/poly #541
- src/prefill/mmq_absent.cpp #542
- metal/src/poly #543
- sycl/include/dpct #544
- src/poly/conversations_test.cpp #545
- src/poly/hip_value_split_test.cu #546
- src/prefill/moe_fp8_mxf_tc.cu #547
- src/prefill/wmma_gemm.cu #548
- include/strata/program #549
- src/quant/tmac.cpp #550
- third_party/strata-llama/ggml #551
- metal/probe/mtl4_barrier_probe.cpp #552
- metal/src/poly #553
- src/kernels/tq_pascal_bench.cpp #554
- src/poly/dmtp_poly_test.cu #555
- sycl/src/kernels #556
- third_party/strata-llama/ggml #557
- third_party/strata-llama/vendor #558
- third_party/strata-llama/ggml #559
- include/strata/plan #560
- include/strata/program #561
- src/poly/qwen4_gr_fused.cu #562
- src/kernels/cpu #563
- src/poly/conversation_disk_store.cpp #564
- src/poly/kv_int8_test.cpp #565
- src/poly/wide_cap.hpp #566
- src/poly/qwen4_hostkv.cu #567
- tests/core/split_lend_complement_test.cpp #568
- third_party/strata-llama/tools #569
- third_party/strata-llama/ggml #570
- third_party/strata-llama/tools #571
- include/strata/platform #572
- include/strata/kernels #573
- include/strata/kernels #574
- src/prefill/moe_fused_iq.cu #575
- src/poly/basinkv_host_test.cpp #576
- src/prefill/moe_fused_iq.cu #577
- src/split/tools #578
- src/hy4flash/run #579
- src/program/generate.cpp #580
- sycl/src/kernels #581
- third_party/strata-ggml/ggml #582
- third_party/strata-gguf-py/converter #583
- third_party/strata-llama/ggml #584
- third_party/strata-llama/ggml #585
- third_party/strata-llama/include #586
- include/strata/kernels #587
- include/strata/prefill #588
- include/strata/spec #589
- sycl/include/dpct #590
- src/spec/draft_policy.cpp #591
- metal/poly_tests/hybrid_df2_state_test.cpp #592
- metal/src/engine #593
- src/kernels/iq_multi_parity.cpp #594
- src/kernels/s2_expert_grouped_parity.cpp #595
- src/poly/main.cpp #596
- src/poly/hip_split_attend_test.cu #597
- src/prefill/moe_fp4_tc.cu #598
- src/split/tools #599
- sycl/src/kernels #600
- sycl/include/dpct #601
- sycl/include/strata #602
- sycl/include/strata #603
- sycl/src/kernels #604
- third_party/zstd-dec/common #605
- sycl/include/dpct #606
- sycl/include/strata #607
- include/strata/kernels #608
- sycl/include/dpct #609
- src/kernels/native_i8_parity.cpp #610
- sycl/include/dpct #611
- sycl/src/prefill #612
- third_party/strata-llama/ggml #613
- third_party/strata-llama/vendor #614
- src/quant/selfcheck.cpp #615
- src/split/tools #616
- src/hy4flash/metal #617
- src/hy4flash/metal #618
- src/poly/conv_disk_writer.hpp #619
- src/poly/moe_mxfp8.cu #620
- third_party/strata-gguf-py/converter #621
- third_party/strata-llama/ggml #622
- third_party/strata-llama/ggml #623
- third_party/strata-llama/src #624
- third_party/strata-llama/tools #625
- include/strata/core #626
- include/strata/kernels #627
- include/strata/tp #628
- src/kernels/cuda #629
- src/poly/cpu_experts.hpp #630
- src/poly/expert_card.hpp #631
- src/poly/spill_test.cpp #632
- src/qwen35/q36_engine.cu #633
- sycl/include/dpct #634
- third_party/strata-ggml/ggml #635
- third_party/strata-llama/ggml #636
- third_party/strata-llama/ggml #637
- third_party/strata-llama/ggml #638
- third_party/strata-llama/vendor #639
- sycl/include/strata #640
- metal/src/gpu #641
- include/strata/core #642
- src/prefill/gemm.cu #643
- src/split/src #644
- sycl/include/dpct #645
- third_party/zstd-dec/common #646
- include/strata/core #647
- src/prefill/moe_helpers.cu #648
- third_party/strata-llama/src #649
- src/kernels/cuda #650
- src/kernels/sampler_parity.cpp #651
- src/platform/direct_file.cpp #652
- src/poly/host_res_alloc_test.cpp #653
- sycl/include/strata #654
- sycl/src/kernels #655
- sycl/src/kernels #656
- sycl/src/platform #657
- tests/core/gguf_fixture.hpp #658
- third_party/stb/stb_image.h #659
- third_party/strata-gguf-py/gguf #660
- third_party/strata-llama/ggml #661
- third_party/strata-llama/ggml #662
- sycl/include/dpct #663
- include/strata/core #664
- include/strata/hip_uma_guard.hpp #665
- src/prefill/gdn_chunk.cu #666
- include/strata/prefill #667
- src/quant/act_ref.cpp #668
- src/hy4flash/run #669
- src/kernels/cuda #670
- src/poly/prefill_q8_gemm.cu #671
- sycl/include/dpct #672
- third_party/strata-llama/ggml #673
- third_party/strata-llama/src #674
- include/strata/core #675
- src/program/generate.cpp #676
- src/poly/project_mixed_test.cu #677
- src/poly/cpu_experts_sme.cpp #678
- include/strata/core #679
- include/strata/core #680
- include/strata/prefill #681
- metal/kernels/sample.metal #682
- metal/src/poly #683
- src/core/spec_prob_test.cpp #684
- src/hy4flash/run #685
- src/image/te #686
- src/poly/suffix_tree.hpp #687
- src/program/generate.cpp #688
- src/split/src #689
- sycl/src/program #690
- third_party/strata-gguf-py/gguf #691
- third_party/strata-llama/ggml #692
- third_party/strata-llama/ggml #693
- third_party/strata-llama/src #694
- third_party/strata-llama/src #695
- sycl/include/dpct #696
- sycl/include/dpct #697
- sycl/include/dpct #698
- sycl/src/kernels #699
- include/strata/program #700
- sycl/src/core #701
- include/strata/kernels #702
- include/strata/tp #703
- src/poly/inkling2_kvq8_test.cu #704
- src/poly/poly_regression_test.cpp #705
- third_party/zstd-dec/common #706
- sycl/include/dpct #707
- include/strata/core #708
- sycl/src/core #709
- src/kernels/s_gemv_q8k_parity.cpp #710
- include/strata/prefill #711
- include/strata/prefill #712
- src/quant/x86 #713
- metal/include/strata #714
- src/kernels/cpu #715
- src/kernels/cuda #716
- src/poly/dmtp_poly.hpp #717
- src/poly/gdn_mma_test.cu #718
- src/poly/hc_fp8.cu #719
- src/poly/inkling2.hpp #720
- src/poly/inkling2_kvq4_test.cu #721
- src/poly/win_direct_io.cpp #722
- src/qwen35/q36ref.cu #723
- third_party/strata-llama/ggml #724
- third_party/strata-llama/ggml #725
- third_party/strata-llama/ggml #726
- include/strata/core #727
- sycl/include/dpct #728
- misc #729
- metal/kernels/mma.metal #730
- metal/src/ref_quant.h #731
- src/hy4flash/metal #732
- src/hy4flash/metal #733
- src/hy4flash/run #734
- src/kernels/cpu #735
- src/poly/prefill_slice.hpp #736
- src/qwen35/q36_engine.cu #737
- sycl/include/dpct #738
- tests/prefill/routed_stream_test.cpp #739
- third_party/stb/stb_image.h #740
- third_party/strata-gguf-py/converter #741
- sycl/include/dpct #742
- include/strata/core #743
- include/strata/core #744
- src/kernels/cpu #745
- metal/src/poly #746
- src/kernels/decode_cluster_parity.cpp #747
- src/poly/qsa_gdn_opt_test.cu #748
- src/prefill/gdn_rec_parity.cu #749
- src/prefill/prefill.cpp #750
- tests/cuda/prefill_decode_golden.cu #751
- third_party/stb/stb_image.h #752
- third_party/strata-ggml/ggml #753
- third_party/strata-llama/ggml #754
- third_party/strata-llama/vendor #755
- sycl/include/dpct #756
- include/strata/core #757
- include/strata/core #758
- sycl/src/core #759
- include/strata/core #760
- src/hy4flash/metal #761
- src/kernels/cuda #762
- src/kernels/hip #763
- src/kernels/qsa_pattn_parity.cpp #764
- third_party/strata-llama/ggml #765
- src/poly/split_elastic_test.cpp #766
- src/prefill/moe_f16_kq.cu #767
- tests/cuda/prefill_expert_paths_bench.cpp #768
- tests/cuda/prefill_expert_paths_bench.cpp #769
- third_party/strata-llama/ggml #770
- third_party/strata-llama/ggml #771
- third_party/strata-llama/ggml #772
- third_party/strata-llama/include #773
- third_party/strata-llama/src #774
- third_party/strata-llama/src #775
- third_party/strata-llama/vendor #776
- sycl/include/dpct #777
- src/prefill/gemm_mxfp8.cuh #778
- include/strata/core #779
- src/kernels/cpu #780
- include/strata/poly #781
- include/strata/qwen35 #782
- metal/src/poly #783
- metal/src/poly #784
- src/image/vae #785
- src/kernels/b6_mmvq_bench.cpp #786
- src/kernels/kv_window_parity.cpp #787
- src/poly/conv_disk_writer.hpp #788
- src/prefill/moe_fused_iq.cu #789
- src/prefill/moe_fused_iq.cu #790
- src/split/src #791
- src/split/src #792
- sycl/include/strata #793
- sycl/src/prefill #794
- third_party/strata-llama/ggml #796
- third_party/strata-llama/tools #797
- third_party/strata-llama/vendor #798
- src/core/dflash2.cpp #799
- sycl/include/strata #800
- include/strata/ngram #801
- src/core/device.cu #802
- src/kernels/cpu #803
- src/poly/conversation_disk_store_test.cpp #804
- src/prefill/hipblaslt_tuning.hpp #805
- third_party/strata-ggml/ggml #806
- third_party/strata-gguf-py/converter #807
- sycl/include/dpct #808
- sycl/include/dpct #809
- sycl/include/dpct #810
- include/strata/artifact #811
- include/strata/core #812
- include/strata/core #813
- include/strata/kernels #814
- include/strata/kernels #815
- tests/tp/nccl_runtime_test.cpp #816
- metal/src/poly #817
- src/kernels/cpu #818
- src/kernels/cpu #819
- src/kernels/cpu #820
- src/kernels/cuda #821
- src/kernels/cuda #822
- src/ngram/ple_reader_test.cpp #823
- src/poly/dflash2_poly.hpp #824
- src/poly/engine.hpp #825
- src/poly/inkling2.hpp #826
- src/prefill/gdn_tc.cuh #827
- sycl/include/dpct #828
- sycl/include/dpct #829
- sycl/src/kernels #830
- third_party/strata-llama/ggml #831
- third_party/strata-llama/ggml #832
- bench/micro/fusions_parity.cu #833
- src/kernels/cuda #834
- include/strata/prefill #835
- third_party/strata-llama/vendor #836
- metal/poly_tests/basic_parity.cpp #837
- metal/src/poly #838
- sycl/src/kernels #839
- src/kernels/native_expert_bench.cpp #840
- src/poly/conversations_test.cpp #841
- src/poly/hc_fp8.hpp #842
- src/poly/prefill_q8_gemm.cu #843
- src/prefill/pf_cover_test.cu #844
- sycl/include/dpct #845
- sycl/include/private_mtp_demand.hpp #846
- sycl/src/prefill #847
- tests/cuda/prefill_expert_paths_bench.cpp #848
- third_party/strata-llama/ggml #849
- third_party/strata-llama/src #850
- sycl/include/dpct #851
- include/strata/core #852
- include/strata/kernels #853
- metal/poly_tests/inkling_parity.cpp #854
- metal/src/poly #855
- src/hy4flash/run #856
- src/hy4flash/sycl #857
- src/kernels/hip #858
- src/kernels/mmvq_multi_parity.cpp #859
- src/kernels/ple_parity.cpp #860
- src/kernels/qsa_slots_parity.cpp #861
- src/poly/conversations_test.cpp #862
- src/poly/dflash2_poly_test.cu #863
- src/poly/moe_mxfp8.hpp #864
- src/poly/multi_seg_batch_test.cu #865
- src/poly/prefill_q8_gemm.cu #866
- src/qwen35/q36_engine.cu #867
- src/split/src #868
- sycl/src/kernels #869
- sycl/src/kernels #870
- sycl/src/ngram #871
- third_party/strata-llama/ggml #872
- third_party/strata-llama/ggml #873
- third_party/strata-llama/tools #874
- bench/gfx906_qsa_query_swizzle_probe.cpp #875
- src/poly/cpu_experts_sme.cpp #876
- metal/src/poly #877
- include/strata/kernels #878
- include/strata/program #879
- include/strata/spec #880
- metal/src/engine #881
- src/kernels/cpu #882
- src/kernels/cuda #883
- src/kernels/cuda #884
- src/poly/split_plan.hpp #885
- src/prefill/gdn_harness.cu #886
- src/program/generate.cpp #887
- src/split/src #888
- sycl/include/dpct #889
- sycl/src/prefill #890
- sycl/src/prefill #891
- sycl/tools/fixups.py #892
- tests/core/native_dense_ple_key_test.cpp #893
- tests/cuda/prefill_expert_paths_bench.cpp #894
- third_party/strata-gguf-py/converter #895
- third_party/strata-llama/ggml #896
- third_party/strata-llama/ggml #897
- third_party/zstd-dec/decompress #898
- sycl/src/prefill #899
- src/poly/stage_copy_test.cpp #900
- third_party/strata-llama/ggml #901
- include/strata/core #902
- include/strata/core #903
- include/strata/core #904
- include/strata/core #905
- tests/program/split_part_price_test.cpp #906
- metal/src/engine #907
- metal/src/gguf_lite.h #908
- metal/src/poly #909
- src/core/weights.cpp #910
- src/hy4flash/metal #911
- src/hy4flash/sycl #912
- src/kernels/cuda #913
- src/poly/defer_test.cu #914
- src/poly/guesses_test.cpp #915
- src/poly/qwen4_loop.hpp #916
- src/poly/shared_prefix_writer.hpp #917
- src/prefill/gdn_rec_parity.cu #918
- src/qwen35/q36_kernels.cuh #919
- src/split/src #920
- sycl/include/dpct #921
- tests/core/gguf_geometry_test.cpp #922
- tests/core/native_dense_price_test.cpp #923
- tests/gdn/gdn_fixture.hpp #924
- third_party/strata-llama/ggml #925
- third_party/strata-llama/ggml #926
- third_party/strata-llama/src #927
- src/program/generate.cpp #928
- include/strata/core #929
- include/strata/kernels #930
- include/strata/kernels #931
- include/strata/prefill #932
- include/strata/prefill #933
- include/strata/program #934
- metal/src/engine #935
- metal/src/poly #936
- src/kernels/cpu #937
- src/kernels/cuda #938
- src/kernels/hip #939
- src/poly/conv_disk_writer.hpp #940
- src/poly/moe_mxfp8.hpp #941
- src/poly/prefill_q8_gemm.cu #942
- src/poly/prefill_q8_gemm.hpp #943
- src/poly/prefill_q8_gemm.cu #944
- src/prefill/gdn_harness.cu #945
- src/split/src #946
- src/split/src #947
- src/split/src #948
- sycl/include/dpct #949
- sycl/include/dpct #950
- third_party/stb/stb_image.h #951
- third_party/strata-gguf-py/converter #952
- third_party/strata-llama/ggml #954
- third_party/strata-llama/ggml #955
- third_party/strata-llama/tools #956
- sycl/src/poly #957
- third_party/zstd-dec/common #958
- src/prefill/gdn_harness.cu #959
- third_party/strata-llama/ggml #960
- include/strata/kernels #961
- src/kernels/cpu #962
- include/strata/platform #963
- include/strata/prefill #964
- include/strata/program #965
- include/strata/program #966
- include/strata/tp #967
- metal/include/strata #968
- metal/kernels/qsa.metal #969
- metal/src/poly #970
- metal/src/poly #971
- metal/src/poly #972
- src/core/conversation_segment_pool_test.cpp #973
- src/core/conversation_state.cpp #974
- src/kernels/cuda #975
- tests/gdn/gdn_fixture.hpp #976
- src/kernels/qsa_scores_gfx1100_parity.cpp #977
- src/poly/conversation_disk_store.hpp #978
- src/poly/engine.hpp #979
- src/poly/iq_slot_lanes_test.cu #980
- src/poly/logits_dump.cpp #981
- src/poly/moe_grouped_test.cu #982
- src/split/src #983
- sycl/src/prefill #984
- tests/cuda/prefill_expert_paths_bench.cpp #985
- tests/cuda/prefill_expert_paths_bench.cpp #986
- tests/cuda/prefill_fused_q36_test.cpp #987
- third_party/strata-gguf-py/converter #988
- third_party/strata-gguf-py/converter #989
- third_party/strata-llama/ggml #990
- third_party/strata-llama/ggml #991
- third_party/strata-llama/tools #992
- sycl/include/dpct #993
- include/strata/artifact #994
- include/strata/prefill #995
- sycl/include/dpct #996
- metal/src/poly #997
- metal/src/ref_quant.cpp #998
- metal/tests/sample_chain_parity.cpp #999
- metal/tests/sample_chain_parity.cpp #1000
- src/hy4flash/metal #1001
- src/image/dit #1002
- src/image/sample #1003
- src/kernels/cuda #1004
- src/kernels/cuda #1005
- src/kernels/cuda #1006
- src/poly/bell_test.cu #1007
- src/poly/bell_test.cu #1008
- src/poly/fattn_test.cu #1009
- src/poly/inkling2_kernels.hpp #1010
- src/poly/inkling2_wmma_test.cu #1011
- src/poly/iq3_lanes_test.cu #1012
- src/poly/prefill_q8_gemm.cu #1013
- src/poly/qwen4_loop.hpp #1014
- src/split/tools #1015
- sycl/include/dpct #1016
- sycl/include/strata #1017
- sycl/src/kernels #1018
- third_party/strata-gguf-py/converter #1019
- third_party/strata-gguf-py/converter #1020
- third_party/strata-llama/src #1021
- third_party/strata-llama/vendor #1022
- third_party/zstd-dec/common #1023
- third_party/strata-llama/ggml #1024
- include/strata/core #1025
- include/strata/core #1026
- include/strata/core #1027
- include/strata/core #1028
- include/strata/prefill #1029
- third_party/strata-llama/vendor #1030
- metal/include/metal_compat #1031
- metal/poly_tests/fusion_barrier_parity.cpp #1032
- src/hy4flash/metal #1033
- src/poly/cpu_experts_sme.hpp #1034
- src/poly/dflash2_poly_test.cu #1035
- src/poly/hip_prefill_gemm.cuh #1036
- src/poly/inkling2.cu #1037
- src/poly/kv_q8_test.cpp #1038
- src/poly/moe_mxfp8.cu #1039
- src/poly/win_direct_io.cpp #1040
- src/program/generate.cpp #1041
- sycl/src/core #1042
- sycl/include/strata #1043
- sycl/src/prefill #1044
- tests/cuda/prefill_fused_iq_test.cpp #1045
- third_party/strata-llama/ggml #1046
- third_party/strata-llama/include #1047
- third_party/strata-llama/tools #1048
- third_party/strata-llama/ggml #1049
- tests/core/expert_layout_test.cpp #1050
- include/strata/hip_compat #1051
- include/strata/core #1052
- include/strata/core #1053
- include/strata/core #1054
- include/strata/core #1055
- src/platform/memory_test.cpp #1056
- include/strata/prefill #1057
- tests/cuda/prefill_fused_iq_test.cpp #1058
- include/strata/program #1059
- metal/src/engine #1060
- metal/src/poly #1061
- metal/tests/fuse_parity.cpp #1062
- metal/tests/nvfp4_parity.cpp #1063
- metal/tests/route_parity.cpp #1064
- metal/tests/token_chain.cpp #1065
- src/core/peer_experts.cpp #1066
- src/hy4flash/metal #1067
- src/kernels/cuda #1068
- src/poly/defer_test.cu #1069
- src/poly/moe_grouped.hpp #1070
- src/poly/moe_mxfp8.cu #1071
- src/poly/win_direct_io.hpp #1072
- src/prefill/gdn_rec_parity.cu #1073
- sycl/src/kernels #1074
- sycl/src/kernels #1075
- sycl/src/kernels #1076
- sycl/src/prefill #1077
- sycl/src/program #1078
- tests/cuda/prefill_expert_paths_bench.cpp #1079
- third_party/strata-llama/ggml #1081
- third_party/strata-llama/src #1082
- third_party/strata-llama/src #1083
- include/strata/core #1084
- include/strata/core #1085
- include/strata/kernels #1086
- include/strata/kernels #1087
- include/strata/kernels #1088
- metal/src/poly #1089
- metal/src/poly #1090
- third_party/strata-llama/vendor #1091
- src/core/graph.cpp #1092
- src/hy4flash/run #1093
- src/hy4flash/sycl #1094
- src/kernels/cuda #1095
- src/kernels/cuda #1096
- src/poly/attend_test.cu #1097
- src/poly/conversation_disk_store.hpp #1098
- src/poly/cpu_experts_sme.cpp #1099
- src/poly/device_pick.hpp #1100
- src/poly/engine.cpp #1101
- src/prefill/kv_host_dma_parity.cpp #1102
- src/split/tools #1103
- sycl/include/dpct #1104
- sycl/include/dpct #1105
- sycl/include/strata #1106
- sycl/src/kernels #1107
- sycl/src/poly #1108
- sycl/src/prefill #1109
- tests/core/native_dense_hc_default_test.cpp #1110
- tests/cuda/prefill_fused_q36_test.cpp #1111
- tests/prefill/qsa_two_pass_test.cpp #1112
- third_party/strata-ggml/ggml #1113
- third_party/strata-llama/ggml #1114
- third_party/strata-llama/ggml #1115
- third_party/strata-llama/ggml #1116
- third_party/strata-llama/ggml #1117
- third_party/strata-llama/ggml #1118
- third_party/strata-llama/src #1119
- third_party/strata-llama/tools #1120
- third_party/strata-llama/vendor #1121
- third_party/strata-llama/ggml #1122
- sycl/include/dpct #1123
- third_party/strata-llama/src #1124
- tests/core/kfd_quiet_test.cpp #1125
- include/strata/core #1126
- include/strata/core #1127
- include/strata/poly #1128
- metal/src/engine #1129
- metal/src/poly #1130
- metal/src/poly #1131
- src/hy4flash/metal #1132
- src/hy4flash/run #1133
- src/hy4flash/sycl #1134
- src/hy4flash/sycl #1135
- src/image/qi21_image_main.cpp #1136
- src/image/qi21_image_main.cpp #1137
- src/kernels/cuda #1138
- src/kernels/cuda #1139
- src/kernels/decode_cluster_parity.cpp #1140
- src/poly/conv_disk_writer.hpp #1141
- src/poly/nvfp4_x2_quant.hpp #1142
- src/poly/poly_regression_test.cpp #1143
- src/prefill/gdn_tc.cuh #1144
- src/prefill/gemm.cu #1145
- src/prefill/moe_f16_common.cuh #1146
- src/program/generate.cpp #1147
- src/qwen35/q36_engine.cu #1148
- src/split/src #1149
- src/split/tools #1150
- src/split/tools #1151
- sycl/include/dpct #1152
- sycl/include/strata #1153
- sycl/src/core #1154
- tests/core/gguf_split_test.cpp #1155
- tests/cuda/prefill_fused_q36_test.cpp #1156
- tests/hip/ple_iq4.cpp #1157
- tests/prefill/routed_stream_test.cpp #1158
- third_party/strata-gguf-py/gguf #1159
- src/poly/q35_scratch_arena.hpp #1160
- include/strata/core #1161
- sycl/include/dpct #1162
- src/core/dflash2.cpp #1163
- include/strata/core #1164
- include/strata/core #1165
- include/strata/kernels #1166
- include/strata/kernels #1167
- metal/kernels/gdn.metal #1168
- metal/poly_tests/fusion_barrier_parity.cpp #1169
- metal/poly_tests/prefill_chunk_parity.cpp #1170
- metal/src/engine #1171
- metal/src/poly #1172
- metal/src/poly #1173
- src/core/conversation_validation_test.cpp #1174
- src/core/remote_experts.cpp #1175
- src/hy4flash/metal #1176
- src/image/pipeline #1177
- src/kernels/cuda #1178
- src/kernels/cuda #1179
- src/kernels/decode_cluster_parity.cpp #1180
- src/kernels/pdl_parity.cpp #1181
- src/kernels/qsa_two_pass_parity.cpp #1182
- src/poly/cpu_experts.cpp #1183
- src/poly/engine.hpp #1184
- src/poly/prefill_q8_gemm.cu #1185
- src/poly/qwen4_loop.hpp #1186
- src/program/generate.cpp #1187
- src/qwen35/q36_engine.cu #1188
- sycl/include/dpct #1189
- sycl/include/dpct #1190
- sycl/include/strata #1191
- sycl/include/strata #1192
- sycl/include/strata #1193
- sycl/src/core #1194
- sycl/src/program #1195
- tests/cuda/prefill_expert_paths_bench.cpp #1196
- tests/cuda/prefill_expert_paths_bench.cpp #1197
- tests/hip/prefill_wmma_gemm_parity.cpp #1198
- tests/platform/aux_cpus_test.cpp #1199
- tests/prefill/bench_blob_layout.hpp #1200
- third_party/strata-llama/ggml #1201
- third_party/strata-llama/src #1202
- third_party/strata-llama/src #1203
- third_party/strata-llama/tools #1204
- third_party/strata-llama/vendor #1205
- sycl/include/dpct #1206
- third_party/strata-llama/ggml #1207
- tests/cuda/prefill_expert_paths_bench.cpp #1208
- metal/src/engine #1209
- include/strata/core #1210
- include/strata/prefill #1211
- include/strata/quant #1212
- sycl/include/dpct #1213
- third_party/strata-llama/vendor #1214
- metal/src/engine #1215
- metal/src/moe_tiles.h #1216
- metal/src/poly #1217
- metal/src/poly #1218
- src/core/dflash2.cpp #1219
- src/core/verify.cpp #1220
- src/hy4flash/metal #1221
- src/image/png #1222
- src/image/te #1223
- src/kernels/batch_rows_parity.cpp #1224
- src/kernels/cuda #1225
- src/kernels/cuda #1226
- src/ngram/ple_reader.cpp #1227
- src/poly/dflash2_poly.hpp #1228
- src/poly/ggml_cuda_host.cu #1229
- src/poly/guesses_test.cpp #1230
- src/poly/inkling2_kernels.hpp #1231
- src/poly/mmq_own.cu #1232
- src/poly/qwen4_loop.hpp #1233
- src/poly/sparse_logits.hpp #1234
- src/poly/wide_cap_test.cpp #1235
- src/poly/win_direct_io.cpp #1236
- src/prefill/gdn_harness.cu #1237
- src/spec/suffix_drafter_test.cpp #1238
- src/split/src #1239
- src/split/tools #1240
- sycl/include/dpct #1241
- sycl/include/strata #1242
- sycl/src/core #1243
- sycl/src/core #1244
- sycl/src/core #1245
- sycl/src/kernels #1246
- tests/cuda/prefill_expert_paths_bench.cpp #1247
- tests/cuda/prefill_fused_q36_test.cpp #1248
- tests/prefill/qsa_two_pass_test.cpp #1249
- third_party/strata-llama/ggml #1250
- third_party/strata-llama/src #1251
- third_party/strata-llama/src #1252
- third_party/strata-llama/src #1253
- third_party/strata-llama/src #1254
- third_party/strata-llama/src #1255
- third_party/strata-llama/src #1256
- third_party/strata-llama/src #1257
- third_party/strata-llama/src #1258
- third_party/strata-llama/tools #1259
- misc #1260
- include/strata/core #1261
- include/strata/core #1262
- include/strata/core #1263
- include/strata/core #1264
- include/strata/core #1265
- include/strata/core #1266
- include/strata/core #1267
- include/strata/kernels #1268
- include/strata/prefill #1269
- include/strata/qwen35 #1270
- metal/poly_tests/inkling_parity.cpp #1271
- metal/poly_tests/qwen4_gr_fused_metal_test.cpp #1272
- metal/src/engine #1273
- metal/src/poly #1274
- metal/src/poly #1275
- metal/src/poly #1276
- src/poly/q35_scratch_arena_test.cpp #1277
- metal/tests/gemv_parity.cpp #1278
- metal/tests/gr2_parity.cpp #1279
- metal/tests/token_chain.cpp #1280
- src/core/weights.cpp #1281
- src/hy4flash/metal #1282
- src/hy4flash/metal #1283
- src/hy4flash/run #1284
- src/hy4flash/run #1285
- src/hy4flash/run #1286
- src/image/vae #1287
- src/kernels/cuda #1288
- src/kernels/cuda #1289
- src/kernels/native_dense_types_parity.cpp #1290
- src/kernels/quantize_act_parity.cpp #1291
- src/kernels/route_prior_parity.cu #1292
- src/kernels/spec_verify_parity.cpp #1293
- src/poly/engine.hpp #1294
- src/poly/sink_attend_test.cu #1295
- src/poly/sparse_logits.hpp #1296
- src/prefill/kernels.cu #1297
- src/split/src #1298
- src/split/src #1299
- sycl/include/dpct #1300
- sycl/include/dpct #1301
- sycl/include/strata #1302
- sycl/include/strata #1303
- sycl/include/strata #1304
- sycl/src/core #1305
- sycl/src/prefill #1306
- sycl/src/prefill #1307
- tests/cuda/prefill_fused_iq_test.cpp #1308
- tests/cuda/prefill_fused_q36_test.cpp #1309
- tests/hip/intrinsics.cpp #1310
- third_party/strata-llama/include #1311
- third_party/strata-llama/src #1312
- third_party/strata-llama/src #1313
- third_party/strata-llama/src #1314
- third_party/strata-llama/src #1315
- third_party/strata-llama/src #1316
- third_party/strata-llama/src #1317
- third_party/strata-llama/src #1318
- third_party/strata-llama/tools #1319
- sycl/include/dpct #1320
- third_party/strata-llama/vendor #1321
- sycl/include/dpct #1322
- include/strata/core #1323
- include/strata/core #1324
- include/strata/kernels #1325
- include/strata/kernels #1326
- include/strata/prefill #1327
- include/strata/prefill #1328
- tests/prefill/timer_marks_test.cpp #1329
- include/strata/program #1330
- src/qwen35/sampling_test.cpp #1331
- src/poly/guesses.hpp #1332
- metal/src/engine #1333
- metal/src/poly #1334
- metal/src/poly #1335
- metal/tests/moe_mm_parity.cpp #1336
- metal/tests/prompt_chain.cpp #1337
- src/core/verify.cpp #1338
- src/hy4flash/metal #1339
- src/hy4flash/run #1340
- src/image/dit #1341
- src/kernels/cpu #1342
- src/kernels/cuda #1343
- src/kernels/dequant_wide_parity.cpp #1344
- src/kernels/hip #1345
- src/kernels/hip #1346
- src/kernels/hip #1347
- src/poly/conv_disk_writer.hpp #1348
- src/poly/conversation_disk_store.cpp #1349
- src/poly/ctrl_fast_test.cu #1350
- src/poly/dflash2_poly.cu #1351
- src/poly/draft_race_test.cpp #1352
- src/poly/engine.hpp #1353
- src/poly/engine.hpp #1354
- src/poly/inkling2.cu #1355
- src/poly/sparse_logits.hpp #1356
- src/poly/spill.cpp #1357
- src/poly/split_elastic_test.cpp #1358
- src/prefill/gdn_rec_parity.cu #1359
- sycl/include/dpct #1360
- sycl/include/dpct #1361
- sycl/include/dpct #1362
- sycl/include/dpct #1363
- sycl/include/dpct #1364
- sycl/include/dpct #1365
- sycl/include/poly_compat #1366
- sycl/include/strata #1367
- sycl/src/kernels #1368
- sycl/src/kernels #1369
- sycl/src/prefill #1370
- tests/cuda/prefill_fused_q36_test.cpp #1371
- tests/prefill/equal_cut_rule_test.cpp #1372
- tests/prefill/routed_stream_test.cpp #1373
- third_party/strata-llama/src #1374
- third_party/strata-llama/src #1375
- third_party/strata-llama/tools #1376
- src/quant/arm #1377
- include/strata/core #1378
- include/strata/prefill #1379
- include/strata/prefill #1380
- include/strata/prefill #1381
- metal/kernels/rt_bench.metal #1382
- metal/poly_tests/qwen4_ple_embed_parity.cpp #1383
- metal/poly_tests/repack_parity.cpp #1384
- metal/poly_tests/slot_cache_protocol_test.py #1385
- metal/src/engine #1387
- metal/src/poly #1388
- metal/src/poly #1389
- metal/src/poly #1390
- metal/src/poly #1391
- metal/tools/q36_host.py #1392
- sycl/include/dpct #1393
- misc #1394
- src/hy4flash/metal #1395
- src/hy4flash/metal #1396
- src/hy4flash/metal #1397
- src/hy4flash/metal #1398
- src/hy4flash/run #1399
- src/hy4flash/run #1400
- src/hy4flash/sycl #1401
- src/kernels/cpu #1402
- src/kernels/cuda #1403
- src/kernels/cuda #1404
- src/kernels/cvec_parity.cpp #1405
- src/kernels/qsa_scores_parity.cpp #1406
- src/poly/dflash2_poly.cu #1407
- src/poly/engine.hpp #1408
- src/poly/qwen4_kernels.hpp #1409
- src/poly/qwen4_kernels.hpp #1410
- src/poly/shortconv_test.cu #1411
- src/poly/sparse_logits.hpp #1412
- src/poly/sparse_logits.hpp #1413
- src/poly/win_direct_io.hpp #1414
- src/prefill/gemm_w16_parity.cu #1415
- src/prefill/moe_fused_iq.cu #1416
- src/prefill/prefill.cpp #1417
- src/program/generate.cpp #1418
- src/qwen35/q36_engine.cu #1419
- sycl/poly_tests/mmq_test.cpp #1420
- sycl/poly_tests/mmvq_test.cpp #1421
- sycl/src/kernels #1422
- sycl/src/prefill #1423
- tests/gdn/gdn_fixture.hpp #1424
- third_party/strata-llama/ggml #1425
- third_party/strata-llama/include #1426
- misc #1427
- include/strata/core #1428
- include/strata/kernels #1429
- include/strata/prefill #1430
- include/strata/prefill #1431
- include/strata/prefill #1432
- third_party/strata-llama/src #1433
- metal/src/engine #1434
- metal/src/gguf_lite.cpp #1435
- metal/src/poly #1436
- metal/tests/df2_bench.cpp #1438
- metal/tests/moe_mm_parity.cpp #1439
- metal/tests/prompt_chain.cpp #1440
- src/core/conversation_buffer_pool_test.cpp #1441
- src/core/conversation_ckpt_race_test.cpp #1442
- src/core/conversation_trace.hpp #1443
- src/core/remote_experts.cpp #1444
- src/hy4flash/run #1445
- src/kernels/cuda #1446
- src/kernels/mmvq_il_parity.cpp #1447
- src/poly/conversation_disk_store.cpp #1448
- src/poly/conversations_test.cpp #1449
- src/poly/dflash2_poly_test.cu #1450
- src/poly/engine.hpp #1451
- src/poly/engine.cpp #1452
- src/poly/prefill_slice_test.cpp #1453
- src/poly/sparse_logits_test.cpp #1454
- src/poly/win_direct_io.hpp #1455
- src/prefill/gemm_mxfp8.cuh #1457
- src/program/generate.cpp #1458
- sycl/include/dpct #1459
- sycl/include/strata #1460
- sycl/src/kernels #1461
- sycl/src/poly #1462
- sycl/src/poly #1463
- sycl/src/poly #1464
- sycl/src/poly #1465
- sycl/src/prefill #1466
- tests/cuda/hc_q8_stream_test.cu #1467
- tests/cuda/prefill_expert_paths_bench.cpp #1468
- tests/hip/gdn_chunked.cpp #1469
- tests/prefill/tuning_header_arch_family_test.cpp #1470
- third_party/strata-ggml/ggml #1471
- third_party/strata-llama/include #1472
- third_party/strata-llama/tools #1473
- third_party/strata-llama/tools #1474
- third_party/strata-llama/vendor #1475
- third_party/strata-llama/vendor #1476
- third_party/strata-llama/vendor #1477
- third_party/strata-llama/vendor #1478
- third_party/zstd-dec/common #1479
- src/program/generate.cpp #1480
- metal/src/resource_path.h #1481
- include/strata/core #1482
- include/strata/core #1483
- include/strata/core #1484
- include/strata/core #1485
- include/strata/kernels #1486
- include/strata/quant #1487
- sycl/include/dpct #1488
- metal/include/strata #1489
- metal/src/engine #1490
- metal/src/engine #1491
- metal/src/engine #1492
- metal/src/engine #1493
- metal/src/engine #1494
- metal/src/engine #1495
- metal/src/gpu #1496
- metal/src/poly #1497
- metal/src/poly #1498
- metal/src/poly #1499
- metal/src/poly #1500
- metal/src/poly #1501
- metal/tests/fuse_parity.cpp #1502
- metal/tests/fuse_parity.cpp #1503
- metal/tests/gdn_chunk_bench.cpp #1504
- metal/tests/gdn_layer_bench.cpp #1505
- metal/tests/gdn_parity.cpp #1506
- metal/tests/gdn_prompt_parity.cpp #1507
- metal/tests/gdn_prompt_parity.cpp #1508
- metal/tests/gemv_parity.cpp #1509
- metal/tests/gr2_parity.cpp #1510
- metal/tests/gr_parity.cpp #1511
- metal/tests/gr_parity.cpp #1512
- metal/tests/mma_parity.cpp #1513
- metal/tests/pair_parity.cpp #1514
- metal/tests/prompt_chain.cpp #1515
- metal/tests/prompt_chain.cpp #1516
- metal/tests/prompt_chain.cpp #1517
- metal/tests/prompt_chain.cpp #1518
- metal/tests/prompt_parity.cpp #1519
- metal/tests/token_chain.cpp #1520
- metal/tests/token_chain.cpp #1521
- metal/tests/token_chain.cpp #1522
- src/core/layer.cpp #1523
- src/core/peer_experts.cpp #1524
- src/core/pinned.cu #1525
- src/kernels/cpu #1526
- src/kernels/cuda #1527
- src/kernels/cuda #1528
- src/kernels/expdec_bench.cpp #1529
- src/kernels/mmvq_il_parity.cpp #1530
- src/poly/defer_test.cu #1531
- src/poly/dense_tc.cu #1532
- src/poly/engine.hpp #1533
- src/poly/hip_split_attend.cuh #1534
- src/poly/qwen4_loop.hpp #1535
- src/poly/qwen4_loop.hpp #1536
- src/poly/wide_mmvq.cu #1537
- src/poly/win_direct_io.cpp #1538
- src/prefill/gemm_dequant_side_parity.cu #1539
- src/prefill/gemm_mxfp8.cuh #1540
- src/program/generate.cpp #1541
- src/program/generate.cpp #1542
- src/split/tools #1543
- tests/hip/gdn_stage_bench.cpp #1544
- sycl/include/private_mtp_demand.hpp #1545
- sycl/include/strata #1546
- sycl/poly_tests/q4small_test.cpp #1547
- sycl/probe/fp64_cost.cpp #1548
- sycl/src/core #1549
- sycl/src/core #1550
- sycl/src/kernels #1551
- sycl/src/kernels #1552
- sycl/src/poly #1553
- sycl/src/poly #1554
- sycl/src/poly #1555
- sycl/src/prefill #1556
- tests/core/run_manifest_test.cpp #1557
- tests/cuda/prefill_fused_iq_test.cpp #1558
- tests/gdn/gdn_fixture.hpp #1559
- tests/hip/prefill_wmma_gemm_parity.cpp #1560
- tests/prefill/tuning_header_arch_family_test.cpp #1561
- third_party/strata-llama/ggml #1562
- third_party/strata-llama/ggml #1563
- third_party/strata-llama/include #1564
- third_party/strata-llama/include #1565
- misc #1566
- third_party/strata-llama/tools #1567
- third_party/strata-llama/vendor #1568
- third_party/zstd-dec/common #1569
- include/strata/core #1570
- include/strata/core #1571
- include/strata/core #1572
- include/strata/core #1573
- include/strata/core #1574
- include/strata/kernels #1575
- include/strata/kernels #1576
- include/strata/prefill #1577
- src/prefill/warm_policy_test.cpp #1578
- include/strata/spec #1579
- include/strata/spec #1580
- sycl/include/dpct #1581
- metal/include/strata #1582
- metal/kernels/gridbar.metal #1583
- metal/src/engine #1584
- metal/src/poly #1585
- metal/src/poly #1586
- metal/src/poly #1587
- metal/tests/df2_bench.cpp #1588
- metal/tests/df2_bench.cpp #1589
- metal/tests/df2_bench.cpp #1590
- metal/tests/gemv_parity.cpp #1591
- metal/tests/mma_parity.cpp #1592
- metal/tests/prompt_chain.cpp #1593
- metal/tests/qsa_parity.cpp #1594
- metal/tests/qsa_prompt_parity.cpp #1595
- metal/tests/token_chain.cpp #1596
- sycl/include/dpct #1597
- src/core/conversation_split_failure_test.cpp #1598
- src/core/remote_experts.cpp #1599
- src/hy4flash/metal #1600
- src/hy4flash/metal #1601
- src/hy4flash/metal #1602
- src/hy4flash/metal #1603
- src/hy4flash/metal #1604
- src/hy4flash/run #1605
- src/hy4flash/sycl #1606
- misc #1607
- src/kernels/cuda #1608
- src/kernels/cuda #1609
- src/kernels/cuda #1610
- src/kernels/cuda #1611
- src/kernels/cuda #1612
- src/kernels/cuda #1613
- src/kernels/cuda #1614
- src/kernels/q8_gemv_bench.cpp #1615
- src/poly/basinkv.hpp #1616
- src/poly/basinkv.cu #1617
- src/poly/checkpoint_dtype.hpp #1618
- src/poly/conversation_disk_store.cpp #1619
- src/poly/cpu_experts_sme.cpp #1620
- src/poly/engine.hpp #1622
- src/poly/gdn_mma_control_test.cpp #1623
- src/prefill/gemm_bf16_parity.cu #1624
- src/prefill/gemm_w16_parity.cu #1625
- src/prefill/moe_fused_iq.cu #1626
- src/prefill/moe_fused_iq.cu #1627
- src/prefill/prefill.cpp #1628
- src/program/generate.cpp #1629
- src/split/src #1630
- sycl/include/dpct #1631
- sycl/include/dpct #1632
- sycl/include/strata #1633
- sycl/src/core #1634
- sycl/src/kernels #1635
- sycl/src/ngram #1636
- sycl/src/poly #1637
- sycl/src/poly #1638
- sycl/src/poly #1639
- sycl/src/prefill #1640
- sycl/src/prefill #1641
- misc #1642
- third_party/strata-llama/ggml #1643
- third_party/strata-llama/ggml #1644
- third_party/zstd-dec/common #1645
- third_party/zstd-dec/common #1646
- third_party/strata-gguf-py/converter #1647
- bench/micro/cuda_callback_affinity.cpp #1648
- include/strata/core #1649
- include/strata/core #1650
- include/strata/core #1651
- include/strata/core #1652
- include/strata/core #1653
- include/strata/core #1654
- include/strata/kernels #1655
- include/strata/kernels #1656
- include/strata/platform #1657
- include/strata/prefill #1658
- include/strata/prefill #1659
- metal/include/strata #1660
- metal/poly_tests/memory_test.cpp #1661
- metal/poly_tests/nvfp4_parity.cpp #1662
- metal/probe/mtl_probe.cpp #1663
- metal/probe/mtl_probe.cpp #1664
- metal/src/engine #1665
- metal/src/engine #1666
- metal/src/engine #1667
- metal/src/poly #1668
- metal/src/poly #1669
- metal/src/poly #1670
- metal/src/poly #1671
- metal/tests/dense_mm_parity.cpp #1672
- metal/tests/dense_mm_parity.cpp #1673
- metal/tests/df2_bench.cpp #1674
- metal/tests/fuse_parity.cpp #1675
- metal/tests/fuse_parity.cpp #1676
- metal/tests/gdn_layer_bench.cpp #1677
- metal/tests/gdn_layer_bench.cpp #1678
- metal/tests/gdn_parity.cpp #1679
- metal/tests/gr2_parity.cpp #1680
- metal/tests/prompt_chain.cpp #1681
- metal/tests/prompt_chain.cpp #1682
- metal/tests/prompt_chain.cpp #1683
- metal/tests/prompt_parity.cpp #1684
- metal/tests/prompt_parity.cpp #1685
- metal/tests/prompt_parity.cpp #1686
- metal/tests/qsa_parity.cpp #1687
- metal/tests/runtime_hello.cpp #1688
- metal/tests/token_chain.cpp #1689
- metal/tests/token_chain.cpp #1690
- sycl/include/dpct #1691
- sycl/include/dpct #1692
- src/core/adapt_async_default_test.cpp #1693
- src/core/conversation_memory.cpp #1694
- src/core/native_head.cpp #1695
- src/core/pinned_alias_test.cpp #1696
- src/hy4flash/run #1697
- src/image/vae #1698
- src/kernels/bf16_bits_test.cpp #1699
- src/kernels/cpu #1700
- src/kernels/cuda #1701
- src/kernels/cuda #1702
- src/kernels/cuda #1703
- src/poly/conversation_disk_store.cpp #1704
- src/poly/cpu_experts_sme.hpp #1705
- src/poly/cpu_experts_sme.cpp #1706
- src/poly/dflash2_poly.cu #1707
- src/poly/dflash2_poly_test.cu #1708
- src/poly/engine.hpp #1709
- src/poly/engine.hpp #1710
- src/poly/engine.hpp #1711
- src/poly/engine.hpp #1712
- src/poly/qwen4_kernels.hpp #1713
- src/poly/qwen4_loop.hpp #1714
- misc #1715
- src/prefill/gemm_f32_parity.cu #1716
- src/program/generate.cpp #1717
- src/program/generate.cpp #1718
- src/qwen35/q36_engine.cu #1719
- src/split/src #1720
- src/split/src #1721
- src/split/tools #1722
- sycl/include/dpct #1723
- sycl/include/dpct #1724
- sycl/include/dpct #1725
- sycl/include/poly_compat #1726
- sycl/include/strata #1727
- sycl/src/core #1728
- sycl/src/core #1729
- sycl/src/poly #1730
- sycl/src/poly #1731
- sycl/src/poly #1732
- sycl/src/poly #1733
- sycl/src/poly #1734
- sycl/src/poly #1735
- tests/cuda/prefill_fused_iq_test.cpp #1736
- tests/cuda/prefill_fused_q36_test.cpp #1737
- tests/hip/mapped_alias.cpp #1738
- tests/hip/prefill_hipblaslt_gemm.cpp #1739
- tests/hip/prefill_rocblas_gemm.cpp #1740
- tests/tp/nccl_runtime_test.cpp #1742
- third_party/strata-ggml/ggml #1743
- third_party/strata-llama/ggml #1744
- third_party/strata-llama/ggml #1745
- third_party/strata-llama/tools #1746
- third_party/strata-llama/tools #1747
- third_party/strata-llama/tools #1748
- src/prefill/gemm_mxfp8.cuh #1749
- include/strata/core #1751
- include/strata/core #1752
- misc #1753
- include/strata/kernels #1755
- include/strata/kernels #1756
- include/strata/kernels #1757
- include/strata/platform #1758
- include/strata/prefill #1759
- include/strata/prefill #1760
- include/strata/prefill #1761
- include/strata/prefill #1762
- metal/include/strata #1763
- metal/probe/mtl_probe.cpp #1764
- metal/src/engine #1765
- metal/src/mtl_rt.h #1767
- metal/src/poly #1768
- metal/src/poly #1769
- metal/src/poly #1770
- metal/tests/df2_bench.cpp #1771
- metal/tests/mm_bench.cpp #1772
- metal/tests/mm_i8_bench.cpp #1773
- metal/tests/runtime_hello.cpp #1774
- src/core/concurrent_main.cpp #1775
- src/core/dflash2_q4_parity.cpp #1776
- src/core/remote_expert_opt.cu #1777
- src/hy4flash/metal #1778
- src/hy4flash/metal #1779
- src/hy4flash/run #1780
- src/hy4flash/sycl #1781
- src/kernels/cpu #1782
- src/kernels/cpu #1783
- src/kernels/cpu #1784
- src/kernels/cuda #1785
- src/kernels/cuda #1786
- src/kernels/cuda #1787
- src/kernels/cuda #1788
- src/kernels/cuda #1789
- src/kernels/cuda #1790
- src/kernels/cuda #1791
- src/kernels/cuda #1792
- src/kernels/cuda #1793
- src/kernels/cuda #1794
- src/kernels/cuda #1795
- src/kernels/cuda #1796
- src/kernels/cuda #1797
- src/kernels/q8_gemv_bench.cpp #1798
- src/poly/bell_test.cu #1799
- src/poly/conv_disk_writer.hpp #1800
- src/poly/conversation_disk_store.cpp #1801
- src/poly/defer_test.cu #1802
- src/poly/engine.hpp #1803
- src/poly/engine.hpp #1804
- src/poly/engine.hpp #1805
- src/poly/expert_card.cpp #1806
- src/poly/hip_prefill_gemm.cuh #1807
- src/poly/sparse_logits.hpp #1808
- src/poly/sparse_logits.hpp #1809
- src/prefill/prefill.cpp #1810
- src/qwen35/q36_engine.cu #1811
- src/split/src #1812
- src/split/tools #1813
- sycl/include/dpct #1814
- sycl/include/strata #1815
- sycl/include/strata #1816
- sycl/include/strata #1817
- sycl/src/core #1818
- sycl/src/core #1819
- misc #1820
- sycl/src/core #1821
- sycl/src/kernels #1822
- sycl/src/prefill #1823
- sycl/src/prefill #1824
- sycl/tools/build.sh #1825
- tests/cuda/prefill_fused_iq_test.cpp #1826
- tests/hip/gemm_f16_io_parity.cpp #1827
- tests/hip/prefill_gemm.cpp #1828
- third_party/strata-llama/include #1829
- third_party/strata-llama/include #1830
- third_party/strata-llama/include #1831
- third_party/strata-llama/include #1832
- third_party/strata-llama/src #1833
- third_party/strata-llama/src #1834
- third_party/strata-llama/src #1835
- third_party/strata-llama/tools #1836
- third_party/strata-llama/tools #1837
- third_party/strata-llama/tools #1838
- misc #1839
- include/strata/poly #1842
- include/strata/poly #1843
- metal/src/poly #1845
- metal/src/poly #1846
- metal/src/poly #1847
- metal/src/poly #1848
- metal/src/poly #1849
- metal/tests/df2_bench.cpp #1850
- metal/tests/df2_bench.cpp #1851
- metal/tests/gyro_parity.sh #1852
- metal/tests/prompt_chain.cpp #1853
- metal/tests/token_chain.cpp #1854
- src/core/conversation_snapshot_test.cpp #1855
- src/core/overlap_main.cpp #1856
- src/hy4flash/metal #1857
- src/hy4flash/metal #1858
- src/hy4flash/metal #1859
- src/hy4flash/metal #1860
- misc #1861
- src/hy4flash/run #1862
- src/kernels/ngram.cpp #1863
- src/poly/moe_mxfp8.cu #1864
- src/poly/moe_mxfp8.cu #1865
- src/poly/multi_seg_batch_test.cu #1866
- src/poly/prefill_q8_gemm.cu #1867
- src/poly/qwen4_gr_fused.hpp #1868
- src/poly/qwen4_kernels.hpp #1869
- src/split/src #1870
- sycl/include/dpct #1871
- sycl/include/dpct #1872
- sycl/include/dpct #1873
- sycl/include/dpct #1874
- sycl/include/dpct #1875
- sycl/include/strata #1876
- misc #1877
- sycl/serve/strata-sycl.sh #1878
- sycl/src/core #1879
- sycl/tools/migrate.sh #1880
- tests/cuda/prefill_fused_iq_test.cpp #1881
- tests/prefill/qsa_two_pass_test.cpp #1882
- tests/prefill/routed_stream_test.cpp #1883
- third_party/strata-llama/ggml #1884
- third_party/strata-llama/ggml #1885
- misc #1886
- third_party/strata-llama/include #1887
- third_party/strata-llama/include #1888
- third_party/strata-llama/include #1889
- third_party/strata-llama/src #1890
- third_party/strata-llama/tools #1891
- third_party/strata-llama/tools #1892
- include/strata/core #1894
- include/strata/core #1899
- include/strata/core #1900
- misc #1901
- misc #1902
- misc #1903
- misc #1904
- metal/src/poly #1905
- metal/src/poly #1906
- metal/src/poly #1907
- metal/src/poly #1908
- metal/src/poly #1909
- metal/src/poly #1910
- metal/src/poly #1911
- metal/src/poly #1912
- metal/src/poly #1913
- metal/src/poly #1914
- metal/tools/gen_grids.sh #1915
- spark/build_engine.sh #1916
- src/hy4flash/metal #1917
- src/hy4flash/metal #1918
- src/hy4flash/sycl #1919
- sycl/include/dpct #1920
- sycl/include/dpct #1921
- sycl/include/dpct #1922
- sycl/src/prefill #1924
- sycl/tools/get-cuda-headers.sh #1925
- sycl/tools/normalize.sh #1926
- sycl/tools/test_prompt_deadlock.sh #1927
- tests/quant/check_no_ggml.sh #1928
- tests/quant/make_golden.sh #1929
- tests/quant/run_oracle.sh #1930
- third_party/strata-gguf-py/pyproject.toml #1939

## God Nodes (most connected - your core abstractions)
1. `Engine` - 1211 edges
2. `ma_result` - 1009 edges
3. `__dpct_inline__()` - 834 edges
4. `ma_uint64` - 670 edges
5. `ma_uint32` - 588 edges
6. `Qwen4` - 547 edges
7. `memcpy()` - 492 edges
8. `Verifier` - 461 edges
9. `__half2float()` - 428 edges
10. `Window` - 386 edges

## Surprising Connections (you probably didn't know these)
- `swilu_legacy_kernel()` --calls--> `exp`  [INFERRED]
  bench/micro/fusions_parity.cu → src/poly/guesses.hpp
- `swilu_fast_kernel()` --calls--> `__expf()`  [INFERRED]
  bench/micro/fusions_parity.cu → metal/include/metal_compat/cuda_device_builtins.h
- `swilu_native_kernel()` --calls--> `__expf()`  [INFERRED]
  bench/micro/fusions_parity.cu → metal/include/metal_compat/cuda_device_builtins.h
- `namespace()` --calls--> `test`  [INFERRED]
  third_party/strata-llama/vendor/nlohmann/json.hpp → include/strata/kernels/cpu/pool.hpp
- `Prefill::run_impl()` --calls--> `stop_at_chunk`  [INFERRED]
  src/prefill/prefill.cpp → include/strata/prefill/prefill.hpp

## Import Cycles
- None detected.

## Communities (1942 total, 133 thin omitted)

### Community 0 - "llama.cpp Graph Context"
Cohesion: 0.00
Nodes (447): llama_adapter_loras, llm_graph_context, arch, attn_factor, backend_cpu, beta_fast, beta_slow, cross (+439 more)

### Community 1 - "SYCL Kernel Utilities"
Cohesion: 0.01
Nodes (377): take_pending_cuda_error(), MmvqIds, MmvqSlots, block_q4_0, d, qs, GgufFile, KvHostPools (+369 more)

### Community 2 - "CUDA Core Runtime"
Cohesion: 0.01
Nodes (323): check(), main(), host_ram_soft_floor(), saturating_add_u64(), NativeHead, ExpertLayout, LoadStats, ExpertSource (+315 more)

### Community 3 - "Poly Engine Class"
Cohesion: 0.00
Nodes (589): ColdLutLayer, ColdLutMapping, Engine, accept_ema_, again_, ahead_dev_, ahead_ms_, ahead_pos_ (+581 more)

### Community 4 - "SYCL Native Expert Layout"
Cohesion: 0.01
Nodes (556): NativeExpertLayout, bytes, d_row, d_signs, d_type, down_off, gu_nib, gu_row (+548 more)

### Community 5 - "GGUF Metadata Readers"
Cohesion: 0.01
Nodes (366): llama_kv_cache::llama_kv_cache(), llama_files, llama_model::print_info(), llama_meta_device_get_split_state(), tn, llama_rope_scaling_type_name(), ArrayInfo, data (+358 more)

### Community 6 - "Qwen4 Metal Toggles"
Cohesion: 0.00
Nodes (370): q4_is_apple10(), q4_metal_fused_epilogue_enabled(), q4_metal_gr_fused_enabled(), q4_metal_parallel_waves_enabled(), metal_planar_q8_is_registered(), metal_planar_q8_registry_active(), DmtpConfAdapt, base (+362 more)

### Community 7 - "miniaudio CoreAudio"
Cohesion: 0.01
Nodes (523): poll, EMSCRIPTEN_KEEPALIVE ma_device__on_notification_unlocked(), EMSCRIPTEN_KEEPALIVE ma_device_process_pcm_frames_capture__webaudio(), EMSCRIPTEN_KEEPALIVE ma_device_process_pcm_frames_playback__webaudio(), EMSCRIPTEN_KEEPALIVE ma_free_emscripten(), ma_add_native_data_format_to_device_info_from_WAVEFORMATEX(), ma_allocation_callbacks_init_copy(), ma_allocation_callbacks_init_default() (+515 more)

### Community 8 - "llama.cpp KV Cache Context"
Cohesion: 0.01
Nodes (327): ggml_backend_tensor_set(), ggml_graph_reset(), llama_context::get_gf_res_prev(), llama_context::get_gf_res_reserve(), llama_cparams, auto_fa, auto_fgdn, auto_fhc (+319 more)

### Community 9 - "miniaudio Backends"
Cohesion: 0.01
Nodes (516): ma_AAudioStream_t, ma_AAudioStreamBuilder_t, ma_atomic_exchange_explicit_f32(), ma_atomic_load_explicit_32(), ma_atomic_load_explicit_f32(), ma_atomic_vec3f, ma_atomic_vec3f_get(), ma_atomic_vec3f_init() (+508 more)

### Community 10 - "ggml SYCL Buffers"
Cohesion: 0.01
Nodes (465): ggml_is_empty(), ggml_is_permuted(), ggml_is_transposed(), bin_bcast_sycl, ggml_sycl_add(), ggml_sycl_div(), ggml_sycl_mul(), ggml_sycl_op_add() (+457 more)

### Community 11 - "miniaudio Win32 Types"
Cohesion: 0.01
Nodes (484): BOOL, float32x4_t ma_mix_f32_fast__neon(), ma_atomic_compare_and_swap_16(), ma_atomic_compare_and_swap_32(), ma_atomic_compare_and_swap_64(), ma_atomic_compare_and_swap_f32(), ma_atomic_compare_and_swap_f64(), ma_atomic_compare_and_swap_ptr() (+476 more)

### Community 12 - "miniaudio Decoder Notify"
Cohesion: 0.01
Nodes (481): decode_audio_from_buf(), ma_async_notification_event_init(), ma_async_notification_event__on_signal(), ma_async_notification_event_signal(), ma_async_notification_event_uninit(), ma_async_notification_event_wait(), ma_async_notification_poll_init(), ma_async_notification_poll_is_signalled() (+473 more)

### Community 13 - "Metal MTP Draft Engine"
Cohesion: 0.01
Nodes (123): mtp_draft_head_row_cap(), spec_gate_pick(), spec_min_temp(), spec_pick(), spec_sample(), spec_verify_row(), SpecP, id (+115 more)

### Community 14 - "CUDA IQ Quant Kernels"
Cohesion: 0.01
Nodes (400): gfx_arch_is_gfx12_wmma(), accumulator, check(), check_gguf(), col_major, d_qk(), dequant_flat_kernel(), DotG (+392 more)

### Community 15 - "Metal Memory Growth Tests"
Cohesion: 0.01
Nodes (113): BatchMtpGateEngine, cfg, Config, batch, batch_mtp_max_seqs, batch_mtp_min_hit, batch_mtp_mode, can_batch_mtp (+105 more)

### Community 16 - "ggml CUDA Backend Pool"
Cohesion: 0.01
Nodes (264): ggml_backend_cuda_context::new_pool_for_device(), ggml_backend_buffer_get_usage(), ggml_get_n_tasks(), ggml_cuda_op_acc(), ggml_cuda_op_add_id(), ggml_cuda_op_arange(), ggml_cuda_argmax(), argsort_f32_i32_cuda_bitonic() (+256 more)

### Community 17 - "ggml HIP MUSA Compat"
Cohesion: 0.01
Nodes (326): __frcp_rn(), k_bin_bcast(), k_bin_bcast_unravel(), k_repeat_back(), ampere_mma_available(), any_cuda_graph_enabled(), bf16_mma_hardware_available(), block_reduce() (+318 more)

### Community 18 - "SYCL Intel Matrix Kernels"
Cohesion: 0.01
Nodes (359): L(), b60_single_actor_requested(), b60_mtp_q8_cache_requested(), bit_select(), bit_select_add_xor(), bit_select_impl(), iq4_lut4_swar(), q8_1_finite() (+351 more)

### Community 19 - "ggml Tensor Ops API"
Cohesion: 0.02
Nodes (272): ggml_add1_or_set(), ggml_add_or_set(), ggml_arange(), ggml_argmax(), ggml_argsort(), ggml_argsort_top_k(), ggml_build_forward_select(), ggml_cast() (+264 more)

### Community 20 - "llama.cpp Graph Builders"
Cohesion: 0.03
Nodes (222): ggml_add(), ggml_build_forward_expand(), ggml_cpy(), ggml_element_size(), ggml_get_rows(), ggml_lightning_indexer(), ggml_mul(), ggml_rope_ext() (+214 more)

### Community 21 - "strata-ggml Public API"
Cohesion: 0.01
Nodes (378): ggml_get_n_tasks(), ggml_fwht_load(), ggml_abort(), ggml_abs(), ggml_abs_inplace(), ggml_acc(), ggml_acc_impl(), ggml_acc_inplace() (+370 more)

### Community 22 - "ggml BLAS Backend"
Cohesion: 0.02
Nodes (371): dequant_q8_K_kernel(), memcpy(), ggml_backend_blas_device_supports_op(), ggml_backend_blas_mul_mat(), get_thread_range(), ggml_backend_cpu_device_supports_op(), ggml_barrier(), ggml_compute_forward() (+363 more)

### Community 23 - "Inkling2 Qwen4 CUDA Kernels"
Cohesion: 0.01
Nodes (380): pdl_trigger(), pdl_wait(), __fadd_rn(), __fmaf_rn(), __fmul_rn(), __fsqrt_rn(), embedding_gather_kernel(), bf16_f32_mmvf_kernel() (+372 more)

### Community 24 - "miniaudio dr_libs SIMD"
Cohesion: 0.02
Nodes (375): ma_allocation_callbacks, ma_allocation_callbacks ma_dr_wav_copy_allocation_callbacks_or_defaults(), ma_apply_volume_factor_pcm_frames_s16(), ma_apply_volume_factor_s16(), ma_apply_volume_factor_s24(), ma_apply_volume_factor_s32(), ma_apply_volume_unclipped_f32(), ma_apply_volume_unclipped_s16() (+367 more)

### Community 25 - "Strata Core Session State"
Cohesion: 0.01
Nodes (303): NativeHead, Verifier, adapt_gate_, all_resident_, always_publish_, ar_off_, arena_, arena_b_ (+295 more)

### Community 26 - "miniaudio Converters"
Cohesion: 0.01
Nodes (370): ma_aligned_free(), ma_aligned_malloc(), ma_allocate_AudioBufferList__coreaudio(), ma_apply_volume_factor_f32(), ma_apply_volume_factor_pcm_frames(), ma_apply_volume_factor_pcm_frames_f32(), ma_apply_volume_factor_pcm_frames_s24(), ma_apply_volume_factor_pcm_frames_s32() (+362 more)

### Community 27 - "Generate Auto Cache"
Cohesion: 0.01
Nodes (241): auto_cache_slots(), AutoCacheSlots, late_priced, slots, dflash2_auto_cap(), dflash2_big_blackwell(), dflash2_blackwell_w8(), dflash2_small_nvidia() (+233 more)

### Community 28 - "ggml SYCL oneDNN"
Cohesion: 0.01
Nodes (196): ggml_tensor, add_id_kernel(), ggml_sycl_add_id(), block_reduce_method, MAX, SUM, block_reduce_policy, crash() (+188 more)

### Community 29 - "Hy4Flash CPU Experts"
Cohesion: 0.01
Nodes (256): CpuExpertView, body, body_bytes, dn_code, dn_off, gu_code, cg_clear(), cg_emit_layer_gpuexp_hyb() (+248 more)

### Community 30 - "Inkling2 Model"
Cohesion: 0.01
Nodes (230): bell_add_ink_defer(), bell_add_ink_defer_rows(), Inkling2::assign_scratch(), Inkling2::begin_pass(), Inkling2::can_fuse_draft(), Inkling2::card_row_bytes(), Inkling2::draft_block_cap(), Inkling2::extra_bytes() (+222 more)

### Community 31 - "CUDA Native Embedding"
Cohesion: 0.01
Nodes (247): NativeEmbed, dev_, host_, n_embd_, n_vocab_, row_, spec_draft_temp_scale(), fwht256_inplace_cuda() (+239 more)

### Community 32 - "strata-llama ggml API"
Cohesion: 0.01
Nodes (264): ggml_abort(), ggml_abs(), ggml_abs_inplace(), ggml_acc(), ggml_acc_impl(), ggml_acc_inplace(), ggml_acc_or_set(), ggml_add1() (+256 more)

### Community 33 - "Poly Attention Kernels"
Cohesion: 0.01
Nodes (262): AttnSeqs, at, f16, kc, keys, kMax, ks, n (+254 more)

### Community 34 - "Poly Engine Memory Probes"
Cohesion: 0.01
Nodes (144): lower_background_thread_priority(), metal_max_buffer_length(), arena_equal_pieces(), BellChunk, exec, s0, s1, BellOff (+136 more)

### Community 35 - "SYCL Session Planner"
Cohesion: 0.01
Nodes (242): NativeHead, RemoteExpertOpt, Verifier, all_resident_, always_publish_, ar_off_, arena_, arena_b_ (+234 more)

### Community 36 - "Core Sampler Session"
Cohesion: 0.01
Nodes (204): MtpDrafter, arena_, arg_scratch_, attn_, attn32_, attn_scratch_, attn_scratch_floats_, BatchSlotDraft (+196 more)

### Community 37 - "Metal Engine Core"
Cohesion: 0.01
Nodes (242): prompt_run_rows(), Window, active_, al_, alL_, api_, apv_, be_ (+234 more)

### Community 38 - "ggml CPU Arch Quants"
Cohesion: 0.01
Nodes (226): ggml_decode_q4scales_and_mins_for_mmla(), ggml_vec_dot_iq1_m_q8_K(), ggml_vec_dot_iq1_s_q8_K(), ggml_vec_dot_iq2_s_q8_K(), ggml_vec_dot_iq2_xs_q8_K(), ggml_vec_dot_iq2_xxs_q8_K(), ggml_vec_dot_iq3_s_q8_K(), ggml_vec_dot_iq3_xxs_q8_K() (+218 more)

### Community 39 - "SYCL ggml Shared Types"
Cohesion: 0.02
Nodes (248): base_traits<uint32_t, U>, group_shuffle, group_work_items, _local_memory, bf16_from_f32(), f32_from_bf16(), bf16_gemv(), bf16_gemv_naive_kernel() (+240 more)

### Community 40 - "third_party/strata-llama/ggml #40"
Cohesion: 0.01
Nodes (195): acc_f32_cuda(), ggml_cuda_ar_pipeline, ggml_cuda_ar_pipeline, ggml_cuda_ar_acquire_slot(), ggml_cuda_ar_allreduce(), ggml_cuda_ar_allreduce_copy_impl(), ggml_cuda_ar_allreduce_copy_outer(), ggml_cuda_ar_arrival_ptr() (+187 more)

### Community 41 - "src/poly/basinkv.cu #41"
Cohesion: 0.01
Nodes (250): decode_row(), iq4nl_value(), q8_0_row_at(), q8k_row_at(), row_s2_q8(), row_s_q8(), __float2half_rn(), __half2float() (+242 more)

### Community 42 - "include/strata/core #42"
Cohesion: 0.01
Nodes (165): FileExpertSource, async_end_ns_, async_next_, async_t0_, async_th_, async_todo_, base_, budget_automatic_ (+157 more)

### Community 43 - "metal/setup_mac.py #43"
Cohesion: 0.01
Nodes (117): batch_tokens(), fmt_ids(), _gguf_str(), _pack_tensor_data(), run_cli(), serve(), write_tiny_qwen4exp_qsa(), serve_until() (+109 more)

### Community 44 - "third_party/strata-ggml/ggml #44"
Cohesion: 0.03
Nodes (281): log2, get_thread_range(), ggml_backend_cpu_device_supports_op(), ggml_barrier(), ggml_compute_forward(), ggml_compute_forward_mul_mat(), ggml_cpu_fp16_to_fp32(), ggml_get_type_traits_cpu() (+273 more)

### Community 45 - "src/poly/qwen4.cu #45"
Cohesion: 0.02
Nodes (238): launch_pdl(), dequant_nvfp4_kernel(), dequant_q4_to_q8(), gdn_step_sigmoid(), gemv_bf16(), host_apply_sigmoid_gate(), kv_mode_name(), main() (+230 more)

### Community 46 - "src/kernels/cpu #46"
Cohesion: 0.01
Nodes (199): check(), main(), Rng, s, timed(), apply(), exe_dir(), list_for() (+191 more)

### Community 47 - "src/poly/laguna.hpp #47"
Cohesion: 0.01
Nodes (147): AttnBias, extent, n_rel, r, sink, table, fattn_f16(), fattn_q8() (+139 more)

### Community 48 - "include/strata/prefill #48"
Cohesion: 0.01
Nodes (185): dot4_gfx1010_built(), is_community_rocblas_table(), rocblas_table_allowed(), RocblasTable, arch, pr, version, select_simt2_default() (+177 more)

### Community 49 - "src/core/conversation_file.cpp #49"
Cohesion: 0.01
Nodes (193): SessionConfig, backend, cvec, engine_version, kv, kv_resident, kv_rot, max_context (+185 more)

### Community 50 - "third_party/strata-llama/src #50"
Cohesion: 0.01
Nodes (275): llm_tensor, LLM_TENSOR_ALTUP_CORRECT_COEF, LLM_TENSOR_ALTUP_CORRECT_SCALE, LLM_TENSOR_ALTUP_PREDICT_COEF, LLM_TENSOR_ALTUP_PROJ, LLM_TENSOR_ALTUP_ROUTER, LLM_TENSOR_ALTUP_ROUTER_NORM, LLM_TENSOR_ALTUP_UNEMBD_PROJ (+267 more)

### Community 51 - "src/hy4flash/run #51"
Cohesion: 0.02
Nodes (223): acc_m(), acc_n(), byte_funnel(), dp4a_s8(), fv8, __forceinline__, v, fv8_zero() (+215 more)

### Community 52 - "third_party/strata-llama/vendor #52"
Cohesion: 0.02
Nodes (231): ma_apply_volume_factor_pcm_frames_u8(), ma_apply_volume_factor_u8(), ma_atomic_compare_and_swap_8(), ma_atomic_compare_exchange_strong_explicit_8(), ma_atomic_load_explicit_8(), ma_bool32, ma_context_is_loopback_supported(), ma_copy_and_apply_volume_factor_pcm_frames_u8() (+223 more)

### Community 53 - "third_party/strata-llama/tools #53"
Cohesion: 0.01
Nodes (91): ggml_elu(), clip_gen_process_type, CLIP_GEN_PROCESS_GEN_CODE, CLIP_GEN_PROCESS_GEN_UNKNOWN, CLIP_GEN_PROCESS_GEN_WAV, clip_graph, ctx0, ctx0_ptr (+83 more)

### Community 54 - "third_party/strata-llama/src #54"
Cohesion: 0.01
Nodes (264): llama_layer, altup_correct_coef, altup_correct_scale, altup_predict_coef, altup_router, altup_router_norm, attn_comp_ape, attn_comp_norm (+256 more)

### Community 55 - "third_party/strata-llama/src #55"
Cohesion: 0.02
Nodes (162): llama_perf_context_data, llama_adapter_cvec_ptr, llama_adapter_loras_ptr, llama_context::detach_threadpool(), llama_context::get_cparams(), llama_context::get_embeddings(), llama_context::get_embeddings_nextn(), llama_context::get_logits() (+154 more)

### Community 56 - "third_party/strata-ggml/ggml #56"
Cohesion: 0.02
Nodes (212): quantize_row_q8_K(), bytes_from_bits_16(), bytes_from_bits_32(), bytes_from_nibbles_32(), get_scale_shuffle(), get_scale_shuffle_k4(), get_scale_shuffle_q3k(), ggml_vec_dot_iq1_m_q8_K() (+204 more)

### Community 57 - "include/strata/core #57"
Cohesion: 0.02
Nodes (212): ConversationRestore, invalid, restored, transfer_failed, ConversationStateSizes, block_pos, dead, gdn (+204 more)

### Community 58 - "src/hy4flash/metal #58"
Cohesion: 0.01
Nodes (188): engram_hash_tree_metal(), export_tokenizer(), main(), Model, base, cold_experts, dfly_ovr_buf, dfly_ovr_off (+180 more)

### Community 59 - "src/hy4flash/sycl #59"
Cohesion: 0.01
Nodes (184): TInfo, bytes, fmt, name, off, shape, embed_rows_f32(), linear_auto() (+176 more)

### Community 60 - "src/kernels/cpu #60"
Cohesion: 0.02
Nodes (199): CpuFeatures, avx512_vbmi, avx512_vnni, avx512bw, avx512f, avx512vl, q2_native_kernels(), NativeFmt (+191 more)

### Community 61 - "sycl/src/poly #61"
Cohesion: 0.01
Nodes (193): lane_id(), warp_max(), block_elems(), by_type(), check(), dense_dpas(), dense_rows(), deq() (+185 more)

### Community 62 - "third_party/strata-llama/ggml #62"
Cohesion: 0.02
Nodes (181): ggml_get_mem_size(), ggml_get_tensor(), ggml_set_no_alloc(), gguf_type, ggml_type, gguf_add_tensor(), gguf_buffer_reader, gguf_buffer_reader_callback() (+173 more)

### Community 63 - "third_party/strata-llama/src #63"
Cohesion: 0.01
Nodes (246): llm_kv, arch, LLM_KV_ACTIVATION_SITU_BETA, LLM_KV_ACTIVATION_SITU_LINEAR_BETA, LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS, LLM_KV_ADAPTER_COUNT, LLM_KV_ADAPTER_LORA_ALPHA, LLM_KV_ADAPTER_LORA_PROMPT_PREFIX (+238 more)

### Community 64 - "third_party/strata-ggml/ggml #64"
Cohesion: 0.02
Nodes (223): add_allocated_tensor(), aligned_offset(), alloc_tensor_range(), free_buffers(), get_node_buffer_id(), ggml_backend_alloc_ctx_tensors(), ggml_backend_alloc_ctx_tensors_from_buft(), ggml_backend_alloc_ctx_tensors_from_buft_impl() (+215 more)

### Community 65 - "src/kernels/cuda #65"
Cohesion: 0.01
Nodes (195): q8_1_ds(), s26_swiglu_q8_1_kernel(), B6X<IQ4XSTraits>, ok, X, dx, u0, u1 (+187 more)

### Community 66 - "third_party/strata-llama/tools #66"
Cohesion: 0.01
Nodes (237): clip_model, audio_out_proj_b, audio_out_proj_w, c2w, clamp_info_map, class_embedding, conv1d_1_b, conv1d_1_w (+229 more)

### Community 67 - "third_party/strata-llama/src #67"
Cohesion: 0.01
Nodes (178): llama_model_meta_key, LLAMA_MODEL_META_KEY_SAMPLING_MIN_P, LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT, LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA, LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU, LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N, LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT, LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE (+170 more)

### Community 68 - "third_party/strata-llama/ggml #68"
Cohesion: 0.02
Nodes (173): fmt_size(), ggml_backend_alloc_buffer(), ggml_backend_buffer_clear(), ggml_backend_buffer_copy_tensor(), ggml_backend_buffer_free(), ggml_backend_buffer_get_alignment(), ggml_backend_buffer_get_max_size(), ggml_backend_buffer_i (+165 more)

### Community 69 - "src/core/verify.cpp #69"
Cohesion: 0.02
Nodes (158): batch_rows_error(), build_device_hits_plan(), device_hits_env_on(), renormalize_tail_skipped_weights(), route_tail_renorm_env_on(), PerDeviceFlag, v_, diag_pipeline_fn() (+150 more)

### Community 70 - "third_party/strata-gguf-py/converter #70"
Cohesion: 0.01
Nodes (27): LazyTorchTensor, load_tensor(), inverse_scale(), FalconH1Model, GptOssModel, GroveMoeModel, HYV3Model, Jais2Model (+19 more)

### Community 71 - "third_party/strata-llama/ggml #71"
Cohesion: 0.03
Nodes (217): ggml_backend_blas_graph_compute(), ggml_bf16_to_fp32_row(), ggml_fp16_to_fp32_row(), ggml_is_contiguous_rows(), ggml_is_quantized(), ggml_op_desc(), ggml_op_name(), ggml_type_name() (+209 more)

### Community 72 - "third_party/strata-gguf-py/gguf #72"
Cohesion: 0.02
Nodes (66): ExpertGatingFuncType, GGMLQuantizationType, GGUFEndian, GGUFType, GGUFValueType, MODEL_ARCH, MODEL_TENSOR, PoolingType (+58 more)

### Community 73 - "src/kernels/cuda #73"
Cohesion: 0.03
Nodes (134): __half22float2(), half2, __low2float(), dws_iq4_apply(), dws_iq4_load(), dws_q2_apply(), dws_row20(), dws_row40() (+126 more)

### Community 74 - "src/prefill/prefill.cpp #74"
Cohesion: 0.02
Nodes (202): fewrows_switch(), fewrows_takes(), gemm_dequant_side(), gemm_f16_range_read(), gemm_set_f16_range(), prompt_f16(), set_act_f16(), set_f16_range() (+194 more)

### Community 75 - "src/kernels/cuda #75"
Cohesion: 0.02
Nodes (208): native_q8_1_il_cp(), dense_i8_tc_decode_enabled(), dense_i8_tc_mmvq(), dense_i8_tc_type_ok(), b6_launch(), b6_rows_mode(), B6X, ok (+200 more)

### Community 76 - "third_party/strata-gguf-py/converter #76"
Cohesion: 0.03
Nodes (42): main(), declaration(), header_text(), main(), split_symbol(), get_model_architecture(), MmprojModel, ModelBase (+34 more)

### Community 77 - "src/qwen35/q36_engine.cu #77"
Cohesion: 0.01
Nodes (219): Engine, acts, alpha, ami, amv, att, att_p16, att_rows (+211 more)

### Community 78 - "third_party/strata-llama/src #78"
Cohesion: 0.02
Nodes (124): llama_kv_cache_dsv4_context::apply(), llama_kv_cache_dsv4_context::get_csa_plan(), llama_kv_cache_dsv4_context::get_hca_plan(), llama_kv_cache_dsv4_context::get_lid_plan(), llama_kv_cache_dsv4_context::get_ubatch(), llama_kv_cache_dsv4_context::next(), llama_kv_cache_dsv4::get_can_shift(), llama_kv_cache_dsv4::init_full() (+116 more)

### Community 79 - "src/program/generate.cpp #79"
Cohesion: 0.01
Nodes (221): lookup_size_mask(), Options, adapt_async, adapt_async_given, adapt_async_self, adapt_decay, adapt_decay_given, adapt_every (+213 more)

### Community 80 - "sycl/include/strata #80"
Cohesion: 0.01
Nodes (172): MtpDrafter, arena_, arg_scratch_, attn_, attn32_, attn_scratch_, attn_scratch_floats_, bo_ (+164 more)

### Community 81 - "src/hy4flash/run #81"
Cohesion: 0.01
Nodes (176): compute_dist_cand(), compute_dist_full(), DevDraftArgs, a, row, DFly2, ~DFly2(), act (+168 more)

### Community 82 - "src/poly/qwen4_qsa_tc.cu #82"
Cohesion: 0.02
Nodes (208): fattn_nvfp4(), Qwen4::on_before_capture(), a16(), attn_chunk_v2_kernel(), attn_chunk_v2_seg_kernel(), checked_launch(), ChunkSmem, k (+200 more)

### Community 83 - "src/prefill/kernels.cu #83"
Cohesion: 0.02
Nodes (186): gdn_probe_get(), __expf(), attn_part_kernel(), swiglu_entries_kernel(), attn_merge_kernel(), native_scalar_sigmoid_kernel(), native_scalar_sigmoid_multi_kernel(), native_swiglu_kernel() (+178 more)

### Community 84 - "src/core/expert_source.cpp #84"
Cohesion: 0.02
Nodes (112): give_back_ram, tail_skip_rank_from_text(), advise_mapped_experts(), append_stage_lend_regions(), arena_pid_alive(), arena_this_pid(), ArenaExpertSource::blob(), ArenaExpertSource::blob_at() (+104 more)

### Community 85 - "sycl/include/strata #85"
Cohesion: 0.01
Nodes (118): ExchangeStorage, blob_bytes_, buffers_, expert_count_, experts_, kAbsent, spares_, View (+110 more)

### Community 86 - "sycl/src/kernels #86"
Cohesion: 0.02
Nodes (176): b60_gr_q8_requested(), mrope_pos(), rope_tab_cs(), RopeTab, cos, max_pos, sin, rope_neox_pair() (+168 more)

### Community 87 - "src/split/src #87"
Cohesion: 0.02
Nodes (142): SeqState, bytes, host, images, kv, tokens, Refused, CachedConv (+134 more)

### Community 88 - "third_party/strata-gguf-py/converter #88"
Cohesion: 0.02
Nodes (30): AfmoeModel, ArcticModel, BloomModel, ChameleonModel, FalconModel, GPT2Model, RuGPT3XLModel, GPTNeoXModel (+22 more)

### Community 89 - "metal/src/poly #89"
Cohesion: 0.02
Nodes (161): df2_source(), Df2Args, f, i64, n, p, DFlash2Drafter::bind_embed_fn(), DFlash2Drafter::commit_after() (+153 more)

### Community 90 - "metal/kernels/moe_mm.metal #90"
Cohesion: 0.02
Nodes (148): arena_slot(), hsat(), iq1m_w4(), iq1s_w4(), mm_clear(), mm_combine(), mm_down(), mm_down2() (+140 more)

### Community 91 - "src/hy4flash/run #91"
Cohesion: 0.02
Nodes (179): sincosf(), __float2half(), __half, x, k_dequant_wkt(), k_dequant_wv(), k_split_kvb(), bsum128() (+171 more)

### Community 92 - "src/prefill/prefill.cpp #92"
Cohesion: 0.01
Nodes (202): Prefill::Impl, ab, attn, attn_batch, attn_h, attn_scratch, beta, bo (+194 more)

### Community 93 - "src/poly/conversations.hpp #93"
Cohesion: 0.03
Nodes (77): DiskConvLoad, corrupt, cut, memory, ok, DiskMatch, entry_id, index (+69 more)

### Community 94 - "include/strata/prefill #94"
Cohesion: 0.01
Nodes (112): RequestStatus, warned_, ExpertPool, Prefill, cpu_pool_, embd_rows, force_planned_, force_single_ (+104 more)

### Community 95 - "src/split/src #95"
Cohesion: 0.02
Nodes (165): Engine::attention(), Engine::dense(), Engine::enqueue(), Engine::enqueue_batch(), Engine::enqueue_rows(), Engine::ffn_half(), Engine::mtp_enqueue(), Engine::mtp_enqueue_lanes() (+157 more)

### Community 96 - "include/strata/core #96"
Cohesion: 0.02
Nodes (182): BlockBuffers, block_out, dump, gr, gr_rs, head_q8k, inject, inject2 (+174 more)

### Community 97 - "src/poly/inkling2_test.cu #97"
Cohesion: 0.03
Nodes (163): clips_hip(), cs(), ds2_block_in(), ds2_cat(), ds2_conv(), ds2_screen_topk(), ds2_select(), ds2_topk() (+155 more)

### Community 98 - "include/strata/core #98"
Cohesion: 0.01
Nodes (128): Dflash2Drafter, ao_, blob_, blob_shared_, bound_, cs_, cs2_, ctx_batch_ (+120 more)

### Community 99 - "third_party/strata-llama/src #99"
Cohesion: 0.01
Nodes (188): llama_hparams, attn_res_block_size, attn_soft_cap, attn_temp_length, causal_attn, llama_hparams_convnext, n_embd, n_layer (+180 more)

### Community 100 - "third_party/strata-llama/vendor #100"
Cohesion: 0.02
Nodes (169): ma_biquad_config, ma_biquad_get_heap_layout(), ma_biquad_get_heap_size(), ma_biquad_init(), ma_biquad_init_preallocated(), ma_biquad_node_init(), ma_biquad_node_reinit(), ma_biquad_node_uninit() (+161 more)

### Community 101 - "sycl/src/kernels #101"
Cohesion: 0.02
Nodes (164): __threadfence_system(), strata_spin_pause(), main(), finish_capture(), MtpDrafter::capture_prefill(), MtpDrafter::capture_prefill_dev(), MtpDrafter::capture_round(), MtpDrafter::capture_step() (+156 more)

### Community 102 - "sycl/src/kernels #102"
Cohesion: 0.02
Nodes (162): kv_q4_bytes_per_cell(), kv_q4_bytes_per_head(), kv_q8_bytes_per_cell(), qsa_selection_width(), qsa_step_bytes(), QsaIndexerBuffers, block_pos, dead (+154 more)

### Community 103 - "include/strata/kernels #103"
Cohesion: 0.01
Nodes (140): NativeArithmetic, Default, WindowInvariant, ExpertJob, act, blob, out, slot (+132 more)

### Community 104 - "src/poly/basinkv.cpp #104"
Cohesion: 0.02
Nodes (122): BasinKvPool::blocks_needed(), BasinKvPool::blocks_needed_to(), BasinKvPool::capture_prefix_cow(), BasinKvPool::d_eff_pos(), BasinKvPool::d_gpu_to_cpu(), BasinKvPool::destroy(), BasinKvPool::effective_pos(), BasinKvPool::external_scores_buffer() (+114 more)

### Community 105 - "src/split/src #105"
Cohesion: 0.01
Nodes (143): CardBuf, Engine::df2_info(), Engine::arena_fill(), Engine::arena_reclaim(), Engine::arena_refill(), Engine::arena_set(), Engine::df2_tap_window(), Engine::embed_into() (+135 more)

### Community 106 - "src/poly/dmtp_poly.cu #106"
Cohesion: 0.01
Nodes (179): DmtpDrafter::Impl, att_scr, att_scr_floats, blk_xd, blk_xq, cb_q4, cd, cfg (+171 more)

### Community 107 - "src/poly/moe_grouped.cu #107"
Cohesion: 0.01
Nodes (162): check_launch(), cs(), Fmt, Fmt<10>, ipb, qk, step, Fmt<11> (+154 more)

### Community 108 - "third_party/strata-llama/ggml #108"
Cohesion: 0.03
Nodes (123): ggml_cuda_e8m0_to_fp32(), ggml_cuda_get_physical_warp_size(), ggml_cuda_ue4m3_to_fp32(), warp_reduce_all(), load_generic(), block_fp4_mmq, d4, qs (+115 more)

### Community 109 - "include/strata/core #109"
Cohesion: 0.02
Nodes (110): conversation_cache_swap_block_bytes(), conversation_checkpoints_merge(), conversation_checkpoints_prefixing(), conversation_checkpoints_split(), conversation_covers(), conversation_prefix(), ConversationCache, budget_ (+102 more)

### Community 110 - "sycl/src/program #110"
Cohesion: 0.01
Nodes (180): Options, adapt_async, adapt_decay, adapt_every, adapt_swaps, batch, batch_groups, batch_mtp (+172 more)

### Community 111 - "src/split/src #111"
Cohesion: 0.02
Nodes (123): CardPool, dev0, done, err, gen, go, job, left (+115 more)

### Community 112 - "third_party/strata-llama/ggml #112"
Cohesion: 0.02
Nodes (135): ggml_cuda_ar_add_kernel(), col2im_1d_kernel(), conv2d_transpose_kernel(), convert_unary(), convert_unary_cont_cuda(), convert_unary_cuda(), dequantize_block(), dequantize_block_cont_cuda() (+127 more)

### Community 113 - "src/hy4flash/metal #113"
Cohesion: 0.03
Nodes (141): add_rms(), add_rms_post(), argmax_row(), code_row_bytes(), add_inplace(), argmax_rows(), copy_keys(), dfly_cat2() (+133 more)

### Community 114 - "sycl/src/prefill #114"
Cohesion: 0.02
Nodes (126): mmq_expert_tier(), mmq_group_sort_requested(), mmq_lm_sort_uniq(), mmq_resident_sort_flag(), mmq_resident_sort_requested(), mmq_resident_sort_rows(), mmq_tier_sort_requested(), env_tri() (+118 more)

### Community 115 - "src/core/conversation_snapshot.cpp #115"
Cohesion: 0.02
Nodes (148): ConversationKv, cells, dev_tag, format, head_dim, heads, idx_dim, k (+140 more)

### Community 116 - "third_party/strata-llama/ggml #116"
Cohesion: 0.02
Nodes (150): from_float(), atomic_fetch_add(), atomic_fetch_add_explicit(), atomic_flag_clear(), atomic_flag_test_and_set(), atomic_load(), atomic_load_explicit(), atomic_store() (+142 more)

### Community 117 - "third_party/strata-llama/src #117"
Cohesion: 0.03
Nodes (76): args_set_input_kq_mask, n_kv, n_stream, n_swa, n_tps, swa_type, ubatch, llama_kv_cache_context::apply() (+68 more)

### Community 118 - "src/hy4flash/run #118"
Cohesion: 0.03
Nodes (109): Batch, idx, T, w, z, compare(), Err, max_abs_rel (+101 more)

### Community 119 - "third_party/zstd-dec/common #119"
Cohesion: 0.04
Nodes (138): XXH128(), XXH128_canonicalFromHash(), XXH128_cmp(), XXH128_hash_t
XXH128_mix32B(), XXH128_hash_t
XXH3_128bits_internal(), XXH128_hash_t
XXH3_hashLong_128b_internal(), XXH128_hash_t
XXH3_hashLong_128b_withSecret(), XXH128_hash_t
XXH3_hashLong_128b_withSeed() (+130 more)

### Community 120 - "metal/src/poly #120"
Cohesion: 0.04
Nodes (126): Stream, basinkv_qsa_reduce_blocks(), basinkv_source(), BasinKvBlockStore::defer_lost(), BasinKvBlockStore::evict_lru_prefix(), BasinKvBlockStore::free_blocks(), BasinKvBlockStore::release_prefix(), BasinKvBlockStore::reserve() (+118 more)

### Community 121 - "metal/src/poly #121"
Cohesion: 0.02
Nodes (125): gdn_cout(), gdn_cprep(), gdn_cprep2(), gdn_cstate(), gdn_cstate2(), gdn_post(), gdn_pre(), gdn_scan_f() (+117 more)

### Community 122 - "metal/src/poly #122"
Cohesion: 0.01
Nodes (157): DmtpDrafter::f32_to_bf16(), DmtpDrafter::gather_embed_rows(), DmtpDrafter::Impl, att_part, att_part_bytes, blk_xd, blk_xq, cb_q4 (+149 more)

### Community 123 - "third_party/strata-ggml/ggml #123"
Cohesion: 0.01
Nodes (164): ggml_abort_callback, ggml_abort_callback_t, ggml_bf16_t, ggml_cgraph, ggml_context, ggml_fp16_t, ggml_from_float_t, ggml_glu_op (+156 more)

### Community 124 - "misc #124"
Cohesion: 0.02
Nodes (97): probe_copy(), bench_sme_throughput(), check_rel_l2(), Clock, dequant_matrix_f32(), main(), make_random_nvfp4(), quantize_or_synthesize() (+89 more)

### Community 125 - "third_party/strata-ggml/ggml #125"
Cohesion: 0.02
Nodes (130): gguf_context_deleter, ggml_fopen(), ggml_mbstowcs(), ggml_n_dims(), ggml_set_no_alloc(), gguf_type, gguf_add_tensor(), gguf_buffer_reader (+122 more)

### Community 126 - "src/poly/engine.hpp #126"
Cohesion: 0.03
Nodes (76): metal_planar_q8_shape_eligible(), repack_q8_0_to_planar_cpu(), DeepSeek4::load_geometry(), make_rope(), q4_draft_head_indexed_supported(), draft_head_screen_enabled(), Engine::card_rows(), Engine::load_drafter() (+68 more)

### Community 127 - "src/split/src #127"
Cohesion: 0.01
Nodes (157): Engine::use_lane(), card_lane(), CardBuf, ab, am_keys, att, att_part, att_ring (+149 more)

### Community 128 - "third_party/strata-ggml/ggml #128"
Cohesion: 0.03
Nodes (140): vec_dot, atomic_fetch_add(), atomic_fetch_add_explicit(), atomic_flag_clear(), atomic_flag_test_and_set(), atomic_load(), atomic_load_explicit(), atomic_store() (+132 more)

### Community 129 - "sycl/src/poly #129"
Cohesion: 0.02
Nodes (150): BellDeferSlot, e, layer, n_def, n_imm, row, rows, w (+142 more)

### Community 131 - "metal/src/mtl_rt.h #131"
Cohesion: 0.03
Nodes (100): scalar_size(), Context, ggml_common_path, impl_, kernel_dir, Rng, s, main() (+92 more)

### Community 132 - "third_party/strata-gguf-py/converter #132"
Cohesion: 0.02
Nodes (23): DeepseekModel, DeepseekOCR2VisionModel, DeepseekOCRVisionModel, DeepseekV32Model, DeepseekV4DSparkModel, DeepseekV4FlashVisionModel, DeepseekV4Model, dequant_fp8_weight() (+15 more)

### Community 133 - "src/poly/qwen35.hpp #133"
Cohesion: 0.02
Nodes (87): basinkv_prepare_save(), basinkv_reserve_cold(), basinkv_reserve_for(), GdnMmaControl, captured_, checked_, requested_, Qwen35::assign_scratch() (+79 more)

### Community 134 - "third_party/strata-llama/src #134"
Cohesion: 0.02
Nodes (105): llama_grammar_clone_impl(), llama_sampler, get_rng_seed(), llama_perf_sampler(), llama_perf_sampler_print(), llama_sampler_accept(), llama_sampler_adaptive_p_clone(), llama_sampler_adaptive_p_reset() (+97 more)

### Community 135 - "metal/src/engine #135"
Cohesion: 0.04
Nodes (71): Act, b, n, ArgArgs, n_vocab, parts, bind_qsa(), draft_vocab_default() (+63 more)

### Community 136 - "src/hy4flash/sycl #136"
Cohesion: 0.04
Nodes (145): dev_caps(), lmem(), NR(), Q(), sg_lane(), sg_sum(), shfl_xor(), sigmoidf_() (+137 more)

### Community 137 - "third_party/strata-llama/src #137"
Cohesion: 0.03
Nodes (84): llama_token, llama_sampler_adaptive_p_accept(), llama_sampler_dist_accept(), llama_sampler_dry_accept(), llama_sampler_empty_accept(), llama_sampler_penalties_accept(), llama_vocab::get_add_bos(), llama_vocab::get_add_eos() (+76 more)

### Community 138 - "third_party/strata-llama/ggml #138"
Cohesion: 0.02
Nodes (128): ggml_can_fuse_subgraph_ext(), ggml_is_constant(), ggml_node_list_find_tensor(), ggml_op_is_empty(), ggml_mem_ranges, ggml_cgraph, ggml_graph_optimize(), ggml_mem_range (+120 more)

### Community 139 - "src/hy4flash/run #139"
Cohesion: 0.02
Nodes (111): StrataExpertEntry, aux_offsets, body_bytes, body_offset, cluster_id, dn_code_id, dn_offset, expert_id (+103 more)

### Community 140 - "src/poly/dflash2_poly.cu #140"
Cohesion: 0.01
Nodes (146): DFlash2Drafter::Impl, ao, attn_tc, bf16_f32, blob, bound_embed, bound_head, cb_q4 (+138 more)

### Community 141 - "sycl/src/poly #141"
Cohesion: 0.03
Nodes (102): main(), run(), dp4(), e8m0_half(), Fmt<10>, BYTES, LPB, QK (+94 more)

### Community 142 - "src/poly/engine.hpp #142"
Cohesion: 0.03
Nodes (44): map_ranges_with_rollback(), DeepSeek4::alloc_caches(), Engine::alloc(), Engine::drop_recordings(), Engine::end_read(), Engine::ensure_stage(), Engine::fill_now(), Engine::grow_from_pool() (+36 more)

### Community 143 - "sycl/include/strata #143"
Cohesion: 0.01
Nodes (119): Dflash2Drafter, blob_, bound_, cs_, cur_, d_meta_, d_out_, device_ (+111 more)

### Community 144 - "third_party/strata-gguf-py/converter #144"
Cohesion: 0.02
Nodes (24): DotsOCRVisionModel, InternVisionModel, Glm5vModel, KimiK25Model, KimiVLModel, LightOnOCRVisionModel, Llama4VisionModel, LlavaVisionModel (+16 more)

### Community 145 - "src/poly/ink_flash_test.cu #145"
Cohesion: 0.02
Nodes (143): ink_attend(), ink_attend_batch(), attend_batch_path(), Call, c, dgate, dk, dq (+135 more)

### Community 146 - "third_party/strata-llama/src #146"
Cohesion: 0.01
Nodes (154): llm_arch, LLM_ARCH_AFMOE, LLM_ARCH_APERTUS, LLM_ARCH_ARCEE, LLM_ARCH_ARCTIC, LLM_ARCH_ARWKV7, LLM_ARCH_BAICHUAN, LLM_ARCH_BAILINGMOE (+146 more)

### Community 147 - "src/kernels/cuda #147"
Cohesion: 0.04
Nodes (137): q81_div(), q8_1_finite(), q8_1_quant(), Bf16x8, a, b, configure_q8_sm70_carveout(), configure_q8_sm70_carveout_t() (+129 more)

### Community 148 - "src/poly/gemma4.hpp #148"
Cohesion: 0.02
Nodes (103): Gemma4::assign_scratch(), Gemma4::begin_pass(), Gemma4::card_row_bytes(), Gemma4::embed_scale(), Gemma4::extra_bytes(), Gemma4::widest(), Gemma4, att_ (+95 more)

### Community 149 - "include/strata/core #149"
Cohesion: 0.02
Nodes (95): ExpertCache, admitted_, base_, blob_, guard_, guard_req_, layer_next_, live_slots_ (+87 more)

### Community 150 - "third_party/strata-llama/ggml #150"
Cohesion: 0.03
Nodes (114): block_reduce(), block_reduce_policy<block_reduce_method::MAX, T, warp_size>, block_reduce_policy<block_reduce_method::SUM, T, warp_size>, get_current_device_id(), get_pointer(), warp_reduce_max(), warp_reduce_sum(), count_equal() (+106 more)

### Community 151 - "src/poly/glm5next.hpp #151"
Cohesion: 0.02
Nodes (116): Names, name, other, Glm5Next::begin_pass(), Glm5Next::card_row_bytes(), Glm5Next::check_draft_block(), Glm5Next::extra_bytes(), Glm5Next::recurrent_floats() (+108 more)

### Community 152 - "third_party/strata-llama/ggml #152"
Cohesion: 0.03
Nodes (117): quantize_row_q4_0(), quantize_row_q4_1(), quantize_row_q5_0(), quantize_row_q5_1(), ggml_quantize_chunk(), ggml_quantize_free(), ggml_quantize_init(), ggml_quantize_requires_imatrix() (+109 more)

### Community 153 - "src/hy4flash/run #153"
Cohesion: 0.01
Nodes (126): ABuf, n, p, aligned_alloc64(), aligned_free64(), ColdStore, err, gen (+118 more)

### Community 154 - "sycl/include/strata #154"
Cohesion: 0.02
Nodes (112): HitPhase, Combine, Launch, expert_hit_run(), expert_pool_dispatch(), expert_layout(), ExpertDispatch, act (+104 more)

### Community 155 - "sycl/src/kernels #155"
Cohesion: 0.04
Nodes (136): b60_layout_requested(), b60_gr_q8_up32_enabled(), b60_gr_q8_up32_t1_kernel(), b60_gr_q8_warp_max(), B60GrQ8Up32T1, cp_async16(), cp_async_commit(), cp_async_wait0() (+128 more)

### Community 156 - "src/kernels/cuda #156"
Cohesion: 0.02
Nodes (118): NativePlePostopsBuffers, conv, gate, gated, key, normalized, query, result (+110 more)

### Community 157 - "src/hy4flash/run #157"
Cohesion: 0.02
Nodes (100): Args, bench_ext, bench_pages, hash_expected, lru_rows, qd, run, shard (+92 more)

### Community 158 - "src/poly/dmtp_poly.cu #158"
Cohesion: 0.02
Nodes (112): alloc_mapped(), better_cand(), bf16_to_nvfp4_tile256_kernel(), Clock, copy_i32_kernel(), DmtpDrafter::bind_device_embed(), DmtpDrafter::bind_host_embed(), DmtpDrafter::bound() (+104 more)

### Community 159 - "third_party/strata-llama/ggml #159"
Cohesion: 0.03
Nodes (119): ggml_backend_dev_type(), ggml_backend_graph_copy(), ggml_backend_sched_new(), cuda_graph(), ggml_free(), ggml_graph_nbytes(), ggml_graph_overhead_custom(), ggml_graph_size() (+111 more)

### Community 160 - "src/poly/engine.hpp #160"
Cohesion: 0.03
Nodes (72): GatherPiece, bytes, dst, pad, src, CpuExpert, down, gate (+64 more)

### Community 161 - "src/poly/conversation_disk_store.cpp #161"
Cohesion: 0.04
Nodes (99): add_sec(), add_u64(), align_up(), checkpoints_valid(), close_native(), compute_content_key(), conv_name(), DiskAlignedBuf::DiskAlignedBuf() (+91 more)

### Community 162 - "metal/src/poly #162"
Cohesion: 0.02
Nodes (137): DFlash2Drafter::last_tree(), DmtpDrafter::last_tree(), Q4Args, f, kv_rs, n, p, pad (+129 more)

### Community 163 - "sycl/src/poly #163"
Cohesion: 0.04
Nodes (131): InkStates, kMax, n, p, likeliest(), likeliest_rows(), sum_threads(), swiglu_clamp_q8_rows() (+123 more)

### Community 164 - "sycl/src/prefill #164"
Cohesion: 0.01
Nodes (138): Prefill::Impl, ab, attn, attn_batch, attn_h, attn_scratch, beta, bo (+130 more)

### Community 165 - "third_party/strata-llama/ggml #165"
Cohesion: 0.02
Nodes (95): decode_q_Kx8_6bit_scales(), ggml_gemm_mxfp4_4x4_q8_0(), ggml_gemm_q4_0_4x4_q8_0(), ggml_gemm_q4_0_4x8_q8_0(), ggml_gemm_q4_0_8x8_q8_0(), ggml_gemm_q4_K_8x4_q8_K(), ggml_gemm_q4_K_8x8_q8_K(), ggml_gemm_q5_K_8x4_q8_K() (+87 more)

### Community 166 - "sycl/src/core #166"
Cohesion: 0.04
Nodes (114): qsa_kv_format(), QsaState, attention_status, cos_tab, host, host_allocation_bytes, host_cpu_base, host_device_base (+106 more)

### Community 167 - "include/strata/kernels #167"
Cohesion: 0.02
Nodes (104): PleRun, consts, emb_dev, emb_host, hist, prev, scratch, table (+96 more)

### Community 168 - "src/split/src #168"
Cohesion: 0.03
Nodes (80): bar1_bytes(), leave_card_out(), parse_hex(), require_bar1_covers(), require_card_arch(), sysfs_bdf(), all_sound(), ff_hi() (+72 more)

### Community 169 - "src/split/src #169"
Cohesion: 0.01
Nodes (133): Engine::Pf, ab, aflags, ag_st, alloc_bytes, apart, arecv, arecv_dev (+125 more)

### Community 170 - "src/hy4flash/run #170"
Cohesion: 0.02
Nodes (89): CcEntry, bytes, h, path, toks, used, CcHeader, hdr_bytes (+81 more)

### Community 171 - "third_party/strata-llama/src #171"
Cohesion: 0.01
Nodes (136): llm_type, LLM_TYPE_0_3B, LLM_TYPE_0_5B, LLM_TYPE_0_6B, LLM_TYPE_0_8B, LLM_TYPE_100B_A6B, LLM_TYPE_102B_A12B, LLM_TYPE_106B_A12B (+128 more)

### Community 172 - "src/hy4flash/run #172"
Cohesion: 0.03
Nodes (115): BlockQ8_1_G64, d, qs, s, SkCode, S1_25, S1_5, S2_K (+107 more)

### Community 173 - "sycl/src/prefill #173"
Cohesion: 0.03
Nodes (112): gather(), Args, attn, cap, dbg, ids, kq, ks (+104 more)

### Community 174 - "src/hy4flash/sycl #174"
Cohesion: 0.02
Nodes (99): ActPlan, d, p, s, sq, CpuExperts::CpuExperts(), CpuExperts, base_ (+91 more)

### Community 175 - "third_party/strata-ggml/ggml #175"
Cohesion: 0.02
Nodes (81): extra_buffer_type, get_tensor_traits(), ggml_amx_init(), ggml_backend_amx_buffer_clear(), ggml_backend_amx_buffer_free_buffer(), ggml_backend_amx_buffer_get_base(), ggml_backend_amx_buffer_init_tensor(), ggml_backend_amx_buffer_memset_tensor() (+73 more)

### Community 176 - "third_party/strata-llama/ggml #176"
Cohesion: 0.02
Nodes (109): ggml_backend, ggml_backend_buffer, ggml_backend_buffer_t, ggml_backend_buffer_type, ggml_backend_buffer_type_t, ggml_backend_buffer_usage, GGML_BACKEND_BUFFER_USAGE_ANY, GGML_BACKEND_BUFFER_USAGE_COMPUTE (+101 more)

### Community 177 - "sycl/src/prefill #177"
Cohesion: 0.04
Nodes (116): use_bmg_gdn_tiles(), act16(), bf(), bf_lo(), blob_dequant(), blob_dequant_f16(), blob_dequant_kernel(), block_sum() (+108 more)

### Community 178 - "metal/src/poly #178"
Cohesion: 0.04
Nodes (125): block_sum_128(), block_sum_256(), load_k8(), load_v1(), Q4Args, f, kv_rs, n (+117 more)

### Community 179 - "include/strata/core #179"
Cohesion: 0.02
Nodes (45): BlobPart, at, n, p, ArenaExpertSource, arena_, base_, dev_slice_ (+37 more)

### Community 180 - "include/strata/core #180"
Cohesion: 0.04
Nodes (92): arena_skip_thp_request(), prompt_f16_resolve(), wsl2_ryzen_apu_unsupported(), gr_v3_pf_default(), small_unr_default(), is_026_token(), pcie_start_frac(), qwen_defaults_026() (+84 more)

### Community 181 - "src/poly/basinkv.cu #181"
Cohesion: 0.04
Nodes (91): BasinKvBlockStore::create(), BasinKvPool::config(), BasinKvPool::copy_from(), BasinKvPool::init(), BasinKvPool::truncate_all(), BasinGqaReduce, kMax, kMean (+83 more)

### Community 182 - "src/hy4flash/sycl #182"
Cohesion: 0.02
Nodes (107): compute_dist_cand(), compute_dist_full(), DFly2, act, attn_fuse, ctx_h, d_bids, d_cand (+99 more)

### Community 183 - "include/strata/poly #183"
Cohesion: 0.02
Nodes (100): BoundedPinnedPlan, bounded_pinned, cold_lut_alloc_bytes, cold_lut_budget_bytes, cold_lut_data_bytes, full_cold_lut, kept_budget_bytes, pin_raw_mmap (+92 more)

### Community 184 - "metal/src/engine #184"
Cohesion: 0.03
Nodes (116): half, a_cstload(), a_cvt(), a_devload(), a_dot16(), a_dot32(), a_dotmix(), a_fma16() (+108 more)

### Community 185 - "third_party/strata-llama/tools #185"
Cohesion: 0.02
Nodes (99): llama_decode(), llama_get_embeddings_ith(), decode_embd_batch, batch, logits, n_mmproj_embd, n_pos_per_embd, n_seq_id (+91 more)

### Community 186 - "third_party/zstd-dec/decompress #186"
Cohesion: 0.05
Nodes (104): StrataFileReader::open(), ZSTD_customCalloc(), ZSTD_customFree(), ZSTD_customMalloc(), MEM_readLE32(), ZSTD_isError(), ZSTD_DDict_dictContent(), ZSTD_DDict_dictSize() (+96 more)

### Community 187 - "third_party/strata-llama/ggml #187"
Cohesion: 0.02
Nodes (86): downsample_sycl_global_range(), ggml_sycl_free_device(), ggml_sycl_get_env(), ggml_sycl_malloc_device(), ggml_sycl_pool, ggml_sycl_pool_alloc, actual_size, pool (+78 more)

### Community 188 - "third_party/strata-llama/ggml #188"
Cohesion: 0.03
Nodes (103): flag_raise_max(), FlagRaise, flag, value, raise_flag_b_ordered(), eligible(), FnOps, consumed (+95 more)

### Community 189 - "third_party/strata-ggml/ggml #189"
Cohesion: 0.02
Nodes (97): ggml_backend, ggml_backend_buffer, buft, context, ggml_backend_buffer_i, iface, size, ggml_backend_buffer_type (+89 more)

### Community 190 - "third_party/strata-llama/src #190"
Cohesion: 0.04
Nodes (34): llama_batch, embd, logits, n_seq_id, n_tokens, pos, seq_id, token (+26 more)

### Community 191 - "third_party/strata-llama/tools #191"
Cohesion: 0.03
Nodes (96): ggml_time_ms(), clip_get_cap(), clip_n_mmproj_embd(), clip_support_batch(), eval_message(), inject_test_response_marker(), main(), show_additional_info() (+88 more)

### Community 192 - "metal/include/metal_compat #192"
Cohesion: 0.04
Nodes (111): bad(), cudaDeviceAttr, cudaDevAttrClockRate, cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor, cudaDevAttrIntegrated, cudaDevAttrMultiProcessorCount, cudaDeviceCanAccessPeer() (+103 more)

### Community 193 - "src/kernels/cpu #193"
Cohesion: 0.03
Nodes (94): ActQ, bp_pairs, hx, nchunks, pscale, psum, q, qp (+86 more)

### Community 194 - "src/poly/dflash2_poly.cu #194"
Cohesion: 0.04
Nodes (111): align256(), alloc_mapped(), attn_merge_kernel(), attn_part_f32_kernel(), attn_part_tc_kernel(), attn_part_wmma_gfx11_kernel(), better_cand(), bf16_to_f32_kernel() (+103 more)

### Community 195 - "src/hy4flash/run #195"
Cohesion: 0.04
Nodes (110): __floats2half2_rn(), __high2float(), dg_clear(), h_from_float(), hy4_is_rdna2(), acc_m(), acc_n(), block_max() (+102 more)

### Community 196 - "third_party/strata-ggml/ggml #196"
Cohesion: 0.04
Nodes (98): ggml_backend_buffer_is_meta(), ggml_backend_buffer_type_i, ggml_backend_buft_is_meta(), ggml_backend_dev_is_meta(), ggml_backend_is_meta(), ggml_backend_meta, ggml_backend_meta_buffer, ggml_backend_meta_buffer_clear() (+90 more)

### Community 197 - "third_party/strata-llama/src #197"
Cohesion: 0.02
Nodes (112): llama_ftype, LLAMA_FTYPE_ALL_F32, LLAMA_FTYPE_GUESSED, LLAMA_FTYPE_MOSTLY_BF16, LLAMA_FTYPE_MOSTLY_F16, LLAMA_FTYPE_MOSTLY_IQ1_M, LLAMA_FTYPE_MOSTLY_IQ1_S, LLAMA_FTYPE_MOSTLY_IQ2_M (+104 more)

### Community 198 - "src/split/src #198"
Cohesion: 0.03
Nodes (96): __hadd2(), __half2, x, y, __half2half2(), __half_raw, x, __halves2half2() (+88 more)

### Community 199 - "metal/src/engine #199"
Cohesion: 0.02
Nodes (86): ExpertStream::io_main(), ExpertStream::reset_stats(), env_int(), ExpertStream, arena_bytes_, arena_live_, bytes_read_, cfd_ (+78 more)

### Community 200 - "third_party/strata-llama/ggml #200"
Cohesion: 0.04
Nodes (97): ggml_backend_reg_dev_get(), ggml_cgraph, ggml_metal, ggml_metal_t, ggml_status, ggml_tensor, ggml_metal_device_get(), get_op_batch_size() (+89 more)

### Community 201 - "metal/kernels/units.metal #201"
Cohesion: 0.02
Nodes (72): gr_down_f(), gr_norm(), gr_norm2(), gr_up_f(), GrArgs, apply, eps, hc (+64 more)

### Community 202 - "sycl/src/program #202"
Cohesion: 0.02
Nodes (64): SpillCost, kAlpha, kMargin, kMinTokens, read_bytes_per_ms, reread_tokens_per_ms, write_bytes_per_ms, adapt_lag() (+56 more)

### Community 203 - "third_party/strata-llama/tools #203"
Cohesion: 0.03
Nodes (74): mtmd_audio_preprocessor_conformer::initialize(), mtmd_audio_preprocessor_dots3note::initialize(), mtmd_audio_preprocessor_gemma4a::initialize(), mtmd_audio_preprocessor_gemma4ua::initialize(), mtmd_audio_preprocessor_granite_speech::initialize(), mtmd_audio_preprocessor_mimo_audio::initialize(), mtmd_audio_preprocessor_parakeet::initialize(), mtmd_audio_preprocessor_qwen3a::initialize() (+66 more)

### Community 204 - "metal/kernels/moe.metal #204"
Cohesion: 0.03
Nodes (88): coherent, gemv(), gemv16(), gemv_cat(), gemv_x(), GemvArgs, n_in, n_out (+80 more)

### Community 205 - "src/poly/engine.hpp #205"
Cohesion: 0.02
Nodes (120): check_options_abi(), Engine::core_abi_layout(), Options, all_logits, attn_requant, basinkv, basinkv_alpha, basinkv_beta (+112 more)

### Community 206 - "third_party/strata-llama/tools #206"
Cohesion: 0.02
Nodes (109): clip_hparams, attn_window_size, audio_chunk_len, audio_chunk_size, audio_conv_kernel_size, audio_hop_len, audio_local_group_size, audio_local_n_layer (+101 more)

### Community 207 - "sycl/src/kernels #207"
Cohesion: 0.03
Nodes (83): combine_k10_vec4(), combine_k10_vec4_hits(), native_moe_combine(), overlap(), valid_span(), load_a(), load_b(), mma() (+75 more)

### Community 208 - "src/hy4flash/sycl #208"
Cohesion: 0.02
Nodes (97): code_sb_bytes(), DirMeta, bytes, dn, dn_off, file_off, gu, ok (+89 more)

### Community 209 - "src/kernels/cuda #209"
Cohesion: 0.03
Nodes (111): cp_async16(), cp_async_commit(), cp_async_wait1(), decode_attn_i8_split_kernel(), hip_wmma_arch(), hip_wmma_auto_pick(), hip_wmma_mode_env(), hip_wmma_usable() (+103 more)

### Community 210 - "third_party/strata-llama/ggml #210"
Cohesion: 0.02
Nodes (112): ggml_tensor, ggml_abort_callback, ggml_abort_callback_t, ggml_bf16_t, ggml_cgraph, ggml_context, ggml_fp16_t, ggml_from_float_t (+104 more)

### Community 211 - "src/image/dit #211"
Cohesion: 0.02
Nodes (101): Qi21DitStats, peak_bytes, prefix_ms, prefix_ran, step_ms, weight_bytes, work_bytes, alloc() (+93 more)

### Community 212 - "third_party/strata-llama/src #212"
Cohesion: 0.02
Nodes (35): llm_build_delta_net_base::build_delta_net(), llama_model_gemma3n::build_arch_graph(), llama_model_gemma4::build_arch_graph(), llama_model_hrm_text::build_arch_graph(), llama_model_hrm_text::load_arch_hparams(), llama_model_hrm_text::load_arch_tensors(), llama_model_kimi_k3::build_arch_graph(), llama_model_kimi_linear::build_arch_graph() (+27 more)

### Community 213 - "src/poly/dmtp_poly.hpp #213"
Cohesion: 0.03
Nodes (74): DmtpDrafter::draft(), DmtpDrafter::parse_weight_format(), DmtpDrafter::weight_format(), DmtpDrafter::draft(), DmtpDrafter::parse_weight_format(), DmtpDrafter::weight_format(), DmtpDrafter, kContextChunk (+66 more)

### Community 214 - "misc #214"
Cohesion: 0.03
Nodes (66): build(), ck(), f2h(), main(), run(), time_ms(), up(), mrope_pos() (+58 more)

### Community 215 - "third_party/strata-llama/src #215"
Cohesion: 0.03
Nodes (61): llama_vocab::get_bpe_merges(), llama_vocab::get_precompiled_charsmap(), llama_vocab::get_suppress_tokens(), llama_vocab::get_tokenizer_model(), llama_vocab::get_tokenizer_pre(), fragment_buffer_variant, _dummy, length (+53 more)

### Community 216 - "third_party/strata-ggml/ggml #216"
Cohesion: 0.02
Nodes (106): ggml_backend, ggml_backend_buffer, ggml_backend_buffer_t, ggml_backend_buffer_type, ggml_backend_buffer_type_t, ggml_backend_buffer_usage, GGML_BACKEND_BUFFER_USAGE_ANY, GGML_BACKEND_BUFFER_USAGE_COMPUTE (+98 more)

### Community 217 - "include/strata/core #217"
Cohesion: 0.04
Nodes (50): BackgroundWriter, busy_, cv_, Done, item, serial, inflight_, mu_ (+42 more)

### Community 218 - "src/image/vae #218"
Cohesion: 0.03
Nodes (104): WanVaeStats, decode_ms, peak_bytes, weight_bytes, bf16_at(), bf16_conv_to_f16(), bf16_conv_to_f16_rows(), bf16_to_f32() (+96 more)

### Community 219 - "metal/src/poly #219"
Cohesion: 0.06
Nodes (106): clip_head(), conv_state_into(), conv_states(), conv_value(), ds2_screen_final(), ds2_topk_merge(), ds2_topk_part(), ds_join() (+98 more)

### Community 220 - "src/hy4flash/run #220"
Cohesion: 0.03
Nodes (82): bicubic(), build_image_spans(), clip8(), coeffs(), expand_image_pads(), VisionCtx, d_map, d_rows (+74 more)

### Community 221 - "src/poly/engine.hpp #221"
Cohesion: 0.02
Nodes (108): Dev, n_in, n_out, p, planar, scale, type, Buf (+100 more)

### Community 222 - "src/poly/fattn.cu #222"
Cohesion: 0.03
Nodes (100): ck(), fdec_nvfp4(), fdec_xor_enabled(), fdec_xor_ring_f16(), fdec_xor_ring_q8(), fdec_xor_warmup(), ensure_fdec_xor_attr(), ensure_fdec_xor_ring_attr() (+92 more)

### Community 223 - "third_party/strata-llama/ggml #223"
Cohesion: 0.03
Nodes (89): ggml_backend_buffer_reset(), ggml_backend_buffer_is_meta(), ggml_backend_buffer_type_i, ggml_backend_buft_is_meta(), ggml_backend_dev_is_meta(), ggml_backend_is_meta(), ggml_backend_meta, ggml_backend_meta_alloc_ctx_tensors_from_buft() (+81 more)

### Community 224 - "third_party/strata-ggml/ggml #224"
Cohesion: 0.03
Nodes (83): ggml_new_f32(), ggml_new_i32(), ggml_set_f32(), ggml_set_i32(), exp_ps_sve(), ggml_float, ggml_gelu_f32(), ggml_gelu_quick_f32() (+75 more)

### Community 225 - "src/split/src #225"
Cohesion: 0.03
Nodes (69): expert_residency(), ExpertResidency, count, moved, resident, convert_threads(), Stager::Stager(), end (+61 more)

### Community 226 - "third_party/strata-llama/src #226"
Cohesion: 0.03
Nodes (34): llama_batch_allocr, batch, debug, has_cpl, n_embd, n_outputs, n_pos_per_embd, n_seq_id (+26 more)

### Community 227 - "metal/src/gpu #227"
Cohesion: 0.07
Nodes (105): alloc_log(), allocated_bytes(), begin_capture(), bell_begin_pass(), bell_record_signal(), bell_record_wait(), bell_signal_host(), bell_unwind_host() (+97 more)

### Community 228 - "third_party/strata-llama/ggml #228"
Cohesion: 0.03
Nodes (66): tensor_traits, balance211(), div_up(), parallel_for(), parallel_for_ggml(), qtype_has_amx_kernels(), acc_C, acc_C<block_q8_0, block_q4_0, is_acc> (+58 more)

### Community 229 - "third_party/strata-llama/vendor #229"
Cohesion: 0.02
Nodes (93): subprocess_handle, alive, created, feeder, proc, LPOVERLAPPED, LPPROC_THREAD_ATTRIBUTE_LIST, LPPROCESS_INFORMATION (+85 more)

### Community 230 - "third_party/strata-llama/ggml #230"
Cohesion: 0.03
Nodes (70): ggml_backend_buft_is_host(), extra_buffer_type, get_tensor_traits(), ggml_amx_init(), ggml_backend_amx_buffer_clear(), ggml_backend_amx_buffer_free_buffer(), ggml_backend_amx_buffer_get_base(), ggml_backend_amx_buffer_init_tensor() (+62 more)

### Community 231 - "src/split/src #231"
Cohesion: 0.03
Nodes (62): BatchDecoder, BatchDecoder::BatchDecoder(), batched_draft_, blocked_, blocked_streak_, capture_ms_, cost_, Emitted (+54 more)

### Community 232 - "metal/poly_tests/basinkv_paged_test.cpp #232"
Cohesion: 0.04
Nodes (79): check_gpu(), Data, d_k, d_pos, d_q, d_v, kv, n (+71 more)

### Community 233 - "third_party/zstd-dec/decompress #233"
Cohesion: 0.05
Nodes (69): ZSTD_wrappedPtrAdd(), ZSTD_wrappedPtrDiff(), ZSTD_wrappedPtrSub(), void(), ERR_isError(), BYTE, ZSTD_copy16(), ZSTD_copy8() (+61 more)

### Community 234 - "metal/src/engine #234"
Cohesion: 0.02
Nodes (106): PromptBufs, al, bcnt, be, bo, boff, C, dn3 (+98 more)

### Community 235 - "src/poly/dflash2_poly.hpp #235"
Cohesion: 0.03
Nodes (62): DFlash2Drafter::bound(), DFlash2Drafter::codebook_q4(), DFlash2Drafter::device(), DFlash2Drafter::draft(), DFlash2Drafter::landing(), DFlash2Drafter::loaded(), DFlash2Drafter::max_drafts(), DFlash2Drafter::stream() (+54 more)

### Community 236 - "src/poly/deepseek4.hpp #236"
Cohesion: 0.02
Nodes (85): DeepSeek4::begin_pass(), DeepSeek4::card_row_bytes(), DeepSeek4::extra_bytes(), DeepSeek4::streams(), DeepSeek4::widest(), DeepSeek4, ag_, att_ (+77 more)

### Community 237 - "third_party/strata-ggml/ggml #237"
Cohesion: 0.03
Nodes (90): ggml_time_init(), ggml_time_us(), dup_graph(), ggml_opt_context, allocated_graph, allocated_graph_copy, backend_sched, buf_cpu (+82 more)

### Community 238 - "third_party/strata-gguf-py/converter #238"
Cohesion: 0.02
Nodes (14): BaichuanModel, BitnetModel, Cohere2Model, Cohere2MoeModel, CommandR2Model, DeciModel, LLaDAModel, LLaDAMoEModel (+6 more)

### Community 239 - "third_party/strata-gguf-py/converter #239"
Cohesion: 0.03
Nodes (10): DreamModel, GrokModel, LagunaModel, MPTModel, OrionModel, ARwkv7Model, Rwkv6Model, RWKV6Qwen2Model (+2 more)

### Community 240 - "src/hy4flash/sycl #240"
Cohesion: 0.02
Nodes (72): DevCaps, eu_count, global_mem, has_graph, has_sg16, has_sg32, has_sg8, has_xmx_sg16 (+64 more)

### Community 241 - "src/poly/dflash2_poly.cu #241"
Cohesion: 0.04
Nodes (63): check_kernel(), DFlash2Drafter::validate_taps(), embed_fn, JsonParser, i_, JsonVal, arr, b (+55 more)

### Community 242 - "src/hy4flash/metal #242"
Cohesion: 0.03
Nodes (69): Arg, buf, bytes, off, Buffer, bias, bytes, chunks (+61 more)

### Community 243 - "third_party/strata-llama/ggml #243"
Cohesion: 0.04
Nodes (96): dfloat2, ggml_sycl_e8m0_to_fp32(), ggml_sycl_ue4m3_to_fp32(), convert_unary_nc(), convert_unary_nc_sycl(), convert_unary_sycl(), dequantize_block(), dequantize_block_nc() (+88 more)

### Community 244 - "third_party/strata-llama/ggml #244"
Cohesion: 0.07
Nodes (99): ggml_sycl_mul_mat_vec_q_glu_reorder(), ggml_sycl_mul_mat_vec_q_id(), ggml_sycl_mul_mat_vec_q_id_reorder(), ggml_sycl_op_mul_mat_vec_q(), launch_mul_mat_vec_q_moe(), launch_mul_mat_vec_q_moe_reorder(), launch_mul_mat_vec_q_reorder_glu(), launch_mul_mat_vec_q_reorder_glu_impl() (+91 more)

### Community 245 - "src/split/src #245"
Cohesion: 0.04
Nodes (75): own(), on_prefill_chunk, CUdeviceptr, cuGetErrorString(), cuInit(), CUresult, CUstream, cuStreamWaitValue32() (+67 more)

### Community 246 - "src/poly/qwen4_gdn_prompt.cu #246"
Cohesion: 0.04
Nodes (96): __bfloat16_as_ushort(), __float2bfloat16_rn(), __nv_bfloat16, __nv_bfloat162, __nv_cvt_float_to_fp8(), __nv_cvt_fp8_to_halfraw(), __nv_fp8_interpretation_t, __NV_E4M3 (+88 more)

### Community 247 - "include/strata/core #247"
Cohesion: 0.02
Nodes (99): ExpertDispatch, act, act_multi, cache, cache_admitted, cache_base, cache_blob, cache_fail (+91 more)

### Community 248 - "include/strata/poly #248"
Cohesion: 0.03
Nodes (91): compute_kv_step_bytes(), compute_vpool_claim_step(), DxgiReclaimTracker, active_, baseline_usage_bytes_, evaluate_vram_budget(), KvStepEntry, bytes (+83 more)

### Community 249 - "src/poly/mmq_own.cu #249"
Cohesion: 0.04
Nodes (77): ggml_cuda_get_device(), ggml_cuda_info(), ggml_cuda_parse_amd_id(), parse_hex(), ck(), Mmq::fits(), Mmq::give(), Mmq::half_sums() (+69 more)

### Community 250 - "src/poly/lfm2moe.hpp #250"
Cohesion: 0.02
Nodes (78): attend_split_floats(), Lfm2Moe::alloc_caches(), Lfm2Moe::assign_scratch(), Lfm2Moe::begin_pass(), Lfm2Moe::card_row_bytes(), Lfm2Moe::recurrent_floats(), Lfm2Moe::widest(), Lfm2Moe (+70 more)

### Community 251 - "third_party/strata-ggml/ggml #251"
Cohesion: 0.02
Nodes (103): ggml_op, GGML_OP_ACC, GGML_OP_ADD, GGML_OP_ADD1, GGML_OP_ADD_ID, GGML_OP_ADD_REL_POS, GGML_OP_ARANGE, GGML_OP_ARGMAX (+95 more)

### Community 252 - "third_party/strata-llama/ggml #252"
Cohesion: 0.02
Nodes (103): ggml_op, GGML_OP_ACC, GGML_OP_ADD, GGML_OP_ADD1, GGML_OP_ADD_ID, GGML_OP_ADD_REL_POS, GGML_OP_ARANGE, GGML_OP_ARGMAX (+95 more)

### Community 253 - "src/kernels/cuda #253"
Cohesion: 0.03
Nodes (93): QsaScoreGroups, dead, first, ng, ntok, pooled, QsaScoreRows, dead (+85 more)

### Community 254 - "src/prefill/prefill.cpp #254"
Cohesion: 0.02
Nodes (72): Alloc, base, cap, count_only, failed_bytes, granule, owned, spill (+64 more)

### Community 255 - "include/strata/spec #255"
Cohesion: 0.02
Nodes (58): DraftPolicy, bad_, bk_, busy_age_, cal_, calib_fresh_only_, calib_on_, cbad_ (+50 more)

### Community 256 - "metal/poly_tests/basinkv_parity.cpp #256"
Cohesion: 0.10
Nodes (90): check_gpu(), count_gathered_tagged(), expect_throws(), expect_true(), f16_bits_to_f32(), fill_block_tagged_kv(), fwht_block_f64(), main() (+82 more)

### Community 257 - "src/hy4flash/sycl #257"
Cohesion: 0.05
Nodes (66): hook(), Q, d2h(), dalloc(), dev_bytes_allocated(), dfree(), dzero(), h2d() (+58 more)

### Community 258 - "third_party/strata-llama/vendor #258"
Cohesion: 0.04
Nodes (35): empty(), get_error_message(), get_number_float(), get_number_unsigned(), get_position(), get_string(), get_token_string(), handle_diagnostic_positions_for_json_value() (+27 more)

### Community 259 - "third_party/strata-llama/ggml #259"
Cohesion: 0.06
Nodes (86): dot(), block_q_n_dot_y(), helper_mv_reduce_and_write(), kernel_mul_mv2_disp_t, kernel_mul_mv_disp_t, kernel_mul_mv_ext_q4_f32_disp(), kernel_mul_mv_ext_q4_f32_impl(), kernel_mul_mv_ext_q4x4_f32_disp() (+78 more)

### Community 260 - "metal/src/poly #260"
Cohesion: 0.03
Nodes (77): align256(), Clock, dmtp_source(), DmtpArgs, f, i64, n, p (+69 more)

### Community 261 - "src/prefill/prefill.cpp #261"
Cohesion: 0.02
Nodes (95): PeerPrefill, adds, adds_at, adds_cap, back_at, back_rows, bounds, bounds_host (+87 more)

### Community 262 - "third_party/strata-llama/ggml #262"
Cohesion: 0.05
Nodes (85): ggml_decode_q4scales_and_mins_for_mmla(), ggml_vec_dot_iq1_m_q8_K(), ggml_vec_dot_iq1_s_q8_K(), ggml_vec_dot_iq2_s_q8_K(), ggml_vec_dot_iq2_xs_q8_K(), ggml_vec_dot_iq2_xxs_q8_K(), ggml_vec_dot_iq3_s_q8_K(), ggml_vec_dot_iq3_xxs_q8_K() (+77 more)

### Community 263 - "src/split/src #263"
Cohesion: 0.02
Nodes (93): CardW, bytes, dev, ec, ec_host_dn, ec_host_gu, ec_owner0, ec_slot0 (+85 more)

### Community 264 - "third_party/strata-llama/ggml #264"
Cohesion: 0.03
Nodes (70): data_layout, DATA_LAYOUT_I_MAJOR, DATA_LAYOUT_I_MAJOR_MIRRORED, DATA_LAYOUT_I_MAJOR_SCRAMBLED, DATA_LAYOUT_J_MAJOR, DATA_LAYOUT_J_MAJOR_MIRRORED, __forceinline__ tile<16, 16, half2, DATA_LAYOUT_I_MAJOR> unscramble(), __forceinline__ tile<16, 8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED> get_half2() (+62 more)

### Community 265 - "metal/src/poly #265"
Cohesion: 0.05
Nodes (88): gpu_pruning_nan_safety(), rms_norm(), sum_threads(), blocks(), conv_norm(), ds2_cat(), ds2_conv(), ds2_select() (+80 more)

### Community 266 - "metal/src/engine #266"
Cohesion: 0.02
Nodes (94): Window::PromptGemm, al, bcnt, be, bo, boff, dn_v3, emb (+86 more)

### Community 267 - "third_party/strata-llama/src #267"
Cohesion: 0.04
Nodes (55): ggml_fopen(), ggml_mbstowcs(), llama_io_read_file, file, size_read, temp_buffer, format(), align_range() (+47 more)

### Community 268 - "third_party/strata-llama/tools #268"
Cohesion: 0.03
Nodes (56): clip_model_n_temporal_merge(), string_format(), bitmap, bitmap_ptr, bitmaps, entries, mtmd_bitmap, mtmd_bitmap (+48 more)

### Community 269 - "third_party/strata-llama/ggml #269"
Cohesion: 0.05
Nodes (81): bytes_from_bits_16(), bytes_from_bits_32(), bytes_from_nibbles_32(), get_scale_shuffle(), get_scale_shuffle_k4(), get_scale_shuffle_q3k(), ggml_vec_dot_iq1_m_q8_K(), ggml_vec_dot_iq1_s_q8_K() (+73 more)

### Community 270 - "src/kernels/cuda #270"
Cohesion: 0.04
Nodes (81): Df2Mat, n_out, q4, w, y, main(), dev(), main() (+73 more)

### Community 271 - "third_party/strata-llama/src #271"
Cohesion: 0.04
Nodes (53): ggml_rope_ext_back(), ggml_rope_set_offset(), llm_graph_input_dsv4, comp_input, k_rot, kq_mask, state_persist_dst_idxs, state_persist_src_idxs (+45 more)

### Community 272 - "third_party/zstd-dec/decompress #272"
Cohesion: 0.07
Nodes (70): BIT_addBits(), BIT_addBitsFast(), BIT_closeCStream(), BIT_CStream_t, BIT_DStream_status, BIT_DStream_status BIT_reloadDStream(), BIT_DStream_status BIT_reloadDStream_internal(), BIT_DStream_status BIT_reloadDStreamFast() (+62 more)

### Community 273 - "src/poly/fattn_mma.cuh #273"
Cohesion: 0.05
Nodes (75): ggml_cuda_get_physical_warp_size(), make_setup(), bytes_rc(), cp_async_wait_all(), fastdiv(), fastmodulo(), flash_attn_ext_f16(), get_half2() (+67 more)

### Community 274 - "third_party/strata-llama/src #274"
Cohesion: 0.05
Nodes (66): decode_utf8(), is_char_element(), is_digit_char(), is_word_char(), llama_grammar, llama_grammar_accept(), llama_grammar_accept_chr(), llama_grammar_accept_impl() (+58 more)

### Community 275 - "metal/src/q36 #275"
Cohesion: 0.03
Nodes (29): Gemm::init(), mk_gdn_dense(), vhead_bitplane_argmax(), vhead_bitplane_bytes(), vhead_bitplane_create(), vhead_bitplane_destroy(), experts_native_ext(), fits() (+21 more)

### Community 276 - "metal/src/poly #276"
Cohesion: 0.07
Nodes (84): atomic_add_u64(), b_ballot_32(), bkv_append_decode_token(), bkv_append_decode_token_q8(), bkv_cold_idx(), bkv_copy_f32_to_f16_rows(), bkv_copy_to_q8_rows_t(), bkv_dequant_q8_to_f16_rows() (+76 more)

### Community 277 - "src/poly/sampler.hpp #277"
Cohesion: 0.04
Nodes (65): check(), count_of(), filled(), main(), prompt(), row_after(), cosine_sim(), f16_bits_to_f32() (+57 more)

### Community 278 - "sycl/src/poly #278"
Cohesion: 0.04
Nodes (84): InkAttnRows, keys, parts, vals, InkQkv, alpha, at, dim (+76 more)

### Community 279 - "src/core/mtp.cpp #279"
Cohesion: 0.03
Nodes (66): chain_rule_, DraftResult, budget, generated, qsa_kv_hybrid(), qsa_kv_int8(), qsa_set_kv_hybrid(), qsa_set_kv_int8() (+58 more)

### Community 280 - "src/split/src #280"
Cohesion: 0.05
Nodes (72): k_q8s(), q8s_block(), q8s_pick(), q8s_seg(), Q8Segs, d, end, out (+64 more)

### Community 281 - "third_party/strata-llama/tools #281"
Cohesion: 0.02
Nodes (87): clip_layer, attn_k_rel_w, attn_post_norm_w, attn_pre_norm_w, attn_rel_pos_emb, attn_sinks, conv_dw_b, conv_dw_w (+79 more)

### Community 282 - "sycl/src/poly #282"
Cohesion: 0.05
Nodes (59): attend(), attend_dec_kernel(), attend_dec_on(), attend_join(), attend_kernel(), conv4_silu(), copy2(), copy3() (+51 more)

### Community 283 - "third_party/strata-llama/src #283"
Cohesion: 0.03
Nodes (34): llama_memory_recurrent_context::apply(), llama_memory_recurrent_context::get_status(), llama_memory_recurrent_context::get_ubatch(), llama_memory_recurrent_context::next(), llama_memory_recurrent::get_can_shift(), llama_memory_recurrent::init_full(), llama_memory_recurrent::memory_breakdown(), llama_memory_recurrent (+26 more)

### Community 284 - "third_party/strata-llama/src #284"
Cohesion: 0.03
Nodes (30): llama_swa_type, LLAMA_SWA_TYPE_CHUNKED, LLAMA_SWA_TYPE_NONE, LLAMA_SWA_TYPE_STANDARD, LLAMA_SWA_TYPE_SYMMETRIC, llama_kv_cache_dsa::llama_kv_cache_dsa(), llama_kv_cache_msa_context::get_status(), llama_kv_cache_msa_context::get_ubatch() (+22 more)

### Community 285 - "metal/src/gpu #285"
Cohesion: 0.03
Nodes (73): build_unique_hold(), enc_ensure_capacity(), EventImpl, state, EventState, completion, mu, owner_id (+65 more)

### Community 286 - "src/core/vmm.cpp #286"
Cohesion: 0.04
Nodes (61): VmmChunk, VmmRange, h_, ElasticPool, n_slots, off, page_size, per_slot (+53 more)

### Community 287 - "include/strata/artifact #287"
Cohesion: 0.05
Nodes (50): check_architecture(), check_architecture_qwen35moe(), check_engine_architecture(), geometry_unsupported(), ggml_type_name(), GgufFile, base_, meta_ (+42 more)

### Community 288 - "third_party/strata-llama/vendor #288"
Cohesion: 0.05
Nodes (79): ma_biquad_float_to_fp(), ma_expd(), ma_hpf, ma_hpf1, ma_hpf1_config, ma_hpf1_config_init(), ma_hpf1_get_heap_layout(), ma_hpf1_get_heap_size() (+71 more)

### Community 289 - "sycl/src/poly #289"
Cohesion: 0.08
Nodes (75): Event, GraphExec, any_queue(), begin_capture(), capture_mu(), captures(), copy_done(), default_queue() (+67 more)

### Community 290 - "third_party/strata-llama/vendor #290"
Cohesion: 0.06
Nodes (51): reference, at(), back(), begin(), cbegin(), cend(), compares_unordered(), contains() (+43 more)

### Community 291 - "sycl/src/core #291"
Cohesion: 0.05
Nodes (51): progress_tick(), _mm_pause(), _mm_sfence(), Verifier::pl_stage(), ngram_mixed(), ngram_rows(), diag_active_verifier(), intel_i915_gpu() (+43 more)

### Community 292 - "third_party/strata-gguf-py/gguf #292"
Cohesion: 0.04
Nodes (12): ChatGLMModel, TokenType, BaseVocab, BpeVocab, bytes_to_unicode(), LlamaHfVocab, MistralTokenizerType, MistralVocab (+4 more)

### Community 293 - "third_party/strata-ggml/ggml #293"
Cohesion: 0.03
Nodes (71): ggml_cpu_try_fuse_ops(), ggml_can_fuse_subgraph_ext(), ggml_fp32_to_bf16_row_ref(), ggml_graph_cpy(), ggml_graph_get_grad_acc(), ggml_is_constant(), ggml_node_list_find_tensor(), ggml_visit_parents_graph() (+63 more)

### Community 294 - "src/kernels/cpu #294"
Cohesion: 0.05
Nodes (63): dot_rows(), dot_rows_nt(), dot_rows_wide(), dot_rows_x(), dot_rows_x_nt(), Fmt, Fmt<16>, bytes (+55 more)

### Community 295 - "src/program/generate.cpp #295"
Cohesion: 0.03
Nodes (60): AdaptRun, ok, th, ckpt_pool_cap_env(), ckpt_pool_ready_default(), ckpt_pool_ready_env(), DecSnap, actq (+52 more)

### Community 296 - "third_party/strata-llama/vendor #296"
Cohesion: 0.04
Nodes (49): accept(), add(), adl_serializer, array(), basic_json(), binary(), clear(), crbegin() (+41 more)

### Community 297 - "sycl/include/dpct #297"
Cohesion: 0.06
Nodes (39): byte_to_element_number(), char2jobsvd(), element_number_to_byte(), ElementType, ElementType<std::complex<T>>, geqrf_impl, geqrf_scratchpad_size_impl, gesvd_conj_impl (+31 more)

### Community 298 - "sycl/src/kernels #298"
Cohesion: 0.06
Nodes (72): f16_from_f32(), f32_from_f16(), check(), fwht256_cuda(), fwht256_kernel(), kv_append_q4(), kv_append_q4_batch_kernel(), kv_append_q4_kernel() (+64 more)

### Community 299 - "src/kernels/cuda #299"
Cohesion: 0.04
Nodes (69): gfx_arch_is(), gfx_arch_is_discrete_rdna3(), gfx_arch_is_gfx1151(), gfx_arch_is_gfx11_wmma(), gfx_arch_is_gfx12(), gfx_arch_is_rdna2(), scores_thread_arch(), rdna_gr_enabled() (+61 more)

### Community 300 - "metal/src/poly #300"
Cohesion: 0.03
Nodes (57): act_f16(), dq_f16(), DqArgs, n_in, n_out, perm, row_bytes, gemm_f16() (+49 more)

### Community 301 - "sycl/include/poly_compat #301"
Cohesion: 0.06
Nodes (78): bad(), cudaDeviceCanAccessPeer(), cudaDeviceDisablePeerAccess(), cudaDeviceEnablePeerAccess(), cudaDeviceGetAttribute(), cudaDeviceGetP2PAttribute(), cudaDeviceGetStreamPriorityRange(), cudaDeviceP2PAttr (+70 more)

### Community 302 - "third_party/strata-llama/ggml #302"
Cohesion: 0.08
Nodes (64): ceil_div(), cpy_blck_q_q(), cpy_f32_f16(), cpy_f32_q(), cpy_q_f32(), cpy_q_q(), ggml_cpy_bf16_bf16_sycl(), ggml_cpy_bf16_f16_sycl() (+56 more)

### Community 303 - "third_party/strata-llama/tools #303"
Cohesion: 0.08
Nodes (32): clip_image_convert_f32_to_u8(), clip_image_save_to_bmp(), clip_image_write_image_to_ppm(), clip_image_u8, buf, nx, ny, resize_algo (+24 more)

### Community 304 - "src/kernels/cuda #304"
Cohesion: 0.03
Nodes (53): i2f_small(), IlIQ4XS, HAS_PF, PM, RP, blk, qs, sl (+45 more)

### Community 305 - "third_party/strata-llama/src #305"
Cohesion: 0.03
Nodes (29): llama_kv_cache_dsa_context::apply(), llama_kv_cache_dsa_iswa_context::apply(), llama_kv_cache_iswa_context::apply(), llama_kv_cache_msa_context::apply(), llama_memory_hybrid_context::apply(), llama_memory_hybrid_context::get_ubatch(), llama_memory_hybrid_context::llama_memory_hybrid_context(), llama_memory_hybrid::get_can_shift() (+21 more)

### Community 306 - "sycl/include/dpct #306"
Cohesion: 0.04
Nodes (44): __buffer_allocator, device_delete(), device_iterator, idx, mode, device_new(), device_pointer, device_pointer_base (+36 more)

### Community 307 - "sycl/include/dpct #307"
Cohesion: 0.06
Nodes (28): data_ser<T, typename std::enable_if<std::is_array<T>::value>::type>, data_ser<T*, void>, logger, arr, json_ss, opf, data_ser, data_ser<char *> (+20 more)

### Community 308 - "src/kernels/spec_proposal_parity.cpp #308"
Cohesion: 0.04
Nodes (68): draw_matches(), make_packet(), mask_row(), mass_at(), probability(), RootChoice, eligible, rescue_id (+60 more)

### Community 309 - "include/strata/core #309"
Cohesion: 0.03
Nodes (64): LoadStats, bytes, copy_seconds, error, layer_checksums, layers, ok, read_seconds (+56 more)

### Community 310 - "include/strata/kernels #310"
Cohesion: 0.04
Nodes (76): kv_hybrid_k_half(), kv_hybrid_v_half(), KvHostPools, k_pool, k_q, k_q4, k_scale, v_pool (+68 more)

### Community 311 - "src/poly/dense_tc.hpp #311"
Cohesion: 0.06
Nodes (57): __bfloat162float(), cs(), DenseTc::ensure_q8_act(), DenseTc::ensure_q8_wscale(), DenseTc::ensure_w(), DenseTc::ensure_x(), DenseTc::mul(), DenseTc::mul_pair() (+49 more)

### Community 312 - "src/poly/shared_prefix_writer.hpp #312"
Cohesion: 0.03
Nodes (55): SharedPrefixDiskWriterT, active_, completed_, CompletedSave, at, path_utf8, tokens, cv_ (+47 more)

### Community 313 - "sycl/include/poly_compat #313"
Cohesion: 0.03
Nodes (36): dp4a(), dim3, x, y, z, __dp4a(), __float_as_int(), __int_as_float() (+28 more)

### Community 314 - "third_party/strata-llama/tools #314"
Cohesion: 0.03
Nodes (69): clip_flash_attn_type, CLIP_FLASH_ATTN_TYPE_AUTO, CLIP_FLASH_ATTN_TYPE_DISABLED, CLIP_FLASH_ATTN_TYPE_ENABLED, clip_free(), clip_get_hparams(), clip_set_debug_output_embeddings(), main() (+61 more)

### Community 315 - "include/strata/quant #315"
Cohesion: 0.04
Nodes (70): dot_kernel_on(), DotFn, DotKernel, act, arith, fn, isa, name (+62 more)

### Community 316 - "src/hy4flash/sycl #316"
Cohesion: 0.05
Nodes (73): h2f_bits(), ld16(), siluf_(), sk_half(), sk_q(), sk_sb_bytes(), sk_weight(), dispatch_xmx_fmt() (+65 more)

### Community 317 - "sycl/include/dpct #317"
Cohesion: 0.03
Nodes (41): exchange, blocked_offset, INSERT_PADDING, _local_memory, LOG_LOCAL_MEMORY_BANKS, scatter_offset, begin, striped_offset (+33 more)

### Community 318 - "sycl/src/core #318"
Cohesion: 0.03
Nodes (65): bounded_wait(), wait_record_arm(), wait_record_read(), wait_site_name(), WaitExpiry, count, epoch, site (+57 more)

### Community 319 - "third_party/strata-llama/ggml #319"
Cohesion: 0.06
Nodes (46): bf16_to_f32(), f16_to_f32(), f32_to_bf16(), f32_to_f16(), ggml_fa_tile_config, KV, Q, type_conversion_table (+38 more)

### Community 320 - "sycl/serve/server_intel.py #320"
Cohesion: 0.04
Nodes (33): check_cli_rejections(), main(), parked_bytes_from_log(), ServeProc, test_bf16_and_session_compat(), test_disk_spill_restore_lock_and_corrupt(), test_park_checkpoints(), install_logprobs() (+25 more)

### Community 321 - "third_party/strata-gguf-py/gguf #321"
Cohesion: 0.04
Nodes (5): AddMetadataDialog, ArrayEditorDialog, GGUFEditorWindow, main(), TokenizerEditorDialog

### Community 322 - "metal/src/gpu #322"
Cohesion: 0.03
Nodes (65): Completion, completed, cv, failed, mu, pending_host_funcs, timeline, ProfCatAccum (+57 more)

### Community 323 - "sycl/src/kernels #323"
Cohesion: 0.05
Nodes (51): bf16_to_fp32(), dequantize_bf16(), dequantize_f16(), dequantize_iq4_nl(), dequantize_iq4_xs(), dequantize_q2_0(), dequantize_q3_K(), dequantize_q4_0() (+43 more)

### Community 324 - "sycl/src/poly #324"
Cohesion: 0.04
Nodes (58): Kvq8, codes, rs, scales, ss, attend_batch(), attend_keys(), attend_batch_mkl() (+50 more)

### Community 325 - "src/quant/dequant.cpp #325"
Cohesion: 0.05
Nodes (51): test_q4_k_roundtrip(), can_dequant(), dequant_iq1_m(), dequant_iq1_s(), dequant_iq2_s(), dequant_iq2_xs(), dequant_iq2_xxs(), dequant_iq3_s() (+43 more)

### Community 326 - "third_party/strata-llama/src #326"
Cohesion: 0.03
Nodes (47): llama_io_read_device, buf_size, ptr, read_info, offset, ptr, tensor, rinfos (+39 more)

### Community 327 - "src/poly/qwen4_lm_head_sm120.cu #327"
Cohesion: 0.05
Nodes (66): likeliest(), likeliest_rows(), Qwen4::on_loaded(), atomic_max_float(), Q4BitplaneHead, decode_q6k_elem(), exact_dot_dispatch(), exact_dot_q45_k_warp() (+58 more)

### Community 328 - "sycl/include/dpct #328"
Cohesion: 0.04
Nodes (40): estimate_size(), fft_direction, backward, forward, fft_engine, _batch, _bwd_dist, _bwd_strides (+32 more)

### Community 329 - "src/poly/hip_prefill_fp32_test.cu #329"
Cohesion: 0.04
Nodes (54): cublasGemmEx(), cublasGemmStridedBatchedEx(), cublasSetMathMode(), cublas_pf(), cublas_pf_min_m(), cublas_pf_mode(), CublasPfState, base (+46 more)

### Community 330 - "src/poly/conversation_disk_store.hpp #330"
Cohesion: 0.03
Nodes (45): DiskConversationStore::close(), DiskConversationStore::free_space_bytes(), DiskConversationStore::queued_bytes(), DiskConversationStore, busy_, clock_, cv_, direct_waiting_ (+37 more)

### Community 331 - "third_party/strata-llama/src #331"
Cohesion: 0.03
Nodes (57): llama_vocab, get_overlapping_token_sequences(), llama_sampler_adaptive_p, decay, original_probs, pending_token_id, pending_token_idx, rng (+49 more)

### Community 332 - "third_party/strata-llama/ggml #332"
Cohesion: 0.04
Nodes (66): graph_copy_dup_tensor(), ggml_backend_meta_graph_compute(), ggml_graph_cpy(), ggml_graph_get_grad_acc(), ggml_reset(), ggml_visit_parents_graph(), fp32_from_bits(), fp32_to_bits() (+58 more)

### Community 333 - "sycl/include/dpct #333"
Cohesion: 0.08
Nodes (51): asum(), axpy(), copy(), deduce_compute_mode(), descriptor, _mm, descriptor_ptr, _queue_ptr (+43 more)

### Community 334 - "third_party/strata-llama/tools #334"
Cohesion: 0.05
Nodes (55): mtmd_helper_video, info, decode_webp_with_ffmpeg(), mtmd_helper_video, mtmd_helper_video_info, is_audio_file(), is_webp_file(), mtmd_helper_bitmap_init_from_buf() (+47 more)

### Community 335 - "src/prefill/dense_fp4_tc.cu #335"
Cohesion: 0.04
Nodes (50): DenseTc::thin_gemm(), f32_to_bf16_rne(), f32_to_bf16_scalar_kernel(), f32_to_bf16_vec4_kernel(), th_at(), th_cp16(), th_ldsm4(), th_mma() (+42 more)

### Community 336 - "src/poly/spill.hpp #336"
Cohesion: 0.03
Nodes (49): MarkSlice, pin, pos, RowSegSlice, byte_len, desc, pin, ConvRowSegDesc (+41 more)

### Community 337 - "third_party/strata-llama/ggml #337"
Cohesion: 0.03
Nodes (17): ggml_cuda_syncwarp(), warp_reduce_any(), quantize_q8_1_to_shared(), ggml_cuda_fattn_vec_get_nthreads_device(), ggml_cuda_fattn_vec_get_nthreads_host(), __launch_bounds__(), ggml_cuda_launch_mm_ids_helper(), __launch_bounds__() (+9 more)

### Community 338 - "src/split/src #338"
Cohesion: 0.03
Nodes (59): k_pf_attn_merge(), dot8i(), grid_sync(), hc_bar_mod(), hc_launch(), HcArgs, bar, bo (+51 more)

### Community 339 - "src/image/te #339"
Cohesion: 0.04
Nodes (62): Qwen3VlTeStats, encode_ms, peak_bytes, streamed, weight_bytes, decode(), encode_impl(), main() (+54 more)

### Community 340 - "sycl/src/kernels #340"
Cohesion: 0.04
Nodes (70): SForm, act_kind, code_bias, code_bits, codebook, group_elems, has_offset, NativeSharedWeights (+62 more)

### Community 341 - "src/hy4flash/sycl #341"
Cohesion: 0.03
Nodes (52): d2d(), SyPeerExperts, d_ptr_, h_pf_z_, MAX_DEC_PAIRS, MAX_DEC_T, MAX_PF_PAIRS, MAX_PF_TILE_T (+44 more)

### Community 342 - "sycl/src/kernels #342"
Cohesion: 0.05
Nodes (56): choose_mode(), Layout, cnt, n, row0, tile0, Workspace, dh (+48 more)

### Community 343 - "src/hy4flash/run #343"
Cohesion: 0.03
Nodes (61): EPrep, err, fm0, fut, ok, ok_rest, p0, pending (+53 more)

### Community 344 - "include/strata/core #344"
Cohesion: 0.03
Nodes (57): ForesightSwap, admit, budget, busy, card_dev, card_mem, card_round, card_stream (+49 more)

### Community 345 - "src/kernels/cpu #345"
Cohesion: 0.05
Nodes (56): even_signs4(), EvenSigns, v, Fmt32, Fmt32<118>, bytes, K, Fmt32<121> (+48 more)

### Community 346 - "src/poly/guesses.hpp #346"
Cohesion: 0.05
Nodes (44): test_guesses_mtp_bins(), draft_cum_acc(), draft_keep(), DraftCumAdapt, base, cpu_scale, cur, kBase0 (+36 more)

### Community 347 - "src/poly/prefill_ttft_test.cpp #347"
Cohesion: 0.04
Nodes (9): main(), PrefillTestEngine, dummy_exp_, dummy_vram_, kRingExperts, require(), test_metal_stage_ring_plan_and_lifecycle(), test_select_sme_cold_only() (+1 more)

### Community 348 - "third_party/strata-llama/ggml #348"
Cohesion: 0.05
Nodes (59): ggml_prec, GGML_PREC_BF16, GGML_PREC_DEFAULT, GGML_PREC_F16, GGML_PREC_F32, GGML_PREC_Q4, GGML_PREC_Q8, GGML_PREC_UNDEFINED (+51 more)

### Community 349 - "src/poly/kolibri1.hpp #349"
Cohesion: 0.03
Nodes (52): DeepSeek4::assign_scratch(), Flint::assign_scratch(), Glm5Next::assign_scratch(), Kolibri1::assign_scratch(), Kolibri1::begin_pass(), Kolibri1::card_row_bytes(), Kolibri1::extra_bytes(), Kolibri1::widest() (+44 more)

### Community 350 - "third_party/strata-gguf-py/converter #350"
Cohesion: 0.05
Nodes (13): ConformerAudioModel, EmbeddingGemma, Gemma2Model, Gemma3Model, Gemma3NModel, Gemma3nVisionAudioModel, Gemma3VisionModel, Gemma4AssistantModel (+5 more)

### Community 351 - "third_party/strata-llama/ggml #351"
Cohesion: 0.07
Nodes (64): add_allocated_tensor(), aligned_offset(), alloc_tensor_range(), free_buffers(), get_node_buffer_id(), ggml_backend_alloc_ctx_tensors(), ggml_backend_alloc_ctx_tensors_from_buft(), ggml_backend_alloc_ctx_tensors_from_buft_impl() (+56 more)

### Community 352 - "third_party/strata-llama/src #352"
Cohesion: 0.04
Nodes (19): llama_kv_cache_dsa_context::get_ubatch(), llama_kv_cache_dsa::init_full(), llama_kv_cache_dsa::memory_breakdown(), llama_kv_cache_dsa_iswa_context::get_ubatch(), llama_kv_cache_dsa_iswa::get_can_shift(), llama_kv_cache_dsa_iswa::init_full(), llama_kv_cache_dsa_iswa::llama_kv_cache_dsa_iswa(), llama_kv_cache_dsa_iswa::memory_breakdown() (+11 more)

### Community 353 - "include/strata/core #353"
Cohesion: 0.04
Nodes (39): block_geometry(), tensor_payload_bytes(), BitplaneHeadHandle, NativeHead, bytes_, ev_done_, ev_in_, host_ (+31 more)

### Community 354 - "metal/include/metal_compat #354"
Cohesion: 0.03
Nodes (12): dim3, x, y, z, strata_dim3, x, y, z (+4 more)

### Community 355 - "src/qwen35/q36_engine.cu #355"
Cohesion: 0.05
Nodes (47): build_images(), wait, expert_blob(), fnv1a(), ImgKey, cell, hash, n (+39 more)

### Community 356 - "sycl/include/strata #356"
Cohesion: 0.03
Nodes (43): RemoteExperts, cache_, d_count_, d_dst_, d_meta_, d_out_, d_ptr_, d_q8_ (+35 more)

### Community 357 - "src/poly/conversation_disk_store.hpp #357"
Cohesion: 0.04
Nodes (42): PrefaultPool::cached_bytes(), PrefaultPool::cached_count(), PrefaultPool::drain(), PrefaultPool::worker(), DiskBlockSnapshot, block_index, data, existing_key (+34 more)

### Community 358 - "sycl/src/poly #358"
Cohesion: 0.06
Nodes (62): gemv_bf16(), mmq_halves_at(), block_sum_256(), F4, w, x, y, z (+54 more)

### Community 359 - "third_party/strata-llama/src #359"
Cohesion: 0.04
Nodes (59): llama_model_params, check_tensors, devices, kv_overrides, lazy_mode, load_mode, load_mtp, main_gpu (+51 more)

### Community 360 - "third_party/strata-llama/ggml #360"
Cohesion: 0.04
Nodes (26): device_info, _device_id, _frequency, _global_mem_cache_size, _global_mem_size, _host_unified_memory, _integrated, _local_mem_size (+18 more)

### Community 361 - "sycl/include/dpct #361"
Cohesion: 0.05
Nodes (24): async_dpct_memcpy(), dpct_memcpy(), dpct_memcpy_from_host(), dpct_memcpy_to_host(), external_mem_img_desc, channel, num_levels, size (+16 more)

### Community 362 - "sycl/include/dpct #362"
Cohesion: 0.03
Nodes (21): abs, abs_diff, add_sat, b, cbrt(), extend_absdiff(), extend_absdiff_sat(), extend_vabsdiff2() (+13 more)

### Community 363 - "metal/src/poly #363"
Cohesion: 0.03
Nodes (56): BasinKvBlockStore::BasinKvBlockStore(), BasinKvBlockStore::Impl, blk_codes, blk_scales, d_free_stack, d_free_top, d_refcount, deferred_lost (+48 more)

### Community 364 - "src/split/src #364"
Cohesion: 0.06
Nodes (64): fnx_vec_dot_iq2_s_q8_1(), fnx_vec_dot_iq3_s_q8_1(), fnx_vec_dot_iq3_xxs_q8_1(), iq_negate(), iq_sign_bytes(), vdot(), get_int_b2(), get_int_b4() (+56 more)

### Community 365 - "third_party/strata-llama/tools #365"
Cohesion: 0.03
Nodes (66): clip_get_projector_type(), projector_type, PROJECTOR_TYPE_COGVLM, PROJECTOR_TYPE_DEEPSEEK4V, PROJECTOR_TYPE_DEEPSEEKOCR, PROJECTOR_TYPE_DEEPSEEKOCR2, PROJECTOR_TYPE_DOTS3NOTE_A, PROJECTOR_TYPE_DOTS3NOTE_V (+58 more)

### Community 366 - "third_party/strata-llama/tools #366"
Cohesion: 0.05
Nodes (34): clip_image_size, height, width, mtmd_image_preprocessor, mtmd_image_preprocessor_deepseekocr, base_size, fuse_row, max_tiles (+26 more)

### Community 367 - "src/core/nv_defaults.cpp #367"
Cohesion: 0.06
Nodes (49): nv_chunk_card_ok(), nv_chunk_ceiling(), nv_chunk_ceiling_for_vram(), nv_chunk_step_down(), adapt_fetch_default_flag(), adapt_fetch_is_default(), nvfp4_fused_covers(), Nvfp4PrefillPath (+41 more)

### Community 368 - "include/strata/core #368"
Cohesion: 0.03
Nodes (38): PeerExperts, cache_, d_blocks_finished_, d_done_seq_, d_gate_vals_, d_meta_, d_out_, d_q8_ (+30 more)

### Community 369 - "third_party/strata-llama/ggml #369"
Cohesion: 0.04
Nodes (41): kernel_add_id(), kernel_bin_fuse_impl(), kernel_bin_fuse_t, kernel_repeat(), kernel_repeat_t, bfloat2x4, bfloat4x4, elu_approx() (+33 more)

### Community 370 - "src/poly/qwen4.hpp #370"
Cohesion: 0.03
Nodes (65): Block, a, alpha, beta, beta_alpha, conv, dt, gdn (+57 more)

### Community 371 - "src/prefill/prefill.cpp #371"
Cohesion: 0.03
Nodes (50): KvaTap, bf, dir, err, f, fp32, host, next_pos (+42 more)

### Community 372 - "sycl/include/dpct #372"
Cohesion: 0.04
Nodes (26): device_info, _device_id, _frequency, _global_mem_cache_size, _global_mem_size, _host_unified_memory, _image1d_max, _image2d_max (+18 more)

### Community 373 - "sycl/src/poly #373"
Cohesion: 0.07
Nodes (54): bf16_to_float(), dot4(), grf256_sg16(), Grf256Sg16, f, Q, q(), shfl_xor() (+46 more)

### Community 374 - "sycl/src/prefill #374"
Cohesion: 0.03
Nodes (66): PeerPrefill, back_at, back_rows, bounds, bounds_host, cap_rows, compact, ctx (+58 more)

### Community 375 - "third_party/strata-ggml/ggml #375"
Cohesion: 0.03
Nodes (52): ggml_backend, ggml_backend_buffer, ggml_backend_buffer_t, ggml_backend_buffer_type, ggml_backend_buffer_type_t, ggml_backend_t, ggml_cgraph, ggml_context (+44 more)

### Community 376 - "include/strata/core #376"
Cohesion: 0.03
Nodes (43): ForesightSwap, RouterLookahead, busy_, busy_us_, cv_, fs_, gen_, has_res_ (+35 more)

### Community 377 - "tests/core/model_family_test.cpp #377"
Cohesion: 0.04
Nodes (51): global_tensors(), layer_kind(), layer_tensors(), LayerKind, Attention, Gdn, Mtp, TensorWant (+43 more)

### Community 378 - "third_party/stb/stb_image.h #378"
Cohesion: 0.08
Nodes (59): stbi__convert_16_to_8(), stbi_convert_iphone_png_to_rgb(), stbi_convert_iphone_png_to_rgb_thread(), stbi_convert_wchar_to_utf8(), stbi__cpuid3(), stbi__do_zlib(), stbi_failure_reason(), stbi__float_postprocess() (+51 more)

### Community 379 - "third_party/strata-llama/ggml #379"
Cohesion: 0.05
Nodes (38): cp_async_cg_16(), cp_async_wait_all(), ggml_cuda_cvta_generic_to_shared(), fattn_mma_config, __device__, fattn_mma_config ggml_cuda_fattn_mma_get_config(), nbatch_combine, nbatch_fa (+30 more)

### Community 380 - "third_party/strata-llama/ggml #380"
Cohesion: 0.04
Nodes (43): block_q_t, block_q_t<GGML_TYPE_Q2_K>, traits, qi, qk, qr, vdr_mmvq, block_q_t<GGML_TYPE_Q3_K> (+35 more)

### Community 381 - "src/poly/main.cpp #381"
Cohesion: 0.03
Nodes (58): CoRead, n, seq, tokens, CacheFlags, conv_cache_dir, conv_cache_disk_mib, min_free_mib (+50 more)

### Community 382 - "src/hy4flash/run #382"
Cohesion: 0.04
Nodes (48): gpu_arch(), Dev, n, p, load_real_layer(), ref_attention(), RefIn, gate (+40 more)

### Community 383 - "src/core/native_dense.cpp #383"
Cohesion: 0.05
Nodes (40): NativeDense, allocated_, bytes_, layer_bytes_, packed_keys_, scratch_, weights_, alloc_bytes() (+32 more)

### Community 384 - "metal/tests/expert_parity.cpp #384"
Cohesion: 0.04
Nodes (59): Cfg, L, R, S, encode_layer(), Err, max_abs, max_ref (+51 more)

### Community 385 - "third_party/strata-llama/ggml #385"
Cohesion: 0.06
Nodes (39): amd_mfma_available(), amd_wmma_available(), turing_mma_available(), volta_mma_available(), best_fattn_kernel, BEST_FATTN_KERNEL_MMA_F16, BEST_FATTN_KERNEL_NONE, BEST_FATTN_KERNEL_TILE (+31 more)

### Community 386 - "sycl/include/dpct #386"
Cohesion: 0.04
Nodes (49): descriptor_ptr, epilogue_t, bgradb, bias, dgelu, gelu, gelu_aux, gelu_aux_bias (+41 more)

### Community 387 - "sycl/include/dpct #387"
Cohesion: 0.05
Nodes (24): create_image_wrapper(), image_channel, _channel_num, _channel_size, _total_size, _type, image_matrix, _channel (+16 more)

### Community 388 - "src/platform/memory.cpp #388"
Cohesion: 0.05
Nodes (39): LockResult, locked_bytes, locked_ranges, note, ok, page_align_range(), add_locked_overlap(), append_locked_range() (+31 more)

### Community 389 - "src/split/src #389"
Cohesion: 0.07
Nodes (44): CUdevice, CUdeviceptr, cuGetErrorString(), CUmemAccessDesc, cuMemAddressFree(), cuMemAddressReserve(), CUmemAllocationProp, cuMemCreate() (+36 more)

### Community 390 - "src/poly/engine.hpp #390"
Cohesion: 0.05
Nodes (23): PleMtpArgs, f, n, p, u64, q4_df2_eval_accept(), q4_mtp_pick(), gather_type_is_unquant() (+15 more)

### Community 391 - "src/quant/x86 #391"
Cohesion: 0.05
Nodes (40): generic_act_table(), neon_act_table(), dot_iq4_xs_q8_K_opt(), dot_q4_K_q8_K_opt(), dot_q5_K_q8_K_opt(), dot_q8_0_q8_0_opt(), neon_dot_table(), rows_iq2_s_q8_K() (+32 more)

### Community 392 - "include/strata/core #392"
Cohesion: 0.05
Nodes (31): conversation_buffer_exchange(), ConversationBuffer, DefaultInit, rebind, segment_bytes, segments_, segment_alloc(), segment_free() (+23 more)

### Community 393 - "src/poly/main.cpp #393"
Cohesion: 0.04
Nodes (39): Lines, cv_, Item, ids, line, last_ids_, m_, q_ (+31 more)

### Community 394 - "sycl/include/dpct #394"
Cohesion: 0.06
Nodes (31): engine_ext::generate_cache_key<::dnnl::memory::desc>(), engine_ext::generate_cache_key<::dnnl::memory::dims>(), engine_ext::generate_cache_key<::dnnl::primitive_attr>(), engine_ext::generate_cache_key<std::vector<float>>(), memory_format_tag, nchw, nchw_blocked, nhwc (+23 more)

### Community 395 - "sycl/include/dpct #395"
Cohesion: 0.06
Nodes (44): accessor, allocate_device(), assign(), async_dpct_free(), copy_to_device_via_host_buffer(), deduce_memcpy_direction(), device_memory(), device_memory<T, Memory, 0> (+36 more)

### Community 396 - "src/kernels/cuda #396"
Cohesion: 0.05
Nodes (53): check(), gemm_iq_i8_allow(), gemm_iq_i8_quantize(), i8m_asked(), i8m_asked_type(), atomic_max_float(), BitplaneHeadHandle, d_best (+45 more)

### Community 397 - "src/split/src #397"
Cohesion: 0.06
Nodes (57): ai_commit(), ai_cp16(), ai_imma(), ai_imma_us(), ai_join3(), ai_pack4(), ai_split3(), ai_swz() (+49 more)

### Community 398 - "metal/poly_tests/qwen4_gr_fused_metal_test.cpp #398"
Cohesion: 0.08
Nodes (48): main(), main(), main(), main(), main(), main(), main(), mmq_rows() (+40 more)

### Community 399 - "metal/src/poly #399"
Cohesion: 0.07
Nodes (58): dmtp_attn_merge_gate(), dmtp_attn_part_kernel(), dmtp_better(), dmtp_bf16_to_f32(), dmtp_bf16_to_q4_cb(), dmtp_bf16_to_q8_row(), dmtp_bf16f(), dmtp_block_init() (+50 more)

### Community 400 - "src/poly/mmq_nvfp4_x2.cu #400"
Cohesion: 0.06
Nodes (55): ck(), commit(), copy16(), copy8(), launch_mul(), ld32(), mma(), mul_kernel() (+47 more)

### Community 401 - "src/poly/qwen4_qsa_select.cu #401"
Cohesion: 0.06
Nodes (59): bf2_cvt(), block_excl_scan_1024(), block_excl_scan_256(), block_key(), block_scores_bf16_kernel(), block_scores_rg_kernel(), block_scores_tc_kernel(), block_topk_cluster_kernel() (+51 more)

### Community 402 - "sycl/src/kernels #402"
Cohesion: 0.08
Nodes (54): attn_chunk_kernel(), attn_chunk_kernel_pre75(), attn_chunk_percell_kernel(), attn_merge_active_kernel(), attn_merge_kernel(), attn_rows_chunks(), b60_next_qsa_pool(), b60_qsa_float4_kernel() (+46 more)

### Community 403 - "third_party/strata-gguf-py/converter #403"
Cohesion: 0.06
Nodes (14): Dots1Model, DFlashModel, DSparkModel, apply_col_perm(), pack_nibbles(), reorder_rows(), unpack_nibbles(), Qwen2Model (+6 more)

### Community 404 - "third_party/strata-llama/ggml #404"
Cohesion: 0.07
Nodes (45): ggml_backend_tensor_get(), ggml_backend_tensor_get_2d(), ggml_backend_tensor_memset(), ggml_backend_tensor_set_2d(), ggml_backend_meta_buffer_get_tensor(), ggml_backend_meta_buffer_init_tensor(), ggml_backend_meta_buffer_init_tensor_impl(), ggml_backend_meta_buffer_memset_tensor() (+37 more)

### Community 405 - "src/qwen35/q36_engine.cu #405"
Cohesion: 0.05
Nodes (39): own_only_apply_defaults(), own_only_build(), own_only_build_flag(), own_only_default_switches(), own_only_recorded(), own_only_set_by_build(), own_only_switch_on(), own_only_user_named() (+31 more)

### Community 406 - "src/kernels/cpu #406"
Cohesion: 0.06
Nodes (49): act_quant_q8_1(), act_quant_q8_1_avx1(), act_quant_q8_1_avx2(), bf16_rows_dot(), bf16_rows_dot_multi(), bf16_rows_dot_multi_avx1(), bf16f(), cpu_kernel_unreachable() (+41 more)

### Community 407 - "src/qwen35/q36ref.cu #407"
Cohesion: 0.04
Nodes (57): dalloc(), embed(), forward(), gemv(), gemv_t(), init_state(), load(), main() (+49 more)

### Community 408 - "sycl/include/dpct #408"
Cohesion: 0.06
Nodes (48): __accum_local_register_iter(), copy_before_partition, copy_call1, copy_call2, __evenly_divided_binhash, __evenly_divided_binhash_impl, gather_if(), histogram() (+40 more)

### Community 409 - "third_party/strata-ggml/ggml #409"
Cohesion: 0.09
Nodes (35): ggml_compute_forward_unary(), ggml_backend_cpu_repack_buffer_init_tensor(), ggml_backend_cpu_repack_buffer_set_tensor(), apply_unary_op(), apply_unary_op_functor(), ggml_compute_forward_abs(), ggml_compute_forward_ceil(), ggml_compute_forward_cos() (+27 more)

### Community 410 - "third_party/strata-ggml/ggml #410"
Cohesion: 0.04
Nodes (59): block, d, block_iq4_nlx16, d, qs, block_iq4_nlx4, d, qs (+51 more)

### Community 411 - "third_party/strata-llama/ggml #411"
Cohesion: 0.04
Nodes (59): block, d, block_iq4_nlx16, d, qs, block_iq4_nlx4, d, qs (+51 more)

### Community 412 - "third_party/strata-llama/src #412"
Cohesion: 0.03
Nodes (61): llama_vocab_pre_type, LLAMA_VOCAB_PRE_TYPE_AFMOE, LLAMA_VOCAB_PRE_TYPE_BAILINGMOE, LLAMA_VOCAB_PRE_TYPE_BLOOM, LLAMA_VOCAB_PRE_TYPE_CHAMELEON, LLAMA_VOCAB_PRE_TYPE_CHATGLM3, LLAMA_VOCAB_PRE_TYPE_CHATGLM4, LLAMA_VOCAB_PRE_TYPE_CODESHELL (+53 more)

### Community 413 - "sycl/include/dpct #413"
Cohesion: 0.05
Nodes (45): cpu_device(), destroy_event(), device_count(), device_ptr, event_ptr, get_cpu_device_id(), get_current_device(), get_current_device_id() (+37 more)

### Community 414 - "include/strata/spec #414"
Cohesion: 0.05
Nodes (35): Packet, attempts, error, failed_index, from_sfx, mu, n_q, null_tail (+27 more)

### Community 415 - "src/kernels/cuda #415"
Cohesion: 0.08
Nodes (51): moe_grouped_s2_window(), quantize_q8_0(), quantize_q8_0_scaled(), swilu_quantize_q8_0(), swilu_quantize_q8_0_launch(), swilu_quantize_q8_0_scaled(), check(), chunk_dot() (+43 more)

### Community 416 - "include/strata/quant #416"
Cohesion: 0.03
Nodes (60): Type, BF16, F16, F32, type_info(), IQ1_M, IQ1_S, IQ2_S (+52 more)

### Community 417 - "metal/src/poly #417"
Cohesion: 0.07
Nodes (56): df2_add_const_f32(), df2_attn_merge(), df2_attn_part(), df2_better(), df2_bf16_to_f32(), df2_bf16_to_q4_cb(), df2_bf16_to_q4_row(), df2_bf16_to_q8_row() (+48 more)

### Community 418 - "sycl/src/kernels #418"
Cohesion: 0.10
Nodes (57): df2_attention_chunk(), df2_attention_variant(), df2_gemm_variant(), native_q8_1_bytes(), build(), check(), checksum(), Clock (+49 more)

### Community 419 - "src/poly/mmq_paths_test.cu #419"
Cohesion: 0.06
Nodes (44): half_to_float(), main(), mxfp4_misses(), ok(), q4_0_misses(), Quant, block, name (+36 more)

### Community 420 - "src/prefill/moe_fused_iq.cu #420"
Cohesion: 0.06
Nodes (47): convert(), cp16(), cp_commit(), cp_wait(), fwht128_warp(), hadamard128_kernel(), half_at(), i8x4_h2() (+39 more)

### Community 421 - "src/split/src #421"
Cohesion: 0.05
Nodes (48): MmTile4, __forceinline__, item, live, v, MmTile<T_IQ2_S>, dq, __forceinline__ (+40 more)

### Community 422 - "sycl/include/dpct #422"
Cohesion: 0.05
Nodes (23): rng_generator, rng_generator_base, _dimensions, _direction_numbers, _engine_idx, _mode, _queue, _seed (+15 more)

### Community 423 - "third_party/strata-llama/src #423"
Cohesion: 0.05
Nodes (58): llama_token_data, llama_token_data_array, data, selected, size, sorted, id, logit (+50 more)

### Community 424 - "src/kernels/cuda #424"
Cohesion: 0.05
Nodes (38): a_tile, acc, b_tile, bf16, gdn_single(), load_ldmatrix_swizzled(), load_ldmatrix_trans_swizzled(), swizzle() (+30 more)

### Community 425 - "sycl/src/core #425"
Cohesion: 0.06
Nodes (38): ExpertLayout, bytes, fmt, gguf_file, gguf_off, max_blob, n_expert, n_layers (+30 more)

### Community 426 - "include/strata/core #426"
Cohesion: 0.03
Nodes (39): RemoteExpertOpt, RemoteExperts, cache_, d_count_, d_dst_, d_meta_, d_out_, d_ptr_ (+31 more)

### Community 427 - "src/kernels/cuda #427"
Cohesion: 0.09
Nodes (50): is_sm75(), sm75_default(), sm75_series(), sm75_switch(), attn_chunk_body(), attn_chunk_kernel(), attn_chunk_kernel_pre75(), attn_chunk_pre75_body() (+42 more)

### Community 428 - "src/kernels/cuda #428"
Cohesion: 0.07
Nodes (52): gr_workspace_bytes(), GrShapes, hc, hc_lr, n_embd, GrWorkspace, bytes, gated (+44 more)

### Community 429 - "src/ngram/ple_reader.cpp #429"
Cohesion: 0.05
Nodes (36): PleReader::Impl, cache, cv_done, cv_work, delay_us, delayed, error, file (+28 more)

### Community 430 - "sycl/include/strata #430"
Cohesion: 0.06
Nodes (45): Agg, n, ns, base(), enabled(), flush(), flush_locked(), kp() (+37 more)

### Community 431 - "third_party/stb/stb_image.h #431"
Cohesion: 0.10
Nodes (55): stbi__at_eof(), stbi__bmp_info(), stbi__bmp_parse_header(), stbi__bmp_set_mask_defaults(), stbi__bmp_test(), stbi__bmp_test_raw(), stbi__check_png_header(), stbi__get16be() (+47 more)

### Community 432 - "third_party/strata-gguf-py/converter #432"
Cohesion: 0.07
Nodes (11): BailingMoeV3Model, BertModel, DistilBertModel, EuroBertModel, JinaBertV2Model, ModernBertModel, NeoBert, NomicBertModel (+3 more)

### Community 433 - "third_party/strata-gguf-py/converter #433"
Cohesion: 0.05
Nodes (11): Exaone4_5_TextModel, Exaone4_5VisionModel, Exaone4Model, ExaoneModel, ExaoneMoEModel, Qwen25AudioModel, Qwen25OmniModel, Qwen2VLModel (+3 more)

### Community 434 - "include/strata/program #434"
Cohesion: 0.05
Nodes (34): PipeProbe, at_, cycle_ms_, done_at_, gap_ms_, inflight_, kMaxGroups, kMaxStages (+26 more)

### Community 435 - "include/strata/poly #435"
Cohesion: 0.04
Nodes (51): CpuCoreDesc, efficiency_class, logical_threads, smt, CpuTopologySummary, e_cores, e_threads, is_hybrid (+43 more)

### Community 436 - "metal/include/strata #436"
Cohesion: 0.04
Nodes (51): cudaOccupancyMaxActiveBlocksPerMultiprocessor(), Caps, caps(), unified_memory, CopyKind, kCopyDefault, kDeviceToDevice, kDeviceToHost (+43 more)

### Community 437 - "src/kernels/iq_nibble_parity.cpp #437"
Cohesion: 0.05
Nodes (54): build_plan(), convert(), Dev, dst, ng, ptr, start, tok (+46 more)

### Community 438 - "src/poly/kernels_dsv4.cu #438"
Cohesion: 0.09
Nodes (50): dev(), f16(), host(), main(), random(), report(), rope_host(), test_attend() (+42 more)

### Community 439 - "sycl/include/dpct #439"
Cohesion: 0.05
Nodes (27): dropout_desc, dropout_desc_imp, _host_state, _p, _rng_engine, _seed, _state, _imp (+19 more)

### Community 440 - "third_party/strata-llama/src #440"
Cohesion: 0.04
Nodes (57): llm_chat_template, LLM_CHAT_TEMPLATE_BAILING, LLM_CHAT_TEMPLATE_BAILING2, LLM_CHAT_TEMPLATE_BAILING_THINK, LLM_CHAT_TEMPLATE_CHATGLM_3, LLM_CHAT_TEMPLATE_CHATGLM_4, LLM_CHAT_TEMPLATE_CHATML, LLM_CHAT_TEMPLATE_COMMAND_R (+49 more)

### Community 441 - "third_party/strata-ggml/ggml #441"
Cohesion: 0.05
Nodes (40): ggml_tensor, buffer, data, extra, flags, name, nb, ne (+32 more)

### Community 442 - "src/core/conversation_copy.hpp #442"
Cohesion: 0.07
Nodes (39): Home, home(), mask, home_mask(), set, set_home_cpus(), widen_to_home(), assign_beating() (+31 more)

### Community 443 - "metal/src/poly #443"
Cohesion: 0.04
Nodes (56): LayerWeights, attn_conv_base, attn_conv_proj, down_proj, gate_proj, input_norm, k_norm, k_proj (+48 more)

### Community 444 - "sycl/include/dpct #444"
Cohesion: 0.04
Nodes (53): compute_type, f16, f16_standard, f32, f32_fast_bf16, f32_fast_tf32, f32_standard, f64 (+45 more)

### Community 445 - "sycl/src/kernels #445"
Cohesion: 0.04
Nodes (52): Drafter, ao, d_meta, d_out, dvocab, dyn, emb_tab, fc (+44 more)

### Community 446 - "third_party/strata-llama/tools #446"
Cohesion: 0.04
Nodes (36): llama_batch_free(), llama_batch_init(), llama_device_memory_data, free, mb, total, llama_memory_breakdown_data, compute (+28 more)

### Community 447 - "sycl/include/dpct #447"
Cohesion: 0.05
Nodes (23): bindless_image_wrapper_base_p, check_duplicate_entries(), external_mem_buf_desc, flags, offset, size_in_bytes, external_mem_wrapper_ptr, external_sem_handle_desc (+15 more)

### Community 448 - "src/image/te #448"
Cohesion: 0.08
Nodes (35): Qwen2Tok, impl_, QwenImageTokens, ids, n_system, weights, decode_utf8(), find_lora_tag() (+27 more)

### Community 449 - "include/strata/kernels #449"
Cohesion: 0.06
Nodes (47): decide_numa_split(), NumaSplitDecision, nodes, on, per, slice, why, check_pool_cores() (+39 more)

### Community 450 - "src/poly/draft_head_screen.cu #450"
Cohesion: 0.09
Nodes (49): check_screen_err(), draft_head_screen_pack(), draft_head_screen_top1(), draft_head_screen_topk(), dequant_group32(), dispatch_pack_width(), dispatch_score_cols(), dispatch_top1() (+41 more)

### Community 451 - "src/poly/conversations.hpp #451"
Cohesion: 0.04
Nodes (50): CacheOptions, admit, auto_prefix_admit, auto_prefix_mib, auto_prefix_min, auto_prefix_slots, available, checkpoints (+42 more)

### Community 452 - "src/qwen35/q36_engine.cu #452"
Cohesion: 0.06
Nodes (15): Group, n, slot, tok, GSet, g1, gm1, gv (+7 more)

### Community 453 - "sycl/src/kernels #453"
Cohesion: 0.09
Nodes (43): nd_item, embed_, Dflash2Drafter::record_block(), Dflash2Drafter::record_context(), Dflash2Drafter::record_kv(), bar(), better(), bf16f() (+35 more)

### Community 454 - "sycl/include/strata #454"
Cohesion: 0.04
Nodes (27): PeerExperts, cache_, d_meta_, d_out_, d_q8_, d_scratch_, d_x_, h_meta_ (+19 more)

### Community 455 - "third_party/strata-llama/src #455"
Cohesion: 0.04
Nodes (45): llama_vocab::impl, add_bos, add_eos, add_sep, add_space_prefix, bpe_ranks, cache_special_tokens, cache_token_to_piece (+37 more)

### Community 456 - "third_party/strata-llama/vendor #456"
Cohesion: 0.10
Nodes (43): EMSCRIPTEN_KEEPALIVE ma_malloc_emscripten(), ma_audio_worklet_process_callback__webaudio(), ma_audio_worklet_processor_created__webaudio(), ma_audio_worklet_thread_initialized__webaudio(), ma_decoding_backend_init_file__flac(), ma_decoding_backend_init_file__mp3(), ma_decoding_backend_init_file__stbvorbis(), ma_decoding_backend_init_file_w__mp3() (+35 more)

### Community 457 - "include/strata/kernels #457"
Cohesion: 0.05
Nodes (47): GdnMmaArgs, beta, dim, gate_row_stride, heads, k, key_heads, log_decay (+39 more)

### Community 458 - "src/hy4flash/sycl #458"
Cohesion: 0.04
Nodes (42): hy4s_exit_fast(), finite_row(), GenReq, ids, images, max_new, prefill_only, s (+34 more)

### Community 459 - "src/program/generate.cpp #459"
Cohesion: 0.05
Nodes (44): minor, drive_read_gbps(), exit_gpu_fatal(), exit_if_gpu_fatal(), Mod, base, name, size (+36 more)

### Community 460 - "tests/cuda/prefill_fused_moe_test.cpp #460"
Cohesion: 0.07
Nodes (43): ck(), compare(), dequant(), Dev, p, download(), download_i(), Err (+35 more)

### Community 462 - "sycl/include/dpct #462"
Cohesion: 0.06
Nodes (18): comm_ptr, communicator_wrapper, call_func_async, call_async_impl, _ccl_event_impl, _ccl_stream_impl, _imp, _q_ptr (+10 more)

### Community 463 - "include/strata/core #463"
Cohesion: 0.07
Nodes (49): arena_lock_wanted(), arena_unregistered(), class_flag(), env_on(), Fix, fix_env(), Exit, Lend (+41 more)

### Community 464 - "include/strata/platform #464"
Cohesion: 0.08
Nodes (44): alive(), Config, list, on, use_list, configure(), derive(), enabled() (+36 more)

### Community 465 - "sycl/include/dpct #465"
Cohesion: 0.05
Nodes (28): matrix_attribute, diag, uplo, matrix_format, coo, csr, sparse_matrix_desc, _base (+20 more)

### Community 466 - "src/hy4flash/cpu #466"
Cohesion: 0.10
Nodes (46): apply_engram(), attention_sublayer(), die(), Engram, engram_hash(), ExpertBuf, body, dn_code (+38 more)

### Community 467 - "sycl/src/kernels #467"
Cohesion: 0.05
Nodes (43): B60MainActorScope, previous, b60_cached_mtp_q8_weight(), b60_cached_weight(), b60_exchange_single_expert(), b60_iq3_cache_byte(), b60_make_weight_cache(), b60_release_mtp_q8_cache() (+35 more)

### Community 468 - "sycl/include/dpct #468"
Cohesion: 0.05
Nodes (33): accessor, accessor<T, Memory, 2>, _data, _range, accessor<T, Memory, 3>, _data, _range, async_dpct_memcpy() (+25 more)

### Community 469 - "third_party/strata-llama/ggml #469"
Cohesion: 0.04
Nodes (44): ggml_backend_cpu_buffer_type_get_alignment(), ggml_backend, ggml_backend_buffer, buft, context, ggml_backend_buffer_i, iface, size (+36 more)

### Community 470 - "third_party/strata-llama/src #470"
Cohesion: 0.07
Nodes (12): llama_kv_cell_ext, tok, x, y, llama_kv_cells, ext, has_shift, pos (+4 more)

### Community 471 - "third_party/strata-llama/vendor #471"
Cohesion: 0.10
Nodes (42): XXH128(), XXH128_canonicalFromHash(), XXH128_cmp(), XXH128_hashFromCanonical(), XXH128_isEqual(), XXH32_freeState(), XXH3_128bits(), XXH3_128bits_digest() (+34 more)

### Community 472 - "src/program/generate.cpp #472"
Cohesion: 0.04
Nodes (48): BSlot, active, cached, caps, checks, cvec, dprob, draft (+40 more)

### Community 473 - "src/qwen35/q36_metadata_test.cpp #473"
Cohesion: 0.07
Nodes (43): one_session_fit(), one_session_fit_line(), one_session_staging_counted(), OneSessionFit, fit, refuse, x_gib, y_gib (+35 more)

### Community 474 - "include/strata/spec #474"
Cohesion: 0.05
Nodes (34): CostLearner, kCtxBuckets, kDriftMax, kFallbackFactor, kFallbackShare, kFreshS, kIdleS, kKeep (+26 more)

### Community 475 - "src/poly/qwen35.hpp #475"
Cohesion: 0.04
Nodes (50): Block, a, alpha, basin_layer, bd_hist_b, bd_hist_c, bd_scale, beta (+42 more)

### Community 476 - "src/quant/x86 #476"
Cohesion: 0.08
Nodes (46): dot_iq1_s_q8_K_vidx(), dot_iq3_s_q8_K_words(), dot_iq3_xxs_q8_K_opt(), dot_iq4_xs_q8_K_opt(), dot_iq4_xs_q8_K_x4_avx2(), dot_iq4_xs_q8_K_x4_v2(), dot_q2_0_q8_0(), dot_q4_K_q8_K_opt() (+38 more)

### Community 477 - "third_party/strata-llama/vendor #477"
Cohesion: 0.12
Nodes (49): stbi__at_eof(), stbi__bmp_info(), stbi__bmp_parse_header(), stbi__bmp_set_mask_defaults(), stbi__bmp_test(), stbi__bmp_test_raw(), stbi__check_png_header(), stbi__get16be() (+41 more)

### Community 478 - "sycl/include/dpct #478"
Cohesion: 0.07
Nodes (32): asum_impl(), axpy_impl(), compute_type_to_library_data_t(), copy_impl(), dotuc(), dotuc_impl(), gemm_batch_impl(), gemm_impl() (+24 more)

### Community 479 - "include/strata/platform #479"
Cohesion: 0.07
Nodes (26): DirectFile, impl_, WAKE_TAG, round_up_sector_alignment(), DirectFile::alloc_aligned(), DirectFile::close(), DirectFile::free_aligned(), DirectFile::is_open() (+18 more)

### Community 480 - "metal/src/poly #480"
Cohesion: 0.05
Nodes (28): compressed_src(), KERNEL(), Args, f, n, p, pos, stride (+20 more)

### Community 481 - "src/kernels/native_grouped_parity.cpp #481"
Cohesion: 0.07
Nodes (35): bench(), block_values(), check(), ck(), dalloc(), diff_list(), launch_us(), Layers (+27 more)

### Community 482 - "src/poly/engine.cpp #482"
Cohesion: 0.04
Nodes (41): Behind, err_, th_, Engine::AsyncRank, cv, done_cv, done_seq, main_pairs (+33 more)

### Community 483 - "src/prefill/moe_fused.cu #483"
Cohesion: 0.07
Nodes (44): act_pos(), available(), block_excl_sum(), blocks(), bounds_kernel(), ck(), cp16(), cp4() (+36 more)

### Community 484 - "sycl/src/ngram #484"
Cohesion: 0.06
Nodes (32): ple_trace(), PleReader::collect(), PleReader::Impl, cache, cv_done, cv_work, delay_us, delayed (+24 more)

### Community 485 - "sycl/include/dpct #485"
Cohesion: 0.06
Nodes (31): fetch_data, fetch_data<sycl::vec<T, 1>>, fetch_data<sycl::vec<T, 2>>, fetch_data<sycl::vec<T, 3>>, fetch_data<sycl::vec<T, 4>>, image_accessor_ext, _img_acc, _sampler (+23 more)

### Community 486 - "src/core/conversation_memory.cpp #486"
Cohesion: 0.09
Nodes (44): ArenaCgroupRoom, applies, credit, room, CacheCredit, inactive, lists, main() (+36 more)

### Community 487 - "include/strata/ngram #487"
Cohesion: 0.05
Nodes (30): Hy4EngramReader, fp_, lru_cap_, lru_clock_, lru_data_, lru_keys_, lru_map_, lru_ref_ (+22 more)

### Community 488 - "metal/src/poly #488"
Cohesion: 0.14
Nodes (46): load_q8_float4(), map_fast_group(), mma_q5_el(), poly_mmvq_ids_group(), poly_mul(), poly_mul_f16(), poly_mul_idx(), poly_mul_k0() (+38 more)

### Community 489 - "src/hy4flash/run #489"
Cohesion: 0.04
Nodes (48): Cfg, bos, eos, hc, hc_eps, hc_mag, heads_sparse, heads_swa (+40 more)

### Community 490 - "src/kernels/cpu #490"
Cohesion: 0.07
Nodes (36): dot_rows(), EvenSigns, v, Fmt128, Fmt128<18>, bytes, K, Fmt128<21> (+28 more)

### Community 491 - "src/kernels/qsa_parity.cpp #491"
Cohesion: 0.08
Nodes (38): Alt, apply_scale, dead_from_first, gate_second_half, gate_sigmoid, kv_divide, pool_then_norm, relu_per_head (+30 more)

### Community 492 - "sycl/setup_intel.py #492"
Cohesion: 0.06
Nodes (25): build_vision_sycl(), build_vision_sycl_reader(), drop(), flag(), install(), build_engine_hip(), write_run_script(), intel_devices() (+17 more)

### Community 493 - "sycl/src/kernels #493"
Cohesion: 0.08
Nodes (38): Alt, apply_scale, dead_from_first, gate_second_half, gate_sigmoid, kv_divide, pool_then_norm, relu_per_head (+30 more)

### Community 494 - "third_party/strata-llama/ggml #494"
Cohesion: 0.12
Nodes (44): dfloat, convert_bf16(), convert_f16(), convert_f32(), convert_mul_mat_vec_bf16_sycl(), convert_mul_mat_vec_f16_sycl(), dequantize_mul_mat_vec(), dequantize_mul_mat_vec_q1_0_sycl() (+36 more)

### Community 495 - "third_party/strata-llama/vendor #495"
Cohesion: 0.09
Nodes (44): load_jpeg_image(), resample_row_1(), stbi__blinn_8x8(), stbi__clamp(), stbi__compute_y(), stbi__compute_y_16(), stbi__convert_16_to_8(), stbi__convert_8_to_16() (+36 more)

### Community 496 - "src/kernels/cuda #496"
Cohesion: 0.06
Nodes (31): MappedCopy, dst, src, words, copy_from_mapped_multi(), add_inplace(), check_launch(), copy_from_mapped_kernel() (+23 more)

### Community 497 - "metal/src/gpu #497"
Cohesion: 0.04
Nodes (46): Op, arg_bytes, args, bell_offset, big_args, bytes, complete_resources, dst (+38 more)

### Community 498 - "src/poly/conv_disk_writer.hpp #498"
Cohesion: 0.05
Nodes (23): cleanup_stale_conv_parts(), conv_part_has_foreign_binds(), ConvDiskWriterT, active_, active_restore_paths_, completed_, cv_, drain_cv_ (+15 more)

### Community 499 - "third_party/strata-llama/src #499"
Cohesion: 0.12
Nodes (39): llama_decode_text(), unicode_byte_encoding_process(), unicode_byte_to_utf8(), unicode_byte_to_utf8_map(), unicode_cpt_flags, unicode_cpt_flags_array(), unicode_cpt_flags_from_cpt(), unicode_cpt_flags_from_utf8() (+31 more)

### Community 500 - "sycl/include/strata #500"
Cohesion: 0.05
Nodes (27): GgufExpertSource, dir_, fds_, layer_fd_, layer_first_, mirror_bytes_, mirror_chunks_, mirror_ptr_ (+19 more)

### Community 501 - "third_party/strata-llama/ggml #501"
Cohesion: 0.05
Nodes (38): args_selector, atomic_fetch_add(), byte_level_permute(), byte_level_permute_custom(), constant_memory, DataType, DataType<sycl::vec<T, 2>>, destroy_event() (+30 more)

### Community 502 - "include/strata/core #502"
Cohesion: 0.05
Nodes (28): Cat, kDense, kExpert, kHc, kHead, kStr, kWindow, kernel() (+20 more)

### Community 503 - "sycl/include/b60_layout_host.hpp #503"
Cohesion: 0.06
Nodes (25): Layouts, Batch, device_pointers, key, pointers, bytes_, cache_bytes_, Cached (+17 more)

### Community 504 - "include/strata/core #504"
Cohesion: 0.07
Nodes (40): any_on(), code_off(), Config, config(), error, fmts, on, recheck (+32 more)

### Community 505 - "third_party/strata-llama/ggml #505"
Cohesion: 0.07
Nodes (31): esimd_reorder_q_traits<GGML_TYPE_Q2_K>, ptrs, dm, qs, scales, esimd_reorder_q_traits<GGML_TYPE_Q3_K>, ptrs, d (+23 more)

### Community 506 - "src/hy4flash/sycl #506"
Cohesion: 0.12
Nodes (42): apply_engram(), attention_sublayer(), die(), Engram, engram_hash(), ExpertBuf, body, dn_code (+34 more)

### Community 507 - "src/kernels/cuda #507"
Cohesion: 0.12
Nodes (45): am_merge(), am_take(), apply_penalties(), coupled_blocks(), coupled_check(), coupled_draft_sample(), coupled_draft_scratch_bytes(), coupled_draft_stage() (+37 more)

### Community 508 - "sycl/src/kernels #508"
Cohesion: 0.09
Nodes (36): bench(), block_values(), check_grouped(), check_mmvq(), check_q8_1_finite(), ck(), dalloc(), dequant_q8_1() (+28 more)

### Community 510 - "third_party/strata-llama/ggml #510"
Cohesion: 0.04
Nodes (32): ggml_backend, ggml_backend_buffer, ggml_backend_buffer_t, ggml_backend_buffer_type, ggml_backend_buffer_type_t, ggml_backend_t, ggml_cgraph, ggml_context (+24 more)

### Community 511 - "sycl/include/dpct #511"
Cohesion: 0.05
Nodes (31): args_selector, byte_level_permute(), byte_level_permute_custom(), cabs(), calculate_max_active_wg_per_xecore(), calculate_max_potential_wg(), cdiv(), cmul() (+23 more)

### Community 512 - "include/strata/core #512"
Cohesion: 0.06
Nodes (27): LoadReport, arena_bytes, bytes_saved, re_rounded, read_ms, tensors, upload_ms, WeightTable (+19 more)

### Community 513 - "src/kernels/expdec_bench.cpp #513"
Cohesion: 0.08
Nodes (40): NativeExpertExpdecParams, down, down_iq4_nl, down_rows_per_block, down_rows_per_lane, gu_min_blocks_per_sm, gu_rows_per_block, gu_rows_per_lane (+32 more)

### Community 514 - "include/strata/ngram #514"
Cohesion: 0.06
Nodes (28): PleReader, impl_, Ticket, id, PleReader::cache_capacity(), PleReader::cache_size(), PleReader::close(), PleReader::collect() (+20 more)

### Community 515 - "include/strata/program #515"
Cohesion: 0.05
Nodes (43): auto_groups(), Input, adapt_async, auto_given, batch, batch_mtp, given, later_stages (+35 more)

### Community 516 - "src/hy4flash/metal #516"
Cohesion: 0.05
Nodes (38): DFly2, act, ctx_h, d_bids, d_cand, d_chain, d_conf, d_cscore (+30 more)

### Community 517 - "src/poly/qwen4.hpp #517"
Cohesion: 0.04
Nodes (45): CacheSlot, basin_layer, extra_off, gdn_ro_idx, h_k_codes, h_k_nvfp4, h_k_q4, h_k_scales (+37 more)

### Community 518 - "sycl/include/dpct #518"
Cohesion: 0.07
Nodes (9): device_ext, _ctx, m_mutex, _q_in_order, _q_out_of_order, _queues, _saved_queue, get_in_order_queue() (+1 more)

### Community 519 - "sycl/include/dpct #519"
Cohesion: 0.12
Nodes (6): capacity, device_vector, _alloc, _capacity, _size, _storage

### Community 520 - "third_party/strata-llama/ggml #520"
Cohesion: 0.07
Nodes (29): ggml_cuda_get_max_cpy_bytes(), ggml_cuda_memcpy_1(), dequantize_V_bf16(), dequantize_V_f16(), dequantize_V_q4_0(), dequantize_V_q5_0(), dequantize_V_q8_0(), dequantize_V_t (+21 more)

### Community 521 - "third_party/strata-llama/vendor #521"
Cohesion: 0.06
Nodes (40): XXH32(), XXH32_avalanche(), XXH32_canonicalFromHash(), XXH32_copyState(), XXH32_createState(), XXH32_digest(), XXH32_endian_align(), XXH32_finalize() (+32 more)

### Community 522 - "metal/src/poly #522"
Cohesion: 0.09
Nodes (43): ScaledRows, acc, w, x, activation(), add_bias(), add_scaled(), axpy() (+35 more)

### Community 523 - "src/kernels/cuda #523"
Cohesion: 0.09
Nodes (40): i8_half(), i8_table16(), i8m_bar(), i8m_chain(), i8m_cp16n(), i8m_cp_commit(), i8m_cp_wait(), i8m_frag (+32 more)

### Community 524 - "src/kernels/qsa_merge_daily_parity.cpp #524"
Cohesion: 0.06
Nodes (37): bench(), Case, cap, fmt, n_q, widths, ck(), dalloc() (+29 more)

### Community 525 - "src/ngram/ple_reader_stress_test.cpp #525"
Cohesion: 0.06
Nodes (34): big_offsets(), client(), Config, cache_rows, clients, delay, inflight, keepalive (+26 more)

### Community 526 - "src/poly/basinkv.cu #526"
Cohesion: 0.04
Nodes (46): LayerState, admit_valid, admitted_counter, cpu_to_gpu, d_eff_pos, d_seq_len, d_step, dev_host_k_i8 (+38 more)

### Community 527 - "sycl/include/dpct #527"
Cohesion: 0.23
Nodes (3): batch_normalization_mode, per_activation, spatial

### Community 528 - "sycl/src/poly #528"
Cohesion: 0.05
Nodes (31): half_hi(), half_lo(), ld4n(), ld_odd(), Part<11>, hm, q, s (+23 more)

### Community 529 - "tests/cuda/prefill_fused_iq_test.cpp #529"
Cohesion: 0.15
Nodes (39): bits_run(), bits_staged(), blck_size(), ck(), compare(), dequant(), download(), download_i() (+31 more)

### Community 531 - "third_party/strata-llama/ggml #531"
Cohesion: 0.08
Nodes (9): device_ext, m_mutex, _q_in_order, _q_out_of_order, _queues, _saved_queue, get_major_version(), get_minor_version() (+1 more)

### Community 532 - "third_party/strata-llama/tools #532"
Cohesion: 0.06
Nodes (29): gen_audio, ctx, gen_audio_ptr, make_pipeline(), mtmd_gen_audio_pipeline, info, lctx, mctx (+21 more)

### Community 533 - "include/strata/spec #533"
Cohesion: 0.06
Nodes (32): Choice, expected_tokens, k, source, tokens_per_ms, Controller, ema_, lookup_q_ (+24 more)

### Community 534 - "sycl/include/dpct #534"
Cohesion: 0.07
Nodes (29): image_wrapper_base_p, extract16(), extract32(), extract64(), get_image_wrapper(), get_kernel_function(), get_kernel_function_info(), get_lib_size() (+21 more)

### Community 535 - "src/image/dit #535"
Cohesion: 0.07
Nodes (36): attn_exact(), attn_exact_f16(), attn_exact_t(), attn_fast(), attn_fast_f16(), attn_fast_t(), __forceinline__(), gelu_tanh() (+28 more)

### Community 536 - "metal/src/poly #536"
Cohesion: 0.05
Nodes (13): dequantize_mxfp4(), dequantize_q4_K(), dequantize_q5_K(), e8m0_to_fp32(), get_scale_min_k4_just2(), dot_q4_K, dot_q4_K_tg, dot_q5_K (+5 more)

### Community 537 - "src/qwen35/q36_engine.cu #537"
Cohesion: 0.05
Nodes (35): Layer, alpha, attn, attn_norm, beta, blobs, conv, dt (+27 more)

### Community 538 - "src/split/src #538"
Cohesion: 0.07
Nodes (15): Bridge, Bridge::Impl, anchor, d, device, embed, extra, head (+7 more)

### Community 539 - "sycl/include/dpct #539"
Cohesion: 0.06
Nodes (27): base_traits, base_traits<float, U>, HIGH_BIT, base_traits<int, U>, HIGH_BIT, base_traits<sycl::half, U>, HIGH_BIT, digit_counter_type (+19 more)

### Community 540 - "tests/quant/quant_parity.cpp #540"
Cohesion: 0.12
Nodes (36): bits_equal(), close_group(), compiler_name(), digest_selftest(), dump_row(), fail(), float_bits(), golden_fnv1a64() (+28 more)

### Community 541 - "metal/src/poly #541"
Cohesion: 0.07
Nodes (37): PlanarQ8Args, count, kind, ni, no, outputs, p, pad (+29 more)

### Community 542 - "src/prefill/mmq_absent.cpp #542"
Cohesion: 0.05
Nodes (23): Context, ctx_, GuardTab, n, p, Nvfp4Mode, FP16, W4A4 (+15 more)

### Community 543 - "metal/src/poly #543"
Cohesion: 0.11
Nodes (40): hyper(), indexer(), latent_attention(), main(), metal_doorbell(), metal_doorbell_defer(), metal_doorbell_tail_renorm(), recurrence() (+32 more)

### Community 544 - "sycl/include/dpct #544"
Cohesion: 0.05
Nodes (31): argmax, argmin, index_sequence, __interleaved_index_functor, _active_channel, _total_channels, internal::__less, is_fpga_execution_policy (+23 more)

### Community 545 - "src/poly/conversations_test.cpp #545"
Cohesion: 0.19
Nodes (40): any_order(), async_shared_prefix_disk_writer(), auto_prefix_skipped_when_rows_cannot_be_saved(), auto_shared_prefix(), auto_shared_prefix_cow(), auto_shared_prefix_cow_budget_and_rows(), best_reach_cases(), Chat (+32 more)

### Community 546 - "src/poly/hip_value_split_test.cu #546"
Cohesion: 0.07
Nodes (33): attention_checks(), ck(), delta(), Device, p, Fixture, at, dk (+25 more)

### Community 547 - "src/prefill/moe_fp8_mxf_tc.cu #547"
Cohesion: 0.08
Nodes (38): amax_to_ue8m0(), available(), ck(), cp16_async(), cp_commit(), cp_wait0(), d_covered(), decode_half16_mxfp8() (+30 more)

### Community 548 - "src/prefill/wmma_gemm.cu #548"
Cohesion: 0.07
Nodes (34): bfrag(), strata_pf_hcdown_bf16(), strata_pf_padded_gemm_available(), f8, frag(), h16, hb16, hx_frag() (+26 more)

### Community 549 - "include/strata/program #549"
Cohesion: 0.07
Nodes (38): base_name(), Card, free_mib, index, name, processes, processes_known, total_mib (+30 more)

### Community 550 - "src/quant/tmac.cpp #550"
Cohesion: 0.09
Nodes (39): TmacFormat, bits, group_size, has_bias, TmacIsa, Avx2, Avx512Bw, Avx512Vbmi (+31 more)

### Community 551 - "third_party/strata-llama/ggml #551"
Cohesion: 0.05
Nodes (4): ggml_sycl_fattn_vec_get_nthreads_device(), ggml_sycl_flash_attn_ext_vec_case(), ggml_sycl_flash_attn_ext_vec_case_impl(), gpu_arch

### Community 552 - "metal/probe/mtl4_barrier_probe.cpp #552"
Cohesion: 0.06
Nodes (37): ComputePipelineState, Device, BenchResult, checksum, gpu_ms, note, supported, wall_ms (+29 more)

### Community 553 - "metal/src/poly #553"
Cohesion: 0.08
Nodes (38): default_mm_tile(), env_mm_tile(), env_mm_tile_16(), env_mm_tile_32(), is_valid_mm_tile(), k09_active(), k09_mode(), K09Mode (+30 more)

### Community 554 - "src/kernels/tq_pascal_bench.cpp #554"
Cohesion: 0.11
Nodes (34): bench(), check_grouped(), check_mmvq(), check_tqp_reference(), ck(), dalloc(), f_to_half_rn(), fnv() (+26 more)

### Community 555 - "src/poly/dmtp_poly_test.cu #555"
Cohesion: 0.07
Nodes (29): bf16_bits_to_f32(), f32_to_bf16_bits(), SynthModel, B, clip_mlp, cr, eps, ff (+21 more)

### Community 556 - "sycl/src/kernels #556"
Cohesion: 0.12
Nodes (39): samp_acc_t, am_merge(), am_take(), apply_penalties(), coupled_blocks(), coupled_check(), coupled_draft_sample(), coupled_draft_scratch_bytes() (+31 more)

### Community 557 - "third_party/strata-llama/ggml #557"
Cohesion: 0.08
Nodes (36): ggml_gemm_iq4_nl_4x4_q8_0(), ggml_gemm_q8_0_4x8_q8_0(), ggml_gemv_q4_0_8x8_q8_0(), __avx512_f32cx8x2_load(), __avx512_repeat_f32cx16_load(), __avx_f32cx8_load(), __avx_rearranged_f32cx8_load(), __avx_repeat_f32cx8_load() (+28 more)

### Community 558 - "third_party/strata-llama/vendor #558"
Cohesion: 0.09
Nodes (40): stbi_convert_iphone_png_to_rgb(), stbi_convert_iphone_png_to_rgb_thread(), stbi_convert_wchar_to_utf8(), stbi__do_zlib(), stbi_failure_reason(), stbi__fopen(), stbi_hdr_to_ldr_gamma(), stbi_hdr_to_ldr_scale() (+32 more)

### Community 559 - "third_party/strata-llama/ggml #559"
Cohesion: 0.08
Nodes (29): ggml_backend_blas_context, n_threads, work_data, work_size, ggml_backend_blas_device_buffer_from_host_ptr(), ggml_backend_blas_device_get_buffer_type(), ggml_backend_blas_device_get_description(), ggml_backend_blas_device_get_memory() (+21 more)

### Community 560 - "include/strata/plan #560"
Cohesion: 0.05
Nodes (37): Costs, dense_bytes, embd_bytes, expert_blob, mtp_bytes, state_bytes, workspace_bytes, DoesNotClose (+29 more)

### Community 561 - "include/strata/program #561"
Cohesion: 0.07
Nodes (37): balanced_chunk(), choose(), Cost, chunks, file_set, fits, miss, opt (+29 more)

### Community 562 - "src/poly/qwen4_gr_fused.cu #562"
Cohesion: 0.10
Nodes (36): align4_floats(), block_sum_256(), cs(), dot_f4(), down_smem_bytes(), gr_sigmoid(), launch_down_cfg(), launch_down_t() (+28 more)

### Community 563 - "src/kernels/cpu #563"
Cohesion: 0.10
Nodes (33): bytes_from_bits_32(), bytes_from_nibbles_32(), h2f(), half_at(), hsum_float_8(), kq512_gu_rows(), kq512_rows(), q4k_expand() (+25 more)

### Community 564 - "src/poly/conversation_disk_store.cpp #564"
Cohesion: 0.05
Nodes (42): DiskConversationStore::Entry, block_keys, bytes, check_is_root, check_keys, checks, head, id (+34 more)

### Community 565 - "src/poly/kv_int8_test.cpp #565"
Cohesion: 0.14
Nodes (40): attend_int8(), dequant_int8_to_f16(), int8_tensor_cores(), probe_mma_layout(), probe_mma_speed(), store_int8(), bench_attend(), bench_attend_batch() (+32 more)

### Community 566 - "src/poly/wide_cap.hpp #566"
Cohesion: 0.06
Nodes (26): Result, decode_ms, finish, gave_way, guessed, guessed_right, produced, prompt_ms (+18 more)

### Community 567 - "src/poly/qwen4_hostkv.cu #567"
Cohesion: 0.07
Nodes (34): Qwen4::hk_clear_all(), Qwen4::hk_init_state(), checked(), copy_vec16(), cs(), ent_age(), ent_tag(), hk_claim() (+26 more)

### Community 568 - "tests/core/split_lend_complement_test.cpp #568"
Cohesion: 0.08
Nodes (29): main(), require(), Rig, blob, dir, src, stage0, stage1 (+21 more)

### Community 569 - "third_party/strata-llama/tools #569"
Cohesion: 0.07
Nodes (28): ggml_graph_node(), ggml_graph_overhead(), backend, backend_buft, backend_cpu, backend_ptrs, buf, buf_compute_meta (+20 more)

### Community 570 - "third_party/strata-llama/ggml #570"
Cohesion: 0.10
Nodes (30): flash_attn_ext_t, flash_attn_ext_vec_t, kernel_flash_attn_ext(), kernel_flash_attn_ext_blk(), kernel_flash_attn_ext_impl(), kernel_flash_attn_ext_kv_f16(), kernel_flash_attn_ext_kv_f16_t, kernel_flash_attn_ext_pad() (+22 more)

### Community 571 - "third_party/strata-llama/tools #571"
Cohesion: 0.05
Nodes (38): clip_code2wav, dac, dac_block, conv_b, conv_w, res, snake_alpha, snake_beta (+30 more)

### Community 572 - "include/strata/platform #572"
Cohesion: 0.09
Nodes (29): ancestor_chain(), CgroupRoom, available_bytes, limit_bytes, limited, gib_to_bytes(), in_cgroup_memory_limit(), probe_cgroup_room() (+21 more)

### Community 573 - "include/strata/kernels #573"
Cohesion: 0.07
Nodes (38): card_node_bdf(), card_node_describe(), card_node_free_bytes(), card_node_mems_allowed(), card_node_node_cpus(), card_node_parse_cpulist(), card_node_pci_node(), card_node_plan_input() (+30 more)

### Community 574 - "include/strata/kernels #574"
Cohesion: 0.05
Nodes (41): FusedGrArgs, apply, bo_prev, eps, inj_prev, inject_out, lo, mixed (+33 more)

### Community 575 - "src/prefill/moe_fused_iq.cu #575"
Cohesion: 0.07
Nodes (36): WideBatch, blob, e0, e1, dev_info(), f16c_requested(), forced_ww(), host_astages() (+28 more)

### Community 576 - "src/poly/basinkv_host_test.cpp #576"
Cohesion: 0.10
Nodes (38): BasinKvPool::footprint(), basinkv_dequant_q8_rows_to_f16(), basinkv_estimate_footprint(), basinkv_generate_wht_signs(), basinkv_parse_pool_mib(), basinkv_quantize_f16_rows_to_q8(), basinkv_quantize_vec_f16_wht4(), basinkv_validate_config() (+30 more)

### Community 577 - "src/prefill/moe_fused_iq.cu #577"
Cohesion: 0.12
Nodes (37): BatchOf, block_bytes(), dotf(), __forceinline__(), grid_bytes(), grid_src(), has_min(), is_tq() (+29 more)

### Community 578 - "src/split/tools #578"
Cohesion: 0.07
Nodes (36): stat, extract_embedded_kernels(), breach(), build_line(), env_ctx(), file_line(), id_line(), lab_check() (+28 more)

### Community 579 - "src/hy4flash/run #579"
Cohesion: 0.08
Nodes (22): JMember, first, second, json_parse(), JsonParser, e_, p_, JVal (+14 more)

### Community 580 - "src/program/generate.cpp #580"
Cohesion: 0.05
Nodes (31): emit_lp_line(), GpuStage, adapt_ev, adapt_live, adapt_stream, arena, arena_bytes, cache (+23 more)

### Community 581 - "sycl/src/kernels #581"
Cohesion: 0.10
Nodes (32): bench(), check_all(), ck(), close_to(), dalloc(), down(), Entry, blob (+24 more)

### Community 582 - "third_party/strata-ggml/ggml #582"
Cohesion: 0.05
Nodes (39): ggml_cgraph, ggml_context, ggml_opt_build_type, GGML_OPT_BUILD_TYPE_FORWARD, GGML_OPT_BUILD_TYPE_GRAD, GGML_OPT_BUILD_TYPE_OPT, ggml_opt_context, ggml_opt_context_t (+31 more)

### Community 583 - "third_party/strata-gguf-py/converter #583"
Cohesion: 0.08
Nodes (5): GraniteHybridModel, NemotronHModel, NemotronHPuzzleModel, NemotronModel, NemotronNanoV2VLModel

### Community 584 - "third_party/strata-llama/ggml #584"
Cohesion: 0.05
Nodes (39): ggml_cgraph, ggml_context, ggml_opt_build_type, GGML_OPT_BUILD_TYPE_FORWARD, GGML_OPT_BUILD_TYPE_GRAD, GGML_OPT_BUILD_TYPE_OPT, ggml_opt_context, ggml_opt_context_t (+31 more)

### Community 585 - "third_party/strata-llama/ggml #585"
Cohesion: 0.08
Nodes (21): tinyBLAS_Q0_ARM, A, B, C, ith, k, lda, ldb (+13 more)

### Community 586 - "third_party/strata-llama/include #586"
Cohesion: 0.05
Nodes (39): llama_context_params, abort_callback, abort_callback_data, attention_type, cb_eval, cb_eval_user_data, ctx_other, ctx_type (+31 more)

### Community 587 - "include/strata/kernels #587"
Cohesion: 0.10
Nodes (30): f32x8_t, gcn_has_wmma(), gcn_is(), gcn_is_gfx11_wmma(), gcn_is_gfx12_wmma(), gcn_is_rdna2(), hip_lds_barrier(), i32x8_t (+22 more)

### Community 588 - "include/strata/prefill #588"
Cohesion: 0.10
Nodes (35): BlobMem, kDevice, kHost, kManaged, kUnknown, kUnregistered, Card, s120 (+27 more)

### Community 589 - "include/strata/spec #589"
Cohesion: 0.06
Nodes (30): CalAcc, kVals, n, nv, sum, vals, CostFile, cal (+22 more)

### Community 590 - "sycl/include/dpct #590"
Cohesion: 0.08
Nodes (14): bindless_image_wrapper, bindless_image_wrapper_base, _addressing_mode, _channel, _coordinate_normalization_mode, _filtering_mode, _img, create_bindless_image() (+6 more)

### Community 591 - "src/spec/draft_policy.cpp #591"
Cohesion: 0.07
Nodes (34): CostLearner::add(), DraftPolicy::apply_costs(), DraftPolicy::apply_table(), DraftPolicy::bucket(), DraftPolicy::calib_add(), DraftPolicy::chain_rate(), DraftPolicy::cost_ms(), DraftPolicy::defer_cost() (+26 more)

### Community 592 - "metal/poly_tests/hybrid_df2_state_test.cpp #592"
Cohesion: 0.06
Nodes (26): check(), main(), MockHybridEngine, blk40_kv_pos, bound, df2_epoch, df2_fused_n, df2_fused_pos0 (+18 more)

### Community 593 - "metal/src/engine #593"
Cohesion: 0.11
Nodes (35): arena_avail(), arena_budget(), arena_fill_plan(), arena_grow(), arena_keep(), arena_ple_reserve(), arena_shrink(), ArenaMem (+27 more)

### Community 594 - "src/kernels/iq_multi_parity.cpp #594"
Cohesion: 0.11
Nodes (31): bench(), block_values(), check_grouped(), check_mmvq(), check_q8_1_finite(), ck(), dalloc(), dequant_q8_1() (+23 more)

### Community 595 - "src/kernels/s2_expert_grouped_parity.cpp #595"
Cohesion: 0.11
Nodes (32): bench(), check_all(), ck(), close_to(), dalloc(), down(), Entry, blob (+24 more)

### Community 596 - "src/poly/main.cpp #596"
Cohesion: 0.13
Nodes (35): PrefixStreamLoader, check_batch(), exit_poly_fatal_gpu(), fnv1a(), inspect_prefix_file(), is_fatal_gpu_exception(), is_pid_alive(), is_prefix_bin_name() (+27 more)

### Community 597 - "src/poly/hip_split_attend_test.cu #597"
Cohesion: 0.07
Nodes (28): case_check(), ck(), Device, p, Fixture, dat, dkc, dks (+20 more)

### Community 598 - "src/prefill/moe_fp4_tc.cu #598"
Cohesion: 0.08
Nodes (32): available(), ck(), cp16_async(), cp_commit(), cp_wait0(), dev_state(), DevState, occ_d (+24 more)

### Community 599 - "src/split/tools #599"
Cohesion: 0.06
Nodes (19): Input, bstop_upto, cv, eof, lines, mu, running, seq (+11 more)

### Community 600 - "sycl/src/kernels #600"
Cohesion: 0.08
Nodes (30): gen_epilog_API_CP(), gen_log_API_CP(), gen_prolog_API_CP(), get_data_file_name(), synchronize(), cudaDeviceProp, cudaGetDevice(), cudaGetDeviceProperties() (+22 more)

### Community 601 - "sycl/include/dpct #601"
Cohesion: 0.09
Nodes (17): csr2csc_impl, csrgemm_args_info, csrgemm_args_info_hash, csrmv_impl, csrsm_impl, csrsv_impl, optimize_csrsm_impl, optimize_csrsv_impl (+9 more)

### Community 602 - "sycl/include/strata #602"
Cohesion: 0.06
Nodes (19): ArenaExpertSource, arena_, base_, dev_slice_, gguf_, gib_per_s_, load_copy_s_, load_read_s_ (+11 more)

### Community 603 - "sycl/include/strata #603"
Cohesion: 0.06
Nodes (30): Context, layer, phase, position, rows, ContextGuard, previous, flush() (+22 more)

### Community 604 - "sycl/src/kernels #604"
Cohesion: 0.12
Nodes (35): activation_f32(), bf16_bits_to_f32(), block_sum(), block_sumf(), f32_to_bf16_bits(), gr_down_kernel(), gr_gate_kernel(), gr_inject_kernel() (+27 more)

### Community 605 - "third_party/zstd-dec/common #605"
Cohesion: 0.15
Nodes (38): aligned, MEM_32bits(), MEM_check(), MEM_isLittleEndian(), MEM_read16(), MEM_read32(), MEM_read64(), MEM_readBE32() (+30 more)

### Community 606 - "sycl/include/dpct #606"
Cohesion: 0.07
Nodes (20): arg_index_input_iterator, constant_iterator, __my_counter_, __my_value_, key_value_pair, key, value, make_constant_iterator() (+12 more)

### Community 607 - "sycl/include/strata #607"
Cohesion: 0.07
Nodes (26): ExpertJobMulti, act, blob, fmt, nact, nt, out, build_window_jobs() (+18 more)

### Community 608 - "include/strata/kernels #608"
Cohesion: 0.09
Nodes (33): gfx_arch_is_gfx103x_i8(), i8_chunk_default_allows(), i8_expert_class_default(), i8_expert_takes(), i8_fewrows_class_default(), i8_fewrows_limit(), i8_fewrows_takes(), i8_layer_takes() (+25 more)

### Community 609 - "sycl/include/dpct #609"
Cohesion: 0.07
Nodes (20): compare_key_fun, comp, mark_functor_const, op, predicate_key_fun, pred, replace_if_fun, new_value (+12 more)

### Community 610 - "src/kernels/native_i8_parity.cpp #610"
Cohesion: 0.08
Nodes (31): block_values(), check(), check_carved(), ck(), dalloc(), hash_bits(), main(), name_of() (+23 more)

### Community 611 - "sycl/include/dpct #611"
Cohesion: 0.07
Nodes (11): dev_mgr, DEFAULT_DEVICE_ID, _dev_stack, _devs, m_mutex, filter_device(), get_major_version(), get_minor_version() (+3 more)

### Community 612 - "sycl/src/prefill #612"
Cohesion: 0.06
Nodes (25): force_pageable(), Stager, active, buf, cv, device, dma_done, done_seq (+17 more)

### Community 613 - "third_party/strata-llama/ggml #613"
Cohesion: 0.10
Nodes (14): acc_t, mma_instr<ggml_bf16_t>, mma_instr<ggml_fp16_t>, tinyBLAS_HP16_PPC, A, B, C, ith (+6 more)

### Community 614 - "third_party/strata-llama/vendor #614"
Cohesion: 0.11
Nodes (36): XXH3_accumulate_512_avx2(), XXH3_accumulate_512_avx512(), XXH3_accumulate_512_neon(), XXH3_accumulate_512_scalar(), XXH3_accumulate_512_sse2(), XXH3_accumulate_512_sve(), XXH3_combine16(), XXH3_initCustomSecret_scalar() (+28 more)

### Community 615 - "src/quant/selfcheck.cpp #615"
Cohesion: 0.10
Nodes (26): ActKernel, act, arith, fn, isa, name, ActQuantFn, dot_ref() (+18 more)

### Community 616 - "src/split/tools #616"
Cohesion: 0.06
Nodes (30): Check, bad_groups, groups, ref, fnv1a64(), for_each_format(), Format, B (+22 more)

### Community 617 - "src/hy4flash/metal #617"
Cohesion: 0.07
Nodes (21): HySpill, adopted, busy_, Cand, seq, start, cap_, cur_ (+13 more)

### Community 618 - "src/hy4flash/metal #618"
Cohesion: 0.10
Nodes (33): v_attn_out(), v_epi(), v_erf(), v_fill_newline(), v_fix_iq(), v_fix_k(), v_fix_pool(), v_fix_q() (+25 more)

### Community 619 - "src/poly/conv_disk_writer.hpp #619"
Cohesion: 0.08
Nodes (28): conv_filename(), CompletedEvent, key, ok, path_utf8, pruned_fnames, Job, before_write_hook (+20 more)

### Community 620 - "src/poly/moe_mxfp8.cu #620"
Cohesion: 0.11
Nodes (31): b_row(), b_tile_row(), ck(), convert_q8_0_gpu(), convert_q8_0_host(), convert_q8_0_to_mxfp8_kernel(), cp_async16_ca(), cp_async16_cg() (+23 more)

### Community 621 - "third_party/strata-gguf-py/converter #621"
Cohesion: 0.08
Nodes (7): LFM25AudioTokenizer, LFM2AudioModel, LFM2ColBertModel, LFM2Model, LFM2MoeModel, LFM2VLModel, WavTokenizerDecModel

### Community 622 - "third_party/strata-llama/ggml #622"
Cohesion: 0.08
Nodes (31): calculate_input_coord(), calculate_kernel_bounds(), conv2d_cuda(), conv2d_cuda_f16(), conv2d_cuda_f32(), conv2d_kernel(), conv_params, B (+23 more)

### Community 623 - "third_party/strata-llama/ggml #623"
Cohesion: 0.07
Nodes (26): conv2d_dw_kernel(), conv2d_dw_kernel_bounds, x_max, x_min, y_max, y_min, conv2d_dw_params, batches (+18 more)

### Community 624 - "third_party/strata-llama/src #624"
Cohesion: 0.05
Nodes (35): llama_logit_bias, bias, token, llama_sampler_backend, is_init, name, name_ext, support (+27 more)

### Community 625 - "third_party/strata-llama/tools #625"
Cohesion: 0.08
Nodes (21): clip_image_f32, add_newline, add_viewsep, anyres, clip_image_f32_batch, entries, is_audio, buf (+13 more)

### Community 626 - "include/strata/core #626"
Cohesion: 0.11
Nodes (31): alloc_locked(), free_locked(), host_alloc_guarded(), pin_exhausted_hint(), pin_note_arena(), pin_register(), pin_reserve_release_hard(), pin_reserve_release_soft() (+23 more)

### Community 627 - "include/strata/kernels #627"
Cohesion: 0.05
Nodes (37): MkGdnArgs, beta, bo, chunk, conv_channels, counters, diag, dt (+29 more)

### Community 628 - "include/strata/tp #628"
Cohesion: 0.12
Nodes (16): MpiRuntime, finished_, sequence_, timeout_, MpiRuntime::agree(), MpiRuntime::broadcast(), MpiRuntime::broadcast_control(), MpiRuntime::check() (+8 more)

### Community 629 - "src/kernels/cuda #629"
Cohesion: 0.13
Nodes (29): i8_block_bytes(), i8_block_vals(), i8_code(), i8_convert(), i8_dot0(), i8_gg_type(), i8_grid_src(), i8_grid_words() (+21 more)

### Community 630 - "src/poly/cpu_experts.hpp #630"
Cohesion: 0.06
Nodes (23): Aside, done_, failed_, fn_, posted_, quit_, sleeping_, th_ (+15 more)

### Community 631 - "src/poly/expert_card.hpp #631"
Cohesion: 0.05
Nodes (25): ExpertCard, acc_, arena_, arena_bytes_, d_, g_, h_, Job (+17 more)

### Community 632 - "src/poly/spill_test.cpp #632"
Cohesion: 0.10
Nodes (23): make_file(), make_spill_template(), open_spill_file_with_fallback(), open_unlinked_spill_file(), otmpfile_unsupported_errno(), check(), count_dir_entries(), fill_pattern() (+15 more)

### Community 633 - "src/qwen35/q36_engine.cu #633"
Cohesion: 0.06
Nodes (33): PeerTier, arena, bytes, cap_ent, cap_groups, comp, device, entries (+25 more)

### Community 634 - "sycl/include/dpct #634"
Cohesion: 0.08
Nodes (11): image_wrapper_base, _data, _sampling_info, sampling_info, _addressing_mode, _coordinate_normalization_mode, _filtering_mode, _max_anisotropy (+3 more)

### Community 635 - "third_party/strata-ggml/ggml #635"
Cohesion: 0.05
Nodes (35): ggml_backend_sched, backends, bufts, callback_eval, callback_eval_user_data, context_buffer, context_buffer_size, ctx (+27 more)

### Community 636 - "third_party/strata-llama/ggml #636"
Cohesion: 0.05
Nodes (37): ggml_type, GGML_TYPE_BF16, GGML_TYPE_COUNT, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_F64, GGML_TYPE_I16, GGML_TYPE_I32 (+29 more)

### Community 637 - "third_party/strata-llama/ggml #637"
Cohesion: 0.05
Nodes (35): ggml_backend_sched, backends, bufts, callback_eval, callback_eval_user_data, context_buffer, context_buffer_size, ctx (+27 more)

### Community 638 - "third_party/strata-llama/ggml #638"
Cohesion: 0.08
Nodes (32): calculate_input_coord(), calculate_kernel_bounds(), conv2d_kernel(), conv2d_kernel_bounds, x_max, x_min, y_max, y_min (+24 more)

### Community 639 - "third_party/strata-llama/vendor #639"
Cohesion: 0.12
Nodes (34): stbi__addsizes_valid(), stbi__bitcount(), stbi__bmp_load(), stbi__compute_transparency(), stbi__compute_transparency16(), stbi__convert_format(), stbi__create_png_alpha_expand8(), stbi__create_png_image() (+26 more)

### Community 640 - "sycl/include/strata #640"
Cohesion: 0.08
Nodes (26): doorbell_plain_payload(), doorbell_uncached_read, doorbell_uncached_write, load_mapped_float4(), spin_bound_for(), spin_drafts_need_long_bound(), spin_host_waits_expected(), spin_host_waits_flag() (+18 more)

### Community 641 - "metal/src/gpu #641"
Cohesion: 0.06
Nodes (33): Alloc, buf, bytes, cpu, gpu, holds, host, purged (+25 more)

### Community 642 - "include/strata/core #642"
Cohesion: 0.09
Nodes (28): kfd_settle_flag(), own_proc_dir(), parse_evicted_ms(), read_own_evicted_ms(), Reading, Kind, Missing, Ok (+20 more)

### Community 643 - "src/prefill/gemm.cu #643"
Cohesion: 0.07
Nodes (31): Gemm::bf16_hcd_exact(), hipblaslt_solution_for(), HipLtCachedAlgo, algo, supported, workspace_bytes, HipLtCallKey, beta_bits (+23 more)

### Community 644 - "src/split/src #644"
Cohesion: 0.09
Nodes (33): fork, lock_line(), lock_parts(), LockEnv, avail, limit, limit_hard, raised (+25 more)

### Community 645 - "sycl/include/dpct #645"
Cohesion: 0.22
Nodes (26): geqrf(), geqrf_scratchpad_size(), gesvd(), gesvd_scratchpad_size(), getrf(), getrf_scratchpad_size(), getrs(), hegvd() (+18 more)

### Community 646 - "third_party/zstd-dec/common #646"
Cohesion: 0.13
Nodes (25): ZSTD_countLeadingZeros32(), ZSTD_countLeadingZeros32_fallback(), ZSTD_countLeadingZeros64(), ZSTD_countTrailingZeros32(), ZSTD_countTrailingZeros32_fallback(), ZSTD_countTrailingZeros64(), ZSTD_highbit32(), ZSTD_NbCommonBytes() (+17 more)

### Community 647 - "include/strata/core #647"
Cohesion: 0.06
Nodes (19): RemoteExpertOpt, h_mask_, h_sum_, m_mask_, m_sum_, peers_, token_begin_, tokens_ (+11 more)

### Community 648 - "src/prefill/moe_helpers.cu #648"
Cohesion: 0.08
Nodes (27): GatherGroup, blob, first, n, blocks(), ck(), copy16_group_kernel(), copy16_kernel() (+19 more)

### Community 649 - "third_party/strata-llama/src #649"
Cohesion: 0.06
Nodes (15): llama_model_qwen4exp, llama_model_qwen4exp::build_arch_graph(), llama_model_qwen4exp::llm_graph_input_qsa, bias, blk_bias, blk_cells, blk_pos, cell_blk (+7 more)

### Community 650 - "src/kernels/cuda #650"
Cohesion: 0.13
Nodes (30): dot8(), dot8i(), dot8q(), down_a8_body(), grid_barrier_bounded(), inject_slice(), launch_gr(), max8() (+22 more)

### Community 651 - "src/kernels/sampler_parity.cpp #651"
Cohesion: 0.12
Nodes (25): bench_sampled(), check(), DeviceRows, h, hist_len, l, n_tokens, nv (+17 more)

### Community 652 - "src/platform/direct_file.cpp #652"
Cohesion: 0.06
Nodes (25): DirectFile::Impl, all_reqs, cv, cv_done, cv_work, done, fd, file (+17 more)

### Community 653 - "src/poly/host_res_alloc_test.cpp #653"
Cohesion: 0.08
Nodes (25): HostResBuffer, bytes, pinned, ptr, rows, FakeAlloc, fail_pageable, fallback_calls (+17 more)

### Community 654 - "sycl/include/strata #654"
Cohesion: 0.09
Nodes (15): CapturedGraph, done_, done__ct1, exec_, graph_, CapturedGraph::begin(), CapturedGraph::end(), CapturedGraph::launch() (+7 more)

### Community 655 - "sycl/src/kernels #655"
Cohesion: 0.15
Nodes (21): command_graph_exec_ptr, bench(), block_values(), check(), check_kq(), ck(), dalloc(), dq_block() (+13 more)

### Community 656 - "sycl/src/kernels #656"
Cohesion: 0.06
Nodes (32): Smem, Smem70, alpha, k, KROW, ks, lsum, mrow (+24 more)

### Community 657 - "sycl/src/platform #657"
Cohesion: 0.06
Nodes (25): DirectFile::Impl, all_reqs, cv, cv_done, cv_work, done, fd, file (+17 more)

### Community 658 - "tests/core/gguf_fixture.hpp #658"
Cohesion: 0.13
Nodes (31): f32(), i32(), Kv, arr, elem, f, key, s (+23 more)

### Community 659 - "third_party/stb/stb_image.h #659"
Cohesion: 0.13
Nodes (33): stbi__addsizes_valid(), stbi__bitcount(), stbi__bmp_load(), stbi__compute_y_16(), stbi__convert_8_to_16(), stbi__convert_format(), stbi__convert_format16(), stbi__do_png() (+25 more)

### Community 660 - "third_party/strata-gguf-py/gguf #660"
Cohesion: 0.06
Nodes (35): Keys, Activation, Adapter, Adapters, Attention, Indexer, AttnRes, Classifier (+27 more)

### Community 661 - "third_party/strata-llama/ggml #661"
Cohesion: 0.08
Nodes (25): calculate_input_coord(), calculate_kernel_bounds(), conv2d_dw_kernel(), conv_params, batches, channels, dilation_x, dilation_y (+17 more)

### Community 662 - "third_party/strata-llama/ggml #662"
Cohesion: 0.08
Nodes (14): args_selector<n_nondefault_params, n_default_params, R(Ts...)>, args_buffer, kernel_params, params_num, async_dpct_memcpy(), dpct_memcpy(), dpct_memset(), get_copy_range() (+6 more)

### Community 663 - "sycl/include/dpct #663"
Cohesion: 0.09
Nodes (16): group, group_base, logical_group, type, group_type, logical_group, root_group, sub_group (+8 more)

### Community 664 - "include/strata/core #664"
Cohesion: 0.09
Nodes (14): ExchangeStorage, blob_bytes_, buffer_bytes_, buffers_, classes_, count_, expert_bytes_, expert_count_ (+6 more)

### Community 665 - "include/strata/hip_uma_guard.hpp #665"
Cohesion: 0.09
Nodes (30): advise_no_thp_linux(), alloc_gpu_buffer(), AmdGen, Rdna2, Rdna3, Rdna35, Rdna4, Unknown (+22 more)

### Community 666 - "src/prefill/gdn_chunk.cu #666"
Cohesion: 0.08
Nodes (21): check(), Err, abs_, rel_, expect(), main(), ref_full(), Rng (+13 more)

### Community 667 - "include/strata/prefill #667"
Cohesion: 0.08
Nodes (28): default_share_has_work(), default_share_layout(), default_share_memory_verdict(), link_pool_factor(), link_rule(), link_rule_enabled(), link_rule_floor(), LinkRule (+20 more)

### Community 668 - "src/quant/act_ref.cpp #668"
Cohesion: 0.10
Nodes (25): f32_from_bits(), f32_to_bits(), fp16_to_fp32(), fp32_to_fp16(), best_index_int8(), get_scale_min_k4_ref(), iq4_nl_ref(), make_qkx2_quants_ref() (+17 more)

### Community 669 - "src/hy4flash/run #669"
Cohesion: 0.06
Nodes (31): cg_capture_one(), CgEntry, g_gpuexp, g_l0, g_l11_41, g_l1_10, g_peers, g_pre (+23 more)

### Community 670 - "src/kernels/cuda #670"
Cohesion: 0.06
Nodes (28): data_layout, DATA_LAYOUT_I_MAJOR, DATA_LAYOUT_I_MAJOR_MIRRORED, DATA_LAYOUT_J_MAJOR, DATA_LAYOUT_J_MAJOR_MIRRORED, mma(), tile, dl (+20 more)

### Community 671 - "src/poly/prefill_q8_gemm.cu #671"
Cohesion: 0.12
Nodes (26): cp16_cg_zfill(), cp16_tma(), cp16_zfill(), cp8_zfill(), cp_commit(), cp_mb_arrive(), cp_wait(), EncodeFn (+18 more)

### Community 672 - "sycl/include/dpct #672"
Cohesion: 0.07
Nodes (11): image_data, _channel, _data, _pitch, image_data_type, linear, matrix, pitch (+3 more)

### Community 673 - "third_party/strata-llama/ggml #673"
Cohesion: 0.12
Nodes (11): tinyBLAS_Q0_PPC, A, B, C, ith, k, kc, lda (+3 more)

### Community 674 - "third_party/strata-llama/src #674"
Cohesion: 0.08
Nodes (24): llm_tokenizer_ugm, escaped_space, max_score, min_score, prefix_replacements, prefix_replacements_size, llm_tokenizer_ugm_session, best_tokenization (+16 more)

### Community 675 - "include/strata/core #675"
Cohesion: 0.08
Nodes (17): TwoPriorityExpertScheduler, bind_fn_, cancel_epoch_, chunk_bytes_, complete_fn_, cv_, demand_waiting_, done_cv_ (+9 more)

### Community 676 - "src/program/generate.cpp #676"
Cohesion: 0.08
Nodes (17): checkpoint_restore(), checkpoint_save(), CheckpointPool, free_, mu_, ConvCheckpoint, ImgKey, ParkPoolsBudget (+9 more)

### Community 677 - "src/poly/project_mixed_test.cu #677"
Cohesion: 0.13
Nodes (26): bench(), build(), Built, m, w, xq, ya, yb (+18 more)

### Community 678 - "src/poly/cpu_experts_sme.cpp #678"
Cohesion: 0.20
Nodes (26): bf16_to_f16_row(), Clock, dequant_chunk_f16(), dequant_chunk_f32(), dequant_row_iq1_s_f16(), dequant_row_iq2_s_f16(), dequant_row_iq2_xs_f16(), dequant_row_iq2_xxs_f16() (+18 more)

### Community 679 - "include/strata/core #679"
Cohesion: 0.07
Nodes (20): HostMemoryReading, available, credit, current, limit, mem_available, source, MemoryProbePaths (+12 more)

### Community 680 - "include/strata/core #680"
Cohesion: 0.07
Nodes (13): SegmentPool, base_, granule, kFilling, kFreeCold, kFreeWarm, kUsed, min_alloc (+5 more)

### Community 681 - "include/strata/prefill #681"
Cohesion: 0.07
Nodes (29): kva_engine(), KvaConfig, any_model, capture, capture_dir, capture_fp32, draft_floor, explicit_on (+21 more)

### Community 682 - "metal/kernels/sample.metal #682"
Cohesion: 0.09
Nodes (28): ArgArgs, n_vocab, parts, argmax_final(), argmax_part(), better(), philox_u(), samp_part() (+20 more)

### Community 683 - "metal/src/poly #683"
Cohesion: 0.09
Nodes (27): Args, dim, eps, heads, kind, kv, p, pos (+19 more)

### Community 684 - "src/core/spec_prob_test.cpp #684"
Cohesion: 0.11
Nodes (30): Chain, chain_list(), min_p, temp, top_k, top_p, Chi, crit (+22 more)

### Community 685 - "src/hy4flash/run #685"
Cohesion: 0.11
Nodes (28): decode_eo8(), decode_eo_raw(), gemv_dp4a_body(), gemv_dp4a_by_m(), k_gemv_dp4a(), k_gemv_multi_dp4a(), launch_gemv_dp4a(), linear_h_gemv_dp4a() (+20 more)

### Community 686 - "src/image/te #686"
Cohesion: 0.10
Nodes (25): to_f16_resident(), check_one(), main(), put_f16(), synthetic(), Tally, dev_s, mismatches (+17 more)

### Community 687 - "src/poly/suffix_tree.hpp #687"
Cohesion: 0.09
Nodes (21): ContextSuffixAutomaton, cur_, Edge, dst, tok, kMaxStates, last_match_len_, last_match_pos_ (+13 more)

### Community 688 - "src/program/generate.cpp #688"
Cohesion: 0.06
Nodes (29): adapt_copy_h2d(), AHome, cache, dev, ev, stream, used, Df2PromptLand (+21 more)

### Community 689 - "src/split/src #689"
Cohesion: 0.13
Nodes (30): gdn_cp16(), gdn_cp4(), gdn_cp_commit(), gdn_cp_wait_all(), gdn_tc_prep_kernel(), gdn_tc_run(), gdn_tc_scan_kernel(), gtc_lds128() (+22 more)

### Community 690 - "sycl/src/program #690"
Cohesion: 0.07
Nodes (19): JobThread, cv_, done_, has_, job_, mu_, quit_, th_ (+11 more)

### Community 691 - "third_party/strata-gguf-py/gguf #691"
Cohesion: 0.09
Nodes (7): LocalTensor, LocalTensorRange, model_weight_count_rounded_notation(), RemoteTensor, SafetensorRemote, SafetensorsLocal, size_label()

### Community 693 - "third_party/strata-llama/ggml #693"
Cohesion: 0.06
Nodes (33): library_data_t, complex_bfloat16, complex_double, complex_float, complex_half, complex_int16, complex_int32, complex_int4 (+25 more)

### Community 694 - "third_party/strata-llama/src #694"
Cohesion: 0.08
Nodes (17): llama_adapter_cvec, bufs, ctxs, layer_end, layer_start, tensors, llama_adapter_lora, ab_map (+9 more)

### Community 695 - "third_party/strata-llama/src #695"
Cohesion: 0.07
Nodes (12): llama_model_rwkv6, graph, llama_model_rwkv6qwen2, graph, llm_build_rwkv6_base, llm_build_rwkv6_base::build_rwkv6_channel_mix(), llm_build_rwkv6_base::llm_build_rwkv6_base(), llama_model_rwkv6::build_arch_graph() (+4 more)

### Community 696 - "sycl/include/dpct #696"
Cohesion: 0.09
Nodes (12): activation_desc, _alg, _alpha, _beta, convolution_algorithm_info, algo, status, pooling_desc (+4 more)

### Community 697 - "sycl/include/dpct #697"
Cohesion: 0.10
Nodes (14): output_argument_info, _alpha, _beta, _data, _desc, _name, memory_desc_ext, _desc (+6 more)

### Community 698 - "sycl/include/dpct #698"
Cohesion: 0.10
Nodes (24): matrix_handle_manager, csrgemm(), csrgemm2(), csrgemm2_get_buffer_size(), csrgemm2_info, col_ind_axb, matmat_desc, matrix_c_datatype (+16 more)

### Community 699 - "sycl/src/kernels #699"
Cohesion: 0.06
Nodes (31): W, d, hi, lo, W, d, half, q (+23 more)

### Community 700 - "include/strata/program #700"
Cohesion: 0.07
Nodes (20): ParCounters, adapt_ms_, adm_, adm_drain_ms_, adm_drains_, adm_ms_, adm_tokens_, drains_busy_ (+12 more)

### Community 701 - "sycl/src/core #701"
Cohesion: 0.06
Nodes (32): WeightKind, Bf16InF32, F16InF32, F32, Verbatim, Want1, elements, gdn_only (+24 more)

### Community 702 - "include/strata/kernels #702"
Cohesion: 0.17
Nodes (17): hip_dp4a(), hip_fp4_lut16(), hip_iq4_lut16(), hip_iq_sign_negate(), hip_ld_b2(), hip_ld_b4(), hip_q8_1_ds(), hip_q8_1_finite() (+9 more)

### Community 703 - "include/strata/tp #703"
Cohesion: 0.11
Nodes (14): NcclSession, comm_, timeout_, cuda_check(), NcclSession::abort(), NcclSession::broadcast_bytes(), NcclSession::exchange(), NcclSession::gather() (+6 more)

### Community 704 - "src/poly/inkling2_kvq8_test.cu #704"
Cohesion: 0.13
Nodes (29): attn_of(), batch(), Case, bias, q, r, scale, sink (+21 more)

### Community 705 - "src/poly/poly_regression_test.cpp #705"
Cohesion: 0.14
Nodes (14): GgufBuilder, kTypeBF16, kTypeF32, kTypeQ8_0, Kv, key, type, val (+6 more)

### Community 706 - "third_party/zstd-dec/common #706"
Cohesion: 0.14
Nodes (26): BIT_readBits(), FSE_buildDTable_internal(), FSE_buildDTable_wksp(), FSE_decompress_usingDTable_generic(), FSE_decompress_wksp_bmi2(), FSE_decompress_wksp_body(), FSE_decompress_wksp_body_bmi2(), FSE_decompress_wksp_body_default() (+18 more)

### Community 707 - "sycl/include/dpct #707"
Cohesion: 0.12
Nodes (17): cache_map_type, primitive_and_args, args, primitive, primitive_cache, cache_map, _capacity, primitive_cache_key_type (+9 more)

### Community 708 - "include/strata/core #708"
Cohesion: 0.09
Nodes (20): auto_conversation_cache_mib(), evict_for_ram(), EvictForRam, cannot_help, evicted, fits, no_progress, short_by (+12 more)

### Community 709 - "sycl/src/core #709"
Cohesion: 0.08
Nodes (23): dense_slab_trim(), DenseSlab, Block, base, size, used, blocks, mu (+15 more)

### Community 710 - "src/kernels/s_gemv_q8k_parity.cpp #710"
Cohesion: 0.08
Nodes (27): Codebook, Affine, Iq4Nl, Case, bias, bits, cb, group (+19 more)

### Community 711 - "include/strata/prefill #711"
Cohesion: 0.09
Nodes (20): own_only_count_layer(), own_only_line(), OwnOnlyLineDeferred, big_, have_, layers_, peer_off_, pieces_printed_ (+12 more)

### Community 712 - "include/strata/prefill #712"
Cohesion: 0.09
Nodes (28): advantage_ms(), Card, blob_mb, card_known(), link_gbps, sm, Constants, a_p (+20 more)

### Community 713 - "src/quant/x86 #713"
Cohesion: 0.10
Nodes (18): dot4(), h2f(), h2f_scale(), row_multi(), unpack64(), unpack64(), dispatch_bias_avx2(), dispatch_nt_avx2() (+10 more)

### Community 714 - "metal/include/strata #714"
Cohesion: 0.07
Nodes (29): ProfCat, Attention, ConvMix, Count, DraftDs, GdnOther, GdnScan, GemmPrefill (+21 more)

### Community 715 - "src/kernels/cpu #715"
Cohesion: 0.11
Nodes (28): tq_rows_own(), env_isa_cap(), bench(), BenchExpert, d_row, dn, gu, gu_row (+20 more)

### Community 716 - "src/kernels/cuda #716"
Cohesion: 0.16
Nodes (30): apply_sign_nib4(), chunk_bytes_of(), chunk_u32_of(), current_cc(), decode_k4_scale_min(), decode_q3k_scale(), dense_i8_tc_decode_kernel(), dense_i8_tc_decode_ksplit_kernel() (+22 more)

### Community 717 - "src/poly/dmtp_poly.hpp #717"
Cohesion: 0.06
Nodes (29): block_size, clip_mlp_output, cond_eps, cond_rank, conv_group_size, conv_kernel_size, full_attention_layers, hc_count (+21 more)

### Community 718 - "src/poly/gdn_mma_test.cu #718"
Cohesion: 0.10
Nodes (24): ck(), compare(), Data, a, b, dec, dt, n (+16 more)

### Community 719 - "src/poly/hc_fp8.cu #719"
Cohesion: 0.18
Nodes (27): cp_async_ca_zfill(), cp_async_cg_zfill(), cp_commit(), cp_wait(), float_to_e4m3_rn(), hc_fp8_down_decode_pdl_kernel(), hc_fp8_gemm_64x128_kernel(), hc_fp8_gemm_small_kernel() (+19 more)

### Community 720 - "src/poly/inkling2.hpp #720"
Cohesion: 0.06
Nodes (30): Block, a_conv, attn_norm, attn_query, ctrl, extent, f_conv, ffn_norm (+22 more)

### Community 721 - "src/poly/inkling2_kvq4_test.cu #721"
Cohesion: 0.13
Nodes (28): attn_of(), Case, bias, q, r, scale, sink, check_rounding() (+20 more)

### Community 722 - "src/poly/win_direct_io.cpp #722"
Cohesion: 0.06
Nodes (25): impl_, align, all_reqs, bounce, bounce_slot_bytes, call_mu, cv, cv_done (+17 more)

### Community 723 - "src/qwen35/q36ref.cu #723"
Cohesion: 0.11
Nodes (29): , block_sum(), deq32(), h2f(), h2f_host(), k_attn(), k_attn_prep(), k_conv() (+21 more)

### Community 724 - "third_party/strata-llama/ggml #724"
Cohesion: 0.07
Nodes (28): ggml_cgraph, ggml_context, ggml_cplan, abort_callback, abort_callback_data, n_threads, threadpool, use_ref (+20 more)

### Community 725 - "third_party/strata-llama/ggml #725"
Cohesion: 0.06
Nodes (13): cpuid_x86, brand, f_1_ecx, f_1_edx, f_7_1_eax, f_7_ebx, f_7_ecx, f_7_edx (+5 more)

### Community 726 - "third_party/strata-llama/ggml #726"
Cohesion: 0.13
Nodes (23): rvv_simd_gemm_dispatch_tail(), rvv_simd_gemm_ukernel(), simd_gemm(), simd_gemm_ukernel(), __avx_f32cx8_load(), __avx_f32cx8_store(), ggml_lookup_fp16_to_fp32(), __lasx_f32cx8_load() (+15 more)

### Community 727 - "include/strata/core #727"
Cohesion: 0.09
Nodes (18): VramCopybackQueue, busy_, copy_fn_, cv_, done_cv_, Job, bytes, dev_src (+10 more)

### Community 728 - "sycl/include/dpct #728"
Cohesion: 0.10
Nodes (11): dense_matrix_desc, _col_num, _layout, _leading_dim, _row_num, _value, _value_type, dense_vector_desc (+3 more)

### Community 729 - "misc #729"
Cohesion: 0.18
Nodes (5): hsum(), load(), madd(), set_zero(), vlmax()

### Community 730 - "metal/kernels/mma.metal #730"
Cohesion: 0.07
Nodes (17): DW, DW<T_BF16>, DW<T_F32>, DW<T_Q2_0>, DW<T_Q2_K>, DW<T_Q3_K>, DW<T_Q4_K>, DW<T_Q5_1> (+9 more)

### Community 731 - "metal/src/ref_quant.h #731"
Cohesion: 0.07
Nodes (30): , BF16, F16, F32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS (+22 more)

### Community 732 - "src/hy4flash/metal #732"
Cohesion: 0.08
Nodes (18): finite_row(), GenReq, ids, images, max_new, prefill_only, s, hy4_serve_main() (+10 more)

### Community 733 - "src/hy4flash/metal #733"
Cohesion: 0.07
Nodes (21): Spec, cfg, cn, cy, DM, EDGE, Iter, ms (+13 more)

### Community 734 - "src/hy4flash/run #734"
Cohesion: 0.07
Nodes (29): DevStepArgs, idx_G, idx_tp, is_tree, mla_tp, mla_tree, p0, MlaAttnArgs (+21 more)

### Community 735 - "src/kernels/cpu #735"
Cohesion: 0.17
Nodes (17): dangling_else_guard(), DynamicCpuSet, set_, expect_affinity(), failed_pin_preserves_affinity(), get_affinity(), initial_cpu_count(), main() (+9 more)

### Community 736 - "src/poly/prefill_slice.hpp #736"
Cohesion: 0.10
Nodes (15): PrefillSliceConfig, decode_share, enabled, max_chunk, min_chunk, target_slice_ms, PrefillSliceController, cfg_ (+7 more)

### Community 737 - "src/qwen35/q36_engine.cu #737"
Cohesion: 0.06
Nodes (22): Hy, exp_in_slot, score, slot_of, slot_of_d, Sess, active, ckpt_last_k (+14 more)

### Community 738 - "sycl/include/dpct #738"
Cohesion: 0.11
Nodes (16): order_t, col, col32, col32_2r_4r4, col4_4r2_8c, row, abs_max_op, absmax_impl (+8 more)

### Community 739 - "tests/prefill/routed_stream_test.cpp #739"
Cohesion: 0.07
Nodes (27): Sim, a_consumed, a_issued, c, ck, cl, cnt, depth_violation (+19 more)

### Community 740 - "third_party/stb/stb_image.h #740"
Cohesion: 0.19
Nodes (27): stbi__addints_valid(), stbi__build_fast_ac(), stbi__build_huffman(), stbi__cleanup_jpeg(), stbi__decode_jpeg_header(), stbi__decode_jpeg_image(), stbi__err(), stbi__extend_receive() (+19 more)

### Community 741 - "third_party/strata-gguf-py/converter #741"
Cohesion: 0.13
Nodes (7): AudioFlamingo3WhisperEncoderModel, GlmASRWhisperEncoderModel, MERaLiONWhisperEncoderModel, UltravoxModel, UltravoxWhisperEncoderModel, VoxtralWhisperEncoderModel, WhisperEncoderModel

### Community 742 - "sycl/include/dpct #742"
Cohesion: 0.11
Nodes (19): atomic, atomic_compare_exchange_strong(), __d, default_read_modify_write_order, default_read_order, default_scope, default_write_order, atomic_exchange() (+11 more)

### Community 743 - "include/strata/core #743"
Cohesion: 0.13
Nodes (25): arena_hard_limit_need(), arena_need_with_keep(), arena_ram_fallback_allowed(), arena_ram_verdict(), arena_shortfall_served_by_file_cache(), ArenaRamVerdict, FallBack, Load (+17 more)

### Community 744 - "include/strata/core #744"
Cohesion: 0.13
Nodes (13): Manifest, budgets_, dirty_, mu_, paths_, warned_, PathEntry, detail (+5 more)

### Community 745 - "src/kernels/cpu #745"
Cohesion: 0.15
Nodes (25): TqAct, d, q, TqIsa, avx2, avx512, scalar, tq_rows_avx2() (+17 more)

### Community 746 - "metal/src/poly #746"
Cohesion: 0.10
Nodes (26): Args, dim, eps, heads, kind, kv, p, pos (+18 more)

### Community 747 - "src/kernels/decode_cluster_parity.cpp #747"
Cohesion: 0.14
Nodes (20): am_name(), bench(), ck(), Dev, n, p, fill_logits(), fill_row() (+12 more)

### Community 748 - "src/poly/qsa_gdn_opt_test.cu #748"
Cohesion: 0.22
Nodes (24): ck(), compare_vec(), d_alloc(), d_download(), d_upload(), dequant_q8_1_bytes(), DiffStats, cosine (+16 more)

### Community 749 - "src/prefill/gdn_rec_parity.cu #749"
Cohesion: 0.13
Nodes (23): gdn_chunk_scan_kernel(), gdn_cp16(), gdn_cp4(), gdn_cp_commit(), gdn_cp_wait_all(), gdn_cp_wait_prev(), gdn_out_norm_kernel(), gdn_out_norm_old_kernel() (+15 more)

### Community 750 - "src/prefill/prefill.cpp #750"
Cohesion: 0.07
Nodes (29): PfPhase, kPfCombine, kPfCount, kPfDequant, kPfGather, kPfGdn, kPfGdnConv, kPfGdnOut (+21 more)

### Community 751 - "tests/cuda/prefill_decode_golden.cu #751"
Cohesion: 0.12
Nodes (24): built_here(), ck(), Fmt, name, oracle, t, fnv_bytes(), half_fields() (+16 more)

### Community 752 - "third_party/stb/stb_image.h #752"
Cohesion: 0.11
Nodes (25): load_jpeg_image(), resample_row_1(), stbi__blinn_8x8(), stbi__compute_transparency(), stbi__compute_transparency16(), stbi__compute_y(), stbi__copyval(), stbi__create_png_alpha_expand8() (+17 more)

### Community 753 - "third_party/strata-ggml/ggml #753"
Cohesion: 0.07
Nodes (29): ggml_ftype, GGML_FTYPE_ALL_F32, GGML_FTYPE_MOSTLY_BF16, GGML_FTYPE_MOSTLY_F16, GGML_FTYPE_MOSTLY_IQ1_M, GGML_FTYPE_MOSTLY_IQ1_S, GGML_FTYPE_MOSTLY_IQ2_S, GGML_FTYPE_MOSTLY_IQ2_XS (+21 more)

### Community 754 - "third_party/strata-llama/ggml #754"
Cohesion: 0.07
Nodes (29): ggml_ftype, GGML_FTYPE_ALL_F32, GGML_FTYPE_MOSTLY_BF16, GGML_FTYPE_MOSTLY_F16, GGML_FTYPE_MOSTLY_IQ1_M, GGML_FTYPE_MOSTLY_IQ1_S, GGML_FTYPE_MOSTLY_IQ2_S, GGML_FTYPE_MOSTLY_IQ2_XS (+21 more)

### Community 755 - "third_party/strata-llama/vendor #755"
Cohesion: 0.19
Nodes (26): stbi__addints_valid(), stbi__build_fast_ac(), stbi__build_huffman(), stbi__cleanup_jpeg(), stbi__decode_jpeg_header(), stbi__decode_jpeg_image(), stbi__err(), stbi__extend_receive() (+18 more)

### Community 756 - "sycl/include/dpct #756"
Cohesion: 0.21
Nodes (22): conversion_scope, index, index_and_value, csr2csc(), csrmm(), csrmv(), csrsm(), csrsv() (+14 more)

### Community 757 - "include/strata/core #757"
Cohesion: 0.11
Nodes (18): BatchWindowSample, active_rows, elapsed_ms, processed_rows, windows, BatchWindowSampler, enabled_, first_ (+10 more)

### Community 758 - "include/strata/core #758"
Cohesion: 0.07
Nodes (7): CapturedGraph, done_, exec_, graph_, GraphRegistry, graphs_, stream_

### Community 759 - "sycl/src/core #759"
Cohesion: 0.10
Nodes (11): Dflash2Drafter::alloc(), Dflash2Drafter::bind(), Dflash2Drafter::bind_raw(), Dflash2Drafter::capture(), Dflash2Drafter::context(), Dflash2Drafter::debug_ring(), Dflash2Drafter::draft(), Dflash2Drafter::gather_draft_head() (+3 more)

### Community 760 - "include/strata/core #760"
Cohesion: 0.07
Nodes (27): WeightRef, act_kind, bytes, code_bias, code_bits, codebook_iq4nl, codes_bytes, data (+19 more)

### Community 761 - "src/hy4flash/metal #761"
Cohesion: 0.07
Nodes (28): SpecStats, accepted, b_plain, backoffs, chk_bad, chk_rows, drafted, e_plain (+20 more)

### Community 762 - "src/kernels/cuda #762"
Cohesion: 0.07
Nodes (28): I8mSmem, bytes, GW, H, LDB, LDM, LDS, LDW (+20 more)

### Community 763 - "src/kernels/hip #763"
Cohesion: 0.08
Nodes (25): hip_k_scale_min(), HipSplit<12>, __forceinline__, has_grid, ipb, qk, step, W (+17 more)

### Community 764 - "src/kernels/qsa_pattn_parity.cpp #764"
Cohesion: 0.09
Nodes (20): ck(), dalloc(), f16_scale_q8(), Harness, attn_new, attn_ref, ids, max_cap (+12 more)

### Community 765 - "third_party/strata-llama/ggml #765"
Cohesion: 0.07
Nodes (27): nvfp4_w4a8(), mmq_args, dst, expert_bounds, ids_dst, nchannels_x, nchannels_y, ncols_dst (+19 more)

### Community 766 - "src/poly/split_elastic_test.cpp #766"
Cohesion: 0.15
Nodes (13): GgufBuilder, kTypeF32, kTypeQ8_0, Kv, key, type, val, Tensor (+5 more)

### Community 767 - "src/prefill/moe_f16_kq.cu #767"
Cohesion: 0.15
Nodes (16): down_epilogue(), gu_epilogue(), mma_tiles(), pick_bn(), v16h, v8f, wmma_f16(), work_item() (+8 more)

### Community 768 - "tests/cuda/prefill_expert_paths_bench.cpp #768"
Cohesion: 0.10
Nodes (24): dequant(), Geo, bytes, d_row, down_off, gu_row, tail_off, up_off (+16 more)

### Community 769 - "tests/cuda/prefill_expert_paths_bench.cpp #769"
Cohesion: 0.07
Nodes (28): Opts, all, dense, dense_type, experts, grouped, i8, i8_tms (+20 more)

### Community 770 - "third_party/strata-llama/ggml #770"
Cohesion: 0.09
Nodes (20): BLOC_POS(), BLOCK_SIZE(), tinyBLAS, A, B, C, k, lda (+12 more)

### Community 771 - "third_party/strata-llama/ggml #771"
Cohesion: 0.15
Nodes (23): kernel_arange_f32(), kernel_argmax_f32(), kernel_count_equal(), kernel_count_equal_t, kernel_diag_f32(), kernel_dsv4_hc_comb_f32(), kernel_dsv4_hc_post_f32(), kernel_dsv4_hc_post_nocomb_f32() (+15 more)

### Community 772 - "third_party/strata-llama/ggml #772"
Cohesion: 0.11
Nodes (9): _abort(), dev_mgr, DEFAULT_DEVICE_ID, _devs, m_mutex, _thread2dev_map, get_device_type_name(), get_tid() (+1 more)

### Community 773 - "third_party/strata-llama/include #773"
Cohesion: 0.08
Nodes (16): llama_adapter_lora_deleter, llama_adapter_lora_ptr, llama_context_deleter, llama_context_ptr, llama_model_deleter, llama_model_ptr, llama_sampler_deleter, llama_sampler_ptr (+8 more)

### Community 774 - "third_party/strata-llama/src #774"
Cohesion: 0.07
Nodes (26): llama_ubatch, b_equal_seqs, data, data_t, embd, n_seq_id, output, pos (+18 more)

### Community 775 - "third_party/strata-llama/src #775"
Cohesion: 0.08
Nodes (14): llama_model_granite_switch::build_arch_graph(), llama_model_granite_switch::graph::build_switched_lora_mm(), llm_graph_input_switch, router_ksig, router_q, router_vval, sub_tokens, llama_model_granite_switch (+6 more)

### Community 776 - "third_party/strata-llama/vendor #776"
Cohesion: 0.17
Nodes (22): XXH128_hash_t
XXH128_mix32B(), XXH128_hash_t
XXH3_128bits_internal(), XXH128_hash_t
XXH3_hashLong_128b_internal(), XXH128_hash_t
XXH3_hashLong_128b_withSecret(), XXH128_hash_t
XXH3_hashLong_128b_withSeed(), XXH3_avalanche(), XXH3_hashLong_128b_default(), XXH3_hashLong_64b_default() (+14 more)

### Community 777 - "sycl/include/dpct #777"
Cohesion: 0.08
Nodes (13): rng_generator, default_seed, _distr_bits, _distr_gaussian_double, _distr_gaussian_float, _distr_lognormal_double, _distr_lognormal_float, _distr_poisson (+5 more)

### Community 778 - "src/prefill/gemm_mxfp8.cuh #778"
Cohesion: 0.07
Nodes (21): State, algos, failed, logged, lt, own_ws, slab, slab_cap (+13 more)

### Community 779 - "include/strata/core #779"
Cohesion: 0.11
Nodes (12): PinnedRing, acquired_, dev_, kMinCap, kSlots, next_, Slot, cap (+4 more)

### Community 780 - "src/kernels/cpu #780"
Cohesion: 0.16
Nodes (17): cgroup_cpu_quota_at(), read_line(), split_path(), tightest_on_the_way(), v1_quota(), v2_quota(), expect(), main() (+9 more)

### Community 781 - "include/strata/poly #781"
Cohesion: 0.07
Nodes (26): MmvqIdsGuSitu, beta, gate_s, ids, lb, offset_g, offset_u, q8_out (+18 more)

### Community 782 - "include/strata/qwen35 #782"
Cohesion: 0.09
Nodes (26): hybrid_plan(), hybrid_plan_with(), HybridIn, allow_drop, budget2, fr, headroom, mtp_only (+18 more)

### Community 783 - "metal/src/poly #783"
Cohesion: 0.19
Nodes (25): dispatch(), block_values(), row_bytes, Mmq::fits(), Mmq::mul(), Mmq::q8_bytes(), mmvq_rows_indexed(), native_mmvq() (+17 more)

### Community 784 - "metal/src/poly #784"
Cohesion: 0.11
Nodes (23): map_planar_group(), PlanarQ8Args, count, kind, ni, no, outputs, p (+15 more)

### Community 785 - "src/image/vae #785"
Cohesion: 0.15
Nodes (15): Parser, err, i, st_read_all(), st_read_all_parallel(), st_read_header(), st_read_tensor(), StFile (+7 more)

### Community 786 - "src/kernels/b6_mmvq_bench.cpp #786"
Cohesion: 0.10
Nodes (21): bf16(), Buf, w, wbytes, xf, xq, y, call() (+13 more)

### Community 787 - "src/kernels/kv_window_parity.cpp #787"
Cohesion: 0.12
Nodes (18): append_window(), Arr, d, h, per_block, ck(), dalloc(), fail() (+10 more)

### Community 788 - "src/poly/conv_disk_writer.hpp #788"
Cohesion: 0.11
Nodes (15): conv_add_u64(), conv_mul_u64(), ConvDirLock, ConvFileInspect, binds, file_size, foreign_binds, head (+7 more)

### Community 789 - "src/prefill/moe_fused_iq.cu #789"
Cohesion: 0.12
Nodes (26): blocks(), ck(), d_covered(), d_covered_on(), experts_native(), f16_d(), f16_gu(), gfx12_iq2s_default() (+18 more)

### Community 790 - "src/prefill/moe_fused_iq.cu #790"
Cohesion: 0.09
Nodes (27): DevInfo, done, g11, g1103, g1151, g11_wmma, occ, occ_nt (+19 more)

### Community 791 - "src/split/src #791"
Cohesion: 0.15
Nodes (25): accumulator, col_major, fill_fragment(), fnx_f8, fnx_h16, fnx_h8, fnx_hab, fnx_lane() (+17 more)

### Community 792 - "src/split/src #792"
Cohesion: 0.15
Nodes (23): PeerFailure, copy, from, missing, ncard, timeout_ms, to, words (+15 more)

### Community 793 - "sycl/include/strata #793"
Cohesion: 0.10
Nodes (22): rope_scaling_invalid(), RopeKernelArgs, attn_factor, corr_high, corr_low, ext_factor, freq_scale, RopeScaling (+14 more)

### Community 794 - "sycl/src/prefill #794"
Cohesion: 0.07
Nodes (20): HipLtCachedAlgo, algo, supported, workspace_bytes, HipLtCallKey, beta_bits, k, ldy (+12 more)

### Community 796 - "third_party/strata-llama/ggml #796"
Cohesion: 0.09
Nodes (20): ggml_fp32_to_ue4m3(), best_index_int8(), best_index_mxfp4(), cpy_blck_f16_q4_0(), cpy_blck_f16_q4_1(), cpy_blck_f16_q5_0(), cpy_blck_f32_iq4_nl(), cpy_blck_f32_mxfp4() (+12 more)

### Community 797 - "third_party/strata-llama/tools #797"
Cohesion: 0.07
Nodes (27): clip_flow_net, block, ada_b, ada_w, down_b, down_w, norm_b, norm_w (+19 more)

### Community 798 - "third_party/strata-llama/vendor #798"
Cohesion: 0.12
Nodes (27): ma_audio_buffer, ma_audio_buffer_alloc_and_init(), ma_audio_buffer_at_end(), ma_audio_buffer_config, ma_audio_buffer_get_available_frames(), ma_audio_buffer_get_cursor_in_pcm_frames(), ma_audio_buffer_get_length_in_pcm_frames(), ma_audio_buffer_init() (+19 more)

### Community 799 - "src/core/dflash2.cpp #799"
Cohesion: 0.11
Nodes (11): Clock, Dflash2Drafter::find(), ms_since(), check(), count_bad(), feed(), ids_of(), main() (+3 more)

### Community 800 - "sycl/include/strata #800"
Cohesion: 0.15
Nodes (20): decode_tile(), decode_words(), down(), gu(), launch_down(), launch_gu(), load_qwords(), load_scales() (+12 more)

### Community 801 - "include/strata/ngram #801"
Cohesion: 0.07
Nodes (24): ReaderStats, bytes, cache_hits, dedup_rows, keepalive_reads, keepalive_us_max, late_injected, read_us (+16 more)

### Community 802 - "src/core/device.cu #802"
Cohesion: 0.13
Nodes (14): adapter_dedicated_usage(), arch_problem(), base_arch(), budget_adapter(), check(), compiled_for(), device_code_error(), device_count() (+6 more)

### Community 803 - "src/kernels/cpu #803"
Cohesion: 0.12
Nodes (18): Acts, dy, nb, nt, y, dot_rows(), gu_rows(), h2f() (+10 more)

### Community 804 - "src/poly/conversation_disk_store_test.cpp #804"
Cohesion: 0.30
Nodes (18): build_snapshot(), check(), concat(), count_files_with_suffix(), main(), make_temp_dir(), make_tokens(), remove_dir() (+10 more)

### Community 805 - "src/prefill/hipblaslt_tuning.hpp #805"
Cohesion: 0.12
Nodes (17): cmdline_has_cwsr_disabled(), gfx1103_hipblaslt_cwsr_safe(), hipblaslt_prelaunch_error(), parse_cwsr_enable_value(), main(), TuningRow, k, kernel_name (+9 more)

### Community 806 - "third_party/strata-ggml/ggml #806"
Cohesion: 0.16
Nodes (19): __avx_f32cx8_load(), __avx_f32cx8_store(), ggml_lookup_fp16_to_fp32(), __lasx_f32cx8_load(), __lasx_f32cx8_store(), __lsx_f16x4_load(), __lsx_f16x4_store(), __lzs_f16cx4_load() (+11 more)

### Community 807 - "third_party/strata-gguf-py/converter #807"
Cohesion: 0.11
Nodes (5): DbrxModel, Ernie4_5Model, Ernie4_5MoeModel, PaddleOCRModel, PaddleOCRVisionModel

### Community 808 - "sycl/include/dpct #808"
Cohesion: 0.10
Nodes (11): mem_mgr, alignment, allocation, alloc_ptr, buffer, extra_padding, m_map, m_mutex (+3 more)

### Community 809 - "sycl/include/dpct #809"
Cohesion: 0.16
Nodes (12): add_dependencies(), add_empty_node(), begin_recording(), command_graph_ptr, end_recording(), get_nodes(), get_root_nodes(), graph_mgr (+4 more)

### Community 810 - "sycl/include/dpct #810"
Cohesion: 0.12
Nodes (8): kernel_launcher, kernel_function_ptr_map, kernel_function_ptr_map_mutex, _local_mem_size, _nr, _que, wrapper_register<Ret (*)(Args...)>, func

### Community 811 - "include/strata/artifact #811"
Cohesion: 0.10
Nodes (18): Cursor, base_, size_, meta_is_int_type(), MetaType, ARRAY, F32, F64 (+10 more)

### Community 812 - "include/strata/core #812"
Cohesion: 0.08
Nodes (24): SessionGraphs, calls_total, captured, execs, ms_host, ms_to_ring, n, parts_dev (+16 more)

### Community 813 - "include/strata/core #813"
Cohesion: 0.09
Nodes (15): AdaptGate, active, dvals, has, hland, landed, last, peer_has (+7 more)

### Community 814 - "include/strata/kernels #814"
Cohesion: 0.13
Nodes (16): f16_from_f32(), f32_from_f16(), nearest_int_dev(), quantize_q8_0_block(), quantize_q8_0_scaled_block(), quantize_q8_K_block(), swilu_fast(), swilu_legacy() (+8 more)

### Community 815 - "include/strata/kernels #815"
Cohesion: 0.11
Nodes (21): hip_make_expert_layout(), hip_quant_row_bytes(), HipExpertLayout, bytes, d_row, d_type, down_off, gu_row (+13 more)

### Community 816 - "tests/tp/nccl_runtime_test.cpp #816"
Cohesion: 0.17
Nodes (12): main(), check(), collectives(), Device, data, equal(), exchange(), expert_exchange() (+4 more)

### Community 817 - "metal/src/poly #817"
Cohesion: 0.14
Nodes (21): Args, dim, eps, heads, keys, p, pad, rows (+13 more)

### Community 818 - "src/kernels/cpu #818"
Cohesion: 0.18
Nodes (18): bf16_rows_dot(), bf16_rows_dot_multi(), bytes_from_bits_32(), bytes_from_nibbles_32(), dot_rows(), get_scale_shuffle_k4(), h2f(), half_at() (+10 more)

### Community 819 - "src/kernels/cpu #819"
Cohesion: 0.13
Nodes (18): Acts, dy, nb, nt, y, codes64(), dot_rows(), gu_rows() (+10 more)

### Community 820 - "src/kernels/cpu #820"
Cohesion: 0.15
Nodes (21): Acts, a, ap, hp, hq, Case, blob, f (+13 more)

### Community 821 - "src/kernels/cuda #821"
Cohesion: 0.17
Nodes (23): dequant_bf16(), dequant_bf16_supported(), dequant_f16(), dequant_f16_ld(), dequant_f32(), dequant_kernel(), dequant_q8_0_kernel(), dequant_q8_0_packed_kernel() (+15 more)

### Community 822 - "src/kernels/cuda #822"
Cohesion: 0.08
Nodes (25): ggml_cuda_gdn_mma_args, beta, dst, eligible, g, H, H_k, k (+17 more)

### Community 823 - "src/ngram/ple_reader_test.cpp #823"
Cohesion: 0.21
Nodes (22): all_formats_round_trip(), bad_sizes_are_refused(), bf16_widening_is_exact(), check_coalescing(), check_rows(), expected_row(), FixtureTensor, bytes (+14 more)

### Community 824 - "src/poly/dflash2_poly.hpp #824"
Cohesion: 0.08
Nodes (23): Config, block_size, conv_group_size, conv_kernel_size, head_dim, hidden_size, intermediate_size, is_causal (+15 more)

### Community 825 - "src/poly/engine.hpp #825"
Cohesion: 0.08
Nodes (19): allow_planar_q8_tensor(), AsyncLoanReturn, copy_error, done, entries, events, landed, published (+11 more)

### Community 826 - "src/poly/inkling2.hpp #826"
Cohesion: 0.08
Nodes (25): DsLayer, a_base, a_proj, attn_norm, cap, dflare, down, f_base (+17 more)

### Community 827 - "src/prefill/gdn_tc.cuh #827"
Cohesion: 0.23
Nodes (23): st_dt_kernel(), st_load_c(), st_max_abs(), st_stage_k(), st_state_kernel(), st_store_c(), st_update_kernel(), gdn_tc_prep_kernel() (+15 more)

### Community 828 - "sycl/include/dpct #828"
Cohesion: 0.11
Nodes (18): binary_op, add, div, max, min, mul, neg, sub (+10 more)

### Community 829 - "sycl/include/dpct #829"
Cohesion: 0.14
Nodes (5): lrn_desc, _alpha, _beta, _k, _local_size

### Community 830 - "sycl/src/kernels #830"
Cohesion: 0.08
Nodes (24): Setup, blobs, cap, dst, h_blob, h_dst, h_start, h_tok (+16 more)

### Community 831 - "third_party/strata-llama/ggml #831"
Cohesion: 0.15
Nodes (10): tinyBLAS_PPC, A, B, C, ith, k, lda, ldb (+2 more)

### Community 832 - "third_party/strata-llama/ggml #832"
Cohesion: 0.14
Nodes (20): cpy_f_q_t, cpy_q_f_t, get_rows_f_t, get_rows_q_t, kernel_concat(), kernel_concat_q(), kernel_concat_q_t, kernel_concat_t (+12 more)

### Community 833 - "bench/micro/fusions_parity.cu #833"
Cohesion: 0.25
Nodes (19): bench_pair(), check_dual_gemv(), check_images(), check_pair(), check_swilu_quantize(), check_swilu_quantize_q8_K(), ck(), dalloc() (+11 more)

### Community 834 - "src/kernels/cuda #834"
Cohesion: 0.14
Nodes (17): native_expert_nib_variant_attr(), nib_group_p(), nib_gu_kernel(), nib_p_apply(), nib_pass_s(), nib_prmt(), nib_row_dot_p(), nib_row_dot_s() (+9 more)

### Community 835 - "include/strata/prefill #835"
Cohesion: 0.09
Nodes (22): gdn_probe_install(), GdnPath, kGdnAuto, kGdnChunked, kGdnCols, kGdnKeyHead, kGdnNone, kGdnPathCount (+14 more)

### Community 836 - "third_party/strata-llama/vendor #836"
Cohesion: 0.14
Nodes (18): ma_device_job_thread_config_init(), ma_device_job_thread_init(), ma_ffs_32(), ma_job_queue_config_init(), ma_job_queue_get_heap_layout(), ma_job_queue_get_heap_size(), ma_job_queue_init(), ma_job_queue_init_preallocated() (+10 more)

### Community 837 - "metal/poly_tests/basic_parity.cpp #837"
Cohesion: 0.30
Nodes (13): check_route_gate4_case(), ck(), cpu_route_consensus(), cpu_route_gate4(), cpu_route_rank_gated(), Dev, ptr, main() (+5 more)

### Community 838 - "metal/src/poly #838"
Cohesion: 0.08
Nodes (23): BasicArgs, count, eps, kind, n, p, rows, scale (+15 more)

### Community 839 - "sycl/src/kernels #839"
Cohesion: 0.18
Nodes (18): check_type(), decode_def(), main(), bench(), bsize(), check_layer(), dmalloc(), dq_row() (+10 more)

### Community 840 - "src/kernels/native_expert_bench.cpp #840"
Cohesion: 0.09
Nodes (21): main(), nb_free(), nb_ints(), nb_route(), nb_upload(), NbDev, dst, ng (+13 more)

### Community 841 - "src/poly/conversations_test.cpp #841"
Cohesion: 0.09
Nodes (14): Fake, a, at, b, ctx, h, load_rows_calls, save_rows_calls (+6 more)

### Community 842 - "src/poly/hc_fp8.hpp #842"
Cohesion: 0.16
Nodes (17): act_bytes(), act_num_groups(), act_row_stride(), act_scales(), act_scales_mut(), active_sm_count(), check_launch(), cs() (+9 more)

### Community 843 - "src/poly/prefill_q8_gemm.cu #843"
Cohesion: 0.08
Nodes (24): CpArgs, a_sc_ld, a_scale, act_codes, epi, k_blocks, k_cols, k_tiles (+16 more)

### Community 844 - "src/prefill/pf_cover_test.cu #844"
Cohesion: 0.13
Nodes (20): bf16_bits(), bf16_val(), check_out(), ck(), f16_bits(), f16_val(), main(), make() (+12 more)

### Community 845 - "sycl/include/dpct #845"
Cohesion: 0.12
Nodes (15): average, dot_product_acc_t, extend_binary(), extend_vbinary2(), extend_vbinary4(), extract_and_sign_or_zero_extend2(), extract_and_sign_or_zero_extend4(), extractAndExtend2() (+7 more)

### Community 846 - "sycl/include/private_mtp_demand.hpp #846"
Cohesion: 0.08
Nodes (24): State, a, actual, chains, continuations, dead, enabled, final (+16 more)

### Community 847 - "sycl/src/prefill #847"
Cohesion: 0.09
Nodes (15): PeTimer, dev, ev, ms, on, ph, used, PfTimer (+7 more)

### Community 848 - "tests/cuda/prefill_expert_paths_bench.cpp #848"
Cohesion: 0.09
Nodes (18): Dev, n, p, Fp16Path, dqd0, dqd1, dqgu0, dqgu1 (+10 more)

### Community 849 - "third_party/strata-llama/ggml #849"
Cohesion: 0.08
Nodes (24): ggml_unary_op, GGML_UNARY_OP_ABS, GGML_UNARY_OP_CEIL, GGML_UNARY_OP_COUNT, GGML_UNARY_OP_ELU, GGML_UNARY_OP_EXP, GGML_UNARY_OP_EXPM1, GGML_UNARY_OP_FLOOR (+16 more)

### Community 850 - "third_party/strata-llama/src #850"
Cohesion: 0.13
Nodes (9): hy_v4_elem_offset(), hy_v4_hc_reduce(), hy_v4_view_1d(), hy_v4_view_2d(), llama_model_hy_v4::build_arch_graph(), llama_model_hy_v4::graph::build_hc_head(), llama_model_hy_v4::graph::build_hc_pre(), llama_model_hy_v4 (+1 more)

### Community 851 - "sycl/include/dpct #851"
Cohesion: 0.12
Nodes (14): is_dev_ptr(), dpct_free(), pointer_attributes, device_id, device_pointer, host_pointer, memory_type, type (+6 more)

### Community 852 - "include/strata/core #852"
Cohesion: 0.13
Nodes (9): HostGraphLaunch, error_, finished_, release_waits_, stream_, worker_, check(), gpu() (+1 more)

### Community 853 - "include/strata/kernels #853"
Cohesion: 0.12
Nodes (18): rope_scaling_invalid(), RopeScaling, attn_factor, beta_fast, beta_slow, ext_factor, factor, freq_base (+10 more)

### Community 854 - "metal/poly_tests/inkling_parity.cpp #854"
Cohesion: 0.24
Nodes (21): attention(), attention_scoped_gate(), clip_ref(), conv_mixes(), conv_ref(), convolutions(), defer_add(), dflash2_metal() (+13 more)

### Community 855 - "metal/src/poly #855"
Cohesion: 0.09
Nodes (17): lut_iq2_xs, Storage, grid_hi, grid_lo, signs, lut_iq2_xxs, Storage, grid_hi (+9 more)

### Community 856 - "src/hy4flash/run #856"
Cohesion: 0.13
Nodes (8): RemoteExperts, channel_, inputs_, Op, run, start, stop, stream_

### Community 857 - "src/hy4flash/sycl #857"
Cohesion: 0.11
Nodes (12): VisionCtx, d_map, d_rows, d_tab, image_token, map_cap, mask, n_rows (+4 more)

### Community 858 - "src/kernels/hip #858"
Cohesion: 0.15
Nodes (17): bench_ms(), bf16_bits_to_f32(), compute_err(), ErrStats, max_abs, rel_l2, f16_bits_to_f32(), f32_to_bf16_bits() (+9 more)

### Community 859 - "src/kernels/mmvq_multi_parity.cpp #859"
Cohesion: 0.09
Nodes (20): Case, block_bytes, block_elems, n_in, n_out, name, scale_at, type (+12 more)

### Community 860 - "src/kernels/ple_parity.cpp #860"
Cohesion: 0.09
Nodes (23): PleCapture, conv_out, dil, emb, eps, gate, gated, hc (+15 more)

### Community 861 - "src/kernels/qsa_slots_parity.cpp #861"
Cohesion: 0.15
Nodes (18): check(), ck(), down(), free_slot(), main(), make_slot(), Result, kFail (+10 more)

### Community 862 - "src/poly/conversations_test.cpp #862"
Cohesion: 0.09
Nodes (15): auto_shared_prefix_cow_disk_seam(), CowFake, cow_capture_calls, cow_enabled, cow_mount_calls, cow_mount_fail_calls, cow_release_calls, CowSnap (+7 more)

### Community 863 - "src/poly/dflash2_poly_test.cu #863"
Cohesion: 0.09
Nodes (22): CpuRef, B, embed, eps, grp, HD, head, I (+14 more)

### Community 864 - "src/poly/moe_mxfp8.hpp #864"
Cohesion: 0.09
Nodes (20): alloc_matrix_bytes(), DecodeArgs, act, act_rows, clamp_limit, dst, gelu, ids (+12 more)

### Community 865 - "src/poly/multi_seg_batch_test.cu #865"
Cohesion: 0.11
Nodes (16): DevBuf, count, ptr, SlotPools, idx_pool, idx_raw_ring, k_f16, k_nv4 (+8 more)

### Community 866 - "src/poly/prefill_q8_gemm.cu #866"
Cohesion: 0.13
Nodes (22): float4_at(), pick_q8p_mat(), Q81Block, ds, qs, q8p_multi_gemv_kernel(), q8p_multi_tc_kernel(), q8p_swiglu_q8_1_tc_kernel() (+14 more)

### Community 867 - "src/qwen35/q36_engine.cu #867"
Cohesion: 0.09
Nodes (21): Model, eh_proj, embd, embd_row, embd_type, eps, file, g (+13 more)

### Community 868 - "src/split/src #868"
Cohesion: 0.09
Nodes (23): Pinned, bi, bv, commit_jobs, ctl, err, mtp_ctl, mtp_emb (+15 more)

### Community 869 - "sycl/src/kernels #869"
Cohesion: 0.09
Nodes (20): Case, block_bytes, block_elems, n_in, n_out, name, scale_at, type (+12 more)

### Community 870 - "sycl/src/kernels #870"
Cohesion: 0.09
Nodes (23): PleCapture, conv_out, dil, emb, eps, gate, gated, hc (+15 more)

### Community 871 - "sycl/src/ngram #871"
Cohesion: 0.10
Nodes (18): Job, issued_us, keepalive, length, offset, ticket, uses, RowCache (+10 more)

### Community 872 - "third_party/strata-llama/ggml #872"
Cohesion: 0.13
Nodes (21): fa_vec_baseline_cfg(), fa_vec_baseline_ne(), fa_vec_cfg_t, NE, Q, fa_vec_entry_t, cfg, key (+13 more)

### Community 873 - "third_party/strata-llama/ggml #873"
Cohesion: 0.11
Nodes (12): dim3, x, y, z, kernel_launcher, kernel_function_ptr_map, kernel_function_ptr_map_mutex, _local_mem_size (+4 more)

### Community 874 - "third_party/strata-llama/tools #874"
Cohesion: 0.09
Nodes (23): mobilenetv5_block, attn_k_dw_w, attn_k_norm_w, attn_k_w, attn_norm_w, attn_o_w, attn_q_w, attn_v_dw_w (+15 more)

### Community 875 - "bench/gfx906_qsa_query_swizzle_probe.cpp #875"
Cohesion: 0.16
Nodes (13): ck(), Device, p, env(), fail(), hash_bytes(), hash_vector(), main() (+5 more)

### Community 876 - "src/poly/cpu_experts_sme.cpp #876"
Cohesion: 0.10
Nodes (15): MatMulKey, k, m, n, MatMulKeyHash, impl_, a_f16, a_f32 (+7 more)

### Community 877 - "metal/src/poly #877"
Cohesion: 0.14
Nodes (14): attend_int8(), attend_int8_mixed(), conv4_block_silu(), coreset_mask(), dequant_int8_to_f16(), fattn_q8(), fdec_q8(), gdn_block() (+6 more)

### Community 878 - "include/strata/kernels #878"
Cohesion: 0.11
Nodes (21): CpuTopology, cpu_quota, e_cores, host_core, host_package, host_sibling, is_hybrid, layout_known (+13 more)

### Community 879 - "include/strata/program #879"
Cohesion: 0.14
Nodes (19): card_usable(), dflash2_need_bytes(), draft_layer_need_bytes(), draft_layer_short(), Model, dense_mib, drafter_mib, head_mib (+11 more)

### Community 880 - "include/strata/spec #880"
Cohesion: 0.12
Nodes (18): choose_window(), cost_window_applies(), mtp_q_applies(), WindowRuleIn, cap, chain_rows, df2_active, dprob (+10 more)

### Community 881 - "metal/src/engine #881"
Cohesion: 0.09
Nodes (21): SeqSet, dead, gh0, gh1, gst, hp, kq, ksc (+13 more)

### Community 882 - "src/kernels/cpu #882"
Cohesion: 0.19
Nodes (18): pairs8(), rows4(), rows_t(), rows_tqp_fast_t(), rows_tqp_t(), tq_rows_avx2_tqp(), tqp_fast_on(), comp_state4() (+10 more)

### Community 883 - "src/kernels/cuda #883"
Cohesion: 0.13
Nodes (21): i8_launch(), i8_launch_tm(), i8_launch_tm_g(), i8_note_launch(), I8Args, bisect, ent_dst, ent_tok (+13 more)

### Community 884 - "src/kernels/cuda #884"
Cohesion: 0.20
Nodes (21): beta_sigmoid(), check_launch(), conv_silu(), count_and_stream(), disjoint(), gate_softplus(), l2_norm(), native_gdn_beta_gate() (+13 more)

### Community 885 - "src/poly/split_plan.hpp #885"
Cohesion: 0.18
Nodes (18): loop_split(), split_card_ms(), split_ms(), SplitCard, gbs, room, SplitLayer, dense (+10 more)

### Community 886 - "src/prefill/gdn_harness.cu #886"
Cohesion: 0.09
Nodes (22): Args, any_sms, bench, chunk, cuts, fallback_incumbent, fx, gsb (+14 more)

### Community 887 - "src/program/generate.cpp #887"
Cohesion: 0.09
Nodes (22): PW, com, finished, fl, fr, go, launched, lk (+14 more)

### Community 888 - "src/split/src #888"
Cohesion: 0.09
Nodes (22): GgmlType, T_BF16, T_F16, T_F32, T_IQ2_S, T_IQ3_S, T_IQ3_XXS, T_IQ4_NL (+14 more)

### Community 889 - "sycl/include/dpct #889"
Cohesion: 0.12
Nodes (16): matrix_layout_t, attribute, batch_count, cols, ld, order, rows, strided_batch_offset (+8 more)

### Community 890 - "sycl/src/prefill #890"
Cohesion: 0.10
Nodes (21): Batch, experts, kind, variant, BatchKind, Dense, Int8, Packed (+13 more)

### Community 891 - "sycl/src/prefill #891"
Cohesion: 0.09
Nodes (22): PfPhase, kPfCombine, kPfCount, kPfDequant, kPfGather, kPfGdn, kPfGdnConv, kPfGdnOut (+14 more)

### Community 893 - "tests/core/native_dense_ple_key_test.cpp #893"
Cohesion: 0.10
Nodes (14): arch_keys(), check(), load(), Loaded, arena, dense, err, ok (+6 more)

### Community 894 - "tests/cuda/prefill_expert_paths_bench.cpp #894"
Cohesion: 0.11
Nodes (21): arg_after(), defenv(), load_real(), main(), nospace(), PackRow, blob, d (+13 more)

### Community 895 - "third_party/strata-gguf-py/converter #895"
Cohesion: 0.12
Nodes (4): HunYuanModel, HunYuanMoEModel, HunyuanVLTextModel, HunyuanVLVisionModel

### Community 896 - "third_party/strata-llama/ggml #896"
Cohesion: 0.09
Nodes (22): ggml_metal_device_id, GGML_METAL_DEVICE_A18_PRO, GGML_METAL_DEVICE_GENERIC, GGML_METAL_DEVICE_M1, GGML_METAL_DEVICE_M1_MAX, GGML_METAL_DEVICE_M1_PRO, GGML_METAL_DEVICE_M1_ULTRA, GGML_METAL_DEVICE_M2 (+14 more)

### Community 897 - "third_party/strata-llama/ggml #897"
Cohesion: 0.11
Nodes (13): buffer_t, byte_t, mem_mgr, alignment, allocation, alloc_ptr, buffer, extra_padding (+5 more)

### Community 898 - "third_party/zstd-dec/decompress #898"
Cohesion: 0.18
Nodes (14): HUF_CElt, HUF_CTableHeader, HUF_flags_e, HUF_repeat, ZSTD_copyDDictParameters(), ZSTD_createDDict(), ZSTD_createDDict_advanced(), ZSTD_createDDict_byReference() (+6 more)

### Community 899 - "sycl/src/prefill #899"
Cohesion: 0.19
Nodes (11): down(), gate(), gate_dispatch(), Half8, multiply(), values8(), weights(), project() (+3 more)

### Community 900 - "src/poly/stage_copy_test.cpp #900"
Cohesion: 0.14
Nodes (11): aligned(), check(), check_offsets(), check_protected_ends(), counted_stream_store(), GuardedBuffer, mapping_, page_ (+3 more)

### Community 901 - "third_party/strata-llama/ggml #901"
Cohesion: 0.10
Nodes (19): ggml_cuda_device_info, cuda_device_info, cc, integrated, nsm, physical_device, physical_share_count, smpb (+11 more)

### Community 902 - "include/strata/core #902"
Cohesion: 0.10
Nodes (13): Lineage, chunks, hist, LogChunk, d, ok, q, SharedHead (+5 more)

### Community 903 - "include/strata/core #903"
Cohesion: 0.10
Nodes (21): IoCounters, cached_bytes, crit_n, crit_us, pf_budget_bytes, pf_bytes, pf_demand, pf_dropped (+13 more)

### Community 904 - "include/strata/core #904"
Cohesion: 0.10
Nodes (19): ExpertProjSpan, bytes, dst_off, file_idx, file_off, StreamExpertReq, dst, gen (+11 more)

### Community 905 - "include/strata/core #905"
Cohesion: 0.14
Nodes (9): IdlePreloader, active_flag_, cv_, last_active_ns_, mu_, step_fn_, stopping_, threshold_ns_ (+1 more)

### Community 906 - "tests/program/split_part_price_test.cpp #906"
Cohesion: 0.17
Nodes (16): split_lend_slots(), split_part_figure(), Card, name, per_token, slots, carved(), FakeOnDevice (+8 more)

### Community 907 - "metal/src/engine #907"
Cohesion: 0.12
Nodes (17): CombArgs, h_stride, hc, n, n_tok, mtp_combine(), mtp_rms(), mtp_rms_b() (+9 more)

### Community 908 - "metal/src/gguf_lite.h #908"
Cohesion: 0.12
Nodes (14): File, file_bytes, map, map_bytes, meta_num, meta_str, path, tensors (+6 more)

### Community 909 - "metal/src/poly #909"
Cohesion: 0.10
Nodes (20): GuSituArgs, beta, count, every, lb, n_ff, ni, offset_g (+12 more)

### Community 910 - "src/core/weights.cpp #910"
Cohesion: 0.10
Nodes (21): IndexRow, act_kind, code_bias, code_bits, codebook, codes_bytes, dst_bytes, dst_off (+13 more)

### Community 911 - "src/hy4flash/metal #911"
Cohesion: 0.10
Nodes (20): ServeOpts, chunk, conv_mib, conv_slots, draft, engram, image_max_pixels, index_topk (+12 more)

### Community 912 - "src/hy4flash/sycl #912"
Cohesion: 0.10
Nodes (18): GraphKey, dfly_cap, engram_on, is_tree, sp_S, sp_TK, sp_tps, swa_S (+10 more)

### Community 913 - "src/kernels/cuda #913"
Cohesion: 0.20
Nodes (18): ab_body(), conv_body(), gemv_q80_body(), grab(), items_done(), mk_exit(), mk_gdn_kernel(), one0() (+10 more)

### Community 914 - "src/poly/defer_test.cu #914"
Cohesion: 0.10
Nodes (19): DeferRig, bell, def_acc, done, h_ids, h_w, hx_def, hx_legacy (+11 more)

### Community 915 - "src/poly/guesses_test.cpp #915"
Cohesion: 0.10
Nodes (16): Machine, ask, one, slow, slow_ask, step, Play, g (+8 more)

### Community 916 - "src/poly/qwen4_loop.hpp #916"
Cohesion: 0.11
Nodes (20): Qwen4LoopHostWeights, cfg, entry_a_bf16, entry_b_bf16, entry_norm_a, entry_norm_s, mixers, MixerShared (+12 more)

### Community 917 - "src/poly/shared_prefix_writer.hpp #917"
Cohesion: 0.10
Nodes (21): SharedPrefixPayload, body_bytes, copied_rows, head, marks, MarkSlice, pin, pos (+13 more)

### Community 918 - "src/prefill/gdn_rec_parity.cu #918"
Cohesion: 0.21
Nodes (20): check_bits(), check_chunked(), check_tc(), check_tc_stress(), check_variant(), ck(), dalloc(), diff_words() (+12 more)

### Community 919 - "src/qwen35/q36_kernels.cuh #919"
Cohesion: 0.20
Nodes (18): fdiv_fm(), fexp_fm(), frcp_fm(), k_add_rms_q(), k_moe_out_small(), k_q8_rows(), k_route_group(), k_sh_gu() (+10 more)

### Community 920 - "src/split/src #920"
Cohesion: 0.15
Nodes (15): pf_ring_plan(), pf_ring_plan_direct(), pf_ring_steps(), PfRingOp, fin, hop, k, part (+7 more)

### Community 921 - "sycl/include/dpct #921"
Cohesion: 0.11
Nodes (11): __custom_range_binhash, __boundaries, __evenly_divided_binhash_impl<T, /* is_floating_point= */ false>, __minimum, __num_bins, __range_size, __evenly_divided_binhash_impl<T, /* is_floating_point = */ true>, __maximum (+3 more)

### Community 922 - "tests/core/gguf_geometry_test.cpp #922"
Cohesion: 0.17
Nodes (15): check(), has(), main(), ratios(), real_model(), Result, g, guard (+7 more)

### Community 923 - "tests/core/native_dense_price_test.cpp #923"
Cohesion: 0.17
Nodes (15): arch_keys(), check(), is_hc_row(), main(), names(), run(), Stage, err (+7 more)

### Community 924 - "tests/gdn/gdn_fixture.hpp #924"
Cohesion: 0.11
Nodes (20): Fixture, ab, conv_w, dt, gamma, hist, qkv, spec (+12 more)

### Community 925 - "third_party/strata-llama/ggml #925"
Cohesion: 0.11
Nodes (9): device_memory, _device_ptr, _host_ptr, _range, _reference, _size, dpct_free(), get_default_queue() (+1 more)

### Community 926 - "third_party/strata-llama/ggml #926"
Cohesion: 0.26
Nodes (18): ggml_sycl_op_rope_impl(), ggml_sycl_rope(), ggml_sycl_rope_back(), ggml_sycl_rope_fused(), mrope_sections, v, rope_corr_dims, v (+10 more)

### Community 927 - "third_party/strata-llama/src #927"
Cohesion: 0.10
Nodes (21): llama_layer_posnet, attn_k, attn_k_b, attn_norm, attn_norm_b, attn_o, attn_o_b, attn_q (+13 more)

### Community 928 - "src/program/generate.cpp #928"
Cohesion: 0.10
Nodes (18): Drive, calls, cpu_ms, d, l3_arena, l3_routers, l3_src, l3_top (+10 more)

### Community 929 - "include/strata/core #929"
Cohesion: 0.11
Nodes (14): PcieModel, a, B, c, d, explore, g, g0 (+6 more)

### Community 930 - "include/strata/kernels #930"
Cohesion: 0.11
Nodes (18): qsa_batch_problem(), QsaBatchArgs, epsilon, has_stream, idx_block, idx_dim, max_cells, n (+10 more)

### Community 931 - "include/strata/kernels #931"
Cohesion: 0.10
Nodes (20): Stat, kChkIdEntries, kChkIdQueries, kChkKept, kChkKeptOut, kChkQueries, kChkRatioMax, kChkRescored (+12 more)

### Community 932 - "include/strata/prefill #932"
Cohesion: 0.13
Nodes (12): scan_tail(), ScanCase, auto_chunk, equal_cut, fused_at_chunk, one_gpu, small_path, tail_loan (+4 more)

### Community 933 - "include/strata/prefill #933"
Cohesion: 0.11
Nodes (14): Batch, blob, e0, e1, NativeGeom, d_row, d_type, down_off (+6 more)

### Community 934 - "include/strata/program #934"
Cohesion: 0.23
Nodes (18): below_floors(), fastest(), floors_exceed_minimum(), has_tiny_stage(), later_stage_empty(), link_miss_scale(), link_scale_min_resolve(), min_spare() (+10 more)

### Community 935 - "metal/src/engine #935"
Cohesion: 0.28
Nodes (16): lib_coop_probe(), lib_core(), lib_dflash2(), lib_gdn(), lib_mtp(), lib_mtp_chain(), lib_ple(), lib_prompt() (+8 more)

### Community 936 - "metal/src/poly #936"
Cohesion: 0.21
Nodes (16): PleMtpArgs, f, n, p, u64, q4_df2_eval_accept(), q4_mtp_pick(), ple_compute_row() (+8 more)

### Community 937 - "src/kernels/cpu #937"
Cohesion: 0.22
Nodes (16): Acts, p, q, bandwidth(), check_gu(), check_rows(), expert_e2e(), Kern (+8 more)

### Community 938 - "src/kernels/cuda #938"
Cohesion: 0.18
Nodes (18): device_ok(), eval_nvfp4_chunk256_tc_smem(), fp4_nib4_to_s8x4(), ld32_u(), ld_f32_u(), mma_s8_m16n8k16(), nvfp4_decode_sm120_available(), nvfp4_decode_sm120_grouped() (+10 more)

### Community 939 - "src/kernels/hip #939"
Cohesion: 0.10
Nodes (19): HipSplit<23>, __forceinline__, has_grid, ipb, qk, step, W, dl (+11 more)

### Community 940 - "src/poly/conv_disk_writer.hpp #940"
Cohesion: 0.11
Nodes (15): EnqueueResult, dedup_inflight, dedup_saved, disabled, invalid, queue_full, queued, stopping (+7 more)

### Community 941 - "src/poly/moe_mxfp8.hpp #941"
Cohesion: 0.10
Nodes (20): PrefillArgs, act, act_rows, base, blk_off, blobs, blocks, bounds (+12 more)

### Community 942 - "src/poly/prefill_q8_gemm.cu #942"
Cohesion: 0.15
Nodes (19): act_bytes(), act_scale_ld(), act_scales(), cp_smem_bytes(), Epilogue, Add, Store, StoreBF16 (+11 more)

### Community 943 - "src/poly/prefill_q8_gemm.hpp #943"
Cohesion: 0.10
Nodes (18): Q80Segment, blocks, dst, ld_dst, out_scale, rows, Segment, dst (+10 more)

### Community 944 - "src/poly/prefill_q8_gemm.cu #944"
Cohesion: 0.10
Nodes (20): TmaArgs, a_sc_ld, a_scale, epi, k_blocks, k_tiles, nseg, ntok (+12 more)

### Community 945 - "src/prefill/gdn_harness.cu #945"
Cohesion: 0.10
Nodes (20): Dev, ab, beta, chunk_max, conv_w, dt, flush, flush_bytes (+12 more)

### Community 946 - "src/split/src #946"
Cohesion: 0.10
Nodes (20): ExpertCache, arena_full, arena_pool, dn_off, ep_dn, ep_gu, hand, host_dn (+12 more)

### Community 947 - "src/split/src #947"
Cohesion: 0.10
Nodes (19): Engine::PfRing, ag, dag, din, direct, dma, dma_check, fence_ev (+11 more)

### Community 948 - "src/split/src #948"
Cohesion: 0.17
Nodes (12): cuerr(), Dev, n, p, h16(), selftest_card(), t1_case(), test_dense() (+4 more)

### Community 949 - "sycl/include/dpct #949"
Cohesion: 0.14
Nodes (19): copy_if(), equal_range(), make_wrapped_policy(), merge(), partition(), partition_copy(), partition_flagged(), partition_if() (+11 more)

### Community 950 - "sycl/include/dpct #950"
Cohesion: 0.14
Nodes (16): exclusive_scan(), __exclusive_scan_over_group(), __group_broadcast(), __in_native_op_list, value, inclusive_scan(), __inclusive_scan_over_group(), __is_any (+8 more)

### Community 951 - "third_party/stb/stb_image.h #951"
Cohesion: 0.26
Nodes (17): stbi__bit_reverse(), stbi__bitreverse16(), stbi__clamp(), stbi__compute_huffman_codes(), stbi__fill_bits(), stbi__idct_block(), stbi__parse_huffman_block(), stbi__parse_uncompressed_block() (+9 more)

### Community 952 - "third_party/strata-gguf-py/converter #952"
Cohesion: 0.15
Nodes (3): BailingMoeModel, BailingMoeV2Model, SarvamMoEModel

### Community 954 - "third_party/strata-llama/ggml #954"
Cohesion: 0.10
Nodes (20): ggml_metal_device_props, desc, device, device_id, device_phys, device_virt, gpu_family, has_bfloat (+12 more)

### Community 955 - "third_party/strata-llama/ggml #955"
Cohesion: 0.17
Nodes (15): gemm(), gemm_batch(), gemm_batch_impl(), gemm_impl(), get_memory(), get_type_combination_id(), get_value(), matrix_info_t (+7 more)

### Community 956 - "third_party/strata-llama/tools #956"
Cohesion: 0.10
Nodes (19): clip_encode_params, code0, codes, feats, gen_process, imgs, n_threads, out_audio (+11 more)

### Community 957 - "sycl/src/poly #957"
Cohesion: 0.11
Nodes (13): EventImpl, ev, graph, host_time, recorded, GraphExecImpl, x, GraphImpl (+5 more)

### Community 958 - "third_party/zstd-dec/common #958"
Cohesion: 0.16
Nodes (11): FSE_getErrorName(), HUF_getErrorName(), ERR_enum, ERR_getErrorCode(), ERR_getErrorName(), ERR_getErrorString(), _force_has_format_string(), ZSTD_getErrorCode() (+3 more)

### Community 959 - "src/prefill/gdn_harness.cu #959"
Cohesion: 0.18
Nodes (14): ck(), dalloc(), dupload(), join(), json_line(), main(), median(), parse_list() (+6 more)

### Community 960 - "third_party/strata-llama/ggml #960"
Cohesion: 0.22
Nodes (8): add(), gemm4xN(), gemmMx4(), llamafile_sgemm(), mma_instr, mul(), sub(), unhalf()

### Community 961 - "include/strata/kernels #961"
Cohesion: 0.11
Nodes (17): DepExpert, gu_left, quant, DiagW, busy, tasks, wake, NodeSync (+9 more)

### Community 962 - "src/kernels/cpu #962"
Cohesion: 0.22
Nodes (15): tq_block_bytes(), tq_pair_layout(), tq_kbits(), check_predicates(), check_type(), fail(), main(), old_kbits() (+7 more)

### Community 963 - "include/strata/platform #963"
Cohesion: 0.18
Nodes (14): strata_ballot32(), strata_byte_perm(), strata_dp4a(), strata_fadd_rn(), strata_fmul_rn(), strata_fsub_rn(), strata_i8x4, strata_nanosleep() (+6 more)

### Community 964 - "include/strata/prefill #964"
Cohesion: 0.11
Nodes (19): Chunk, j, pad, row0, rows, Layer, chunks, d_type (+11 more)

### Community 965 - "include/strata/program #965"
Cohesion: 0.12
Nodes (10): AdaptiveCopyRange, bi, hi, lo, main(), Round, copied, marked (+2 more)

### Community 966 - "include/strata/program #966"
Cohesion: 0.16
Nodes (16): df2_after_mib(), df2_search_mib(), Inputs, base_reserve_mib, df2_bind_mib, drafter, drafter_mib, later (+8 more)

### Community 967 - "include/strata/tp #967"
Cohesion: 0.20
Nodes (6): Packet, bytes_, PacketReader, bytes_, write(), main()

### Community 968 - "metal/include/strata #968"
Cohesion: 0.12
Nodes (17): Access, R, RW, W, Resources, complete, count, indirect_readonly (+9 more)

### Community 969 - "metal/kernels/qsa.metal #969"
Cohesion: 0.20
Nodes (15): norm_rope(), okey(), put_x16(), qsa_attn(), qsa_merge(), qsa_prep(), qsa_score(), qsa_topk() (+7 more)

### Community 970 - "metal/src/poly #970"
Cohesion: 0.11
Nodes (19): RouteArgs, bias, bias_from_rank, escale, experts, gate, ids, in_scale (+11 more)

### Community 971 - "metal/src/poly #971"
Cohesion: 0.19
Nodes (17): fast_grid_x(), is_apple10(), k1_config(), metal_dedup_max_count(), metal_iq3s_k1_enabled(), metal_m5_decode_enabled(), metal_q568_k1_mode(), mma256_nt() (+9 more)

### Community 972 - "metal/src/poly #972"
Cohesion: 0.11
Nodes (7): decode_signed_grid8(), grp_split_iq2_s, grp_split_iq2_s_c, grp_split_iq2_xs_c, grp_split_iq2_xxs_c, grp_split_iq3_s_c, grp_split_iq3_xxs_c

### Community 973 - "src/core/conversation_segment_pool_test.cpp #973"
Cohesion: 0.11
Nodes (13): aligned_2m(), aligned_free(), FakeOs, commits, mem, populated_bytes, populates, refuse_commit (+5 more)

### Community 974 - "src/core/conversation_state.cpp #974"
Cohesion: 0.11
Nodes (15): CkptAsync, cap, dev, dst, host, mu, pending, stage (+7 more)

### Community 975 - "src/kernels/cuda #975"
Cohesion: 0.11
Nodes (17): i8h_cvt4(), i8h_mma(), I8HSmem, bytes, GW, o_a, o_d, o_r (+9 more)

### Community 976 - "tests/gdn/gdn_fixture.hpp #976"
Cohesion: 0.14
Nodes (16): half_to_float(), Cmp, nonfinite, s_nmax, s_rl2, y_nmax, y_rl2, vs_incumbent() (+8 more)

### Community 977 - "src/kernels/qsa_scores_gfx1100_parity.cpp #977"
Cohesion: 0.14
Nodes (14): Buffer, bytes, p, Case, bound, capacity, context, mode (+6 more)

### Community 978 - "src/poly/conversation_disk_store.hpp #978"
Cohesion: 0.11
Nodes (19): DiskConversationStore::stats(), DiskStoreStats, block_files, blocks_deduped, blocks_written, bytes, dropped, evicted (+11 more)

### Community 979 - "src/poly/engine.hpp #979"
Cohesion: 0.11
Nodes (19): Stats, ahead_sent, ahead_used, batch_cached, batch_staged, cpu_experts, cpu_ms, deferred_experts (+11 more)

### Community 980 - "src/poly/iq_slot_lanes_test.cu #980"
Cohesion: 0.25
Nodes (14): bench(), ck(), down(), Fmt, name, type, fnv(), main() (+6 more)

### Community 981 - "src/poly/logits_dump.cpp #981"
Cohesion: 0.30
Nodes (15): create(), finish(), ids(), ids_arg(), ids_in_bin(), ids_in_file(), likeliest(), main() (+7 more)

### Community 982 - "src/poly/moe_grouped_test.cu #982"
Cohesion: 0.24
Nodes (13): check_compare(), ck(), download(), FormatCase, d_type, gu_type, name, is_iq_exact_type() (+5 more)

### Community 983 - "src/split/src #983"
Cohesion: 0.21
Nodes (15): choose_rows(), explore_rows(), plan_rate(), plan_rows(), RowCost, knee, RowOffer, avail (+7 more)

### Community 984 - "sycl/src/prefill #984"
Cohesion: 0.11
Nodes (16): Alloc, base, cap, count_only, failed_bytes, granule, owned, used (+8 more)

### Community 985 - "tests/cuda/prefill_expert_paths_bench.cpp #985"
Cohesion: 0.13
Nodes (15): all_pairs(), ck(), median(), Out, hash, nonfinite_rows, sample, read_back() (+7 more)

### Community 986 - "tests/cuda/prefill_expert_paths_bench.cpp #986"
Cohesion: 0.11
Nodes (13): GrpPath, dst, L, n, ngroups, ptr, rows, scr (+5 more)

### Community 987 - "tests/cuda/prefill_fused_q36_test.cpp #987"
Cohesion: 0.34
Nodes (15): ck(), compare(), dequant(), download(), download_i(), ids_table_rows(), main(), make_ids() (+7 more)

### Community 988 - "third_party/strata-gguf-py/converter #988"
Cohesion: 0.13
Nodes (4): MuseGlimmerAssistantModel, MuseGlimmerModel, MuseGlimmerVisionModel, _unpermute_for_rope()

### Community 989 - "third_party/strata-gguf-py/converter #989"
Cohesion: 0.14
Nodes (3): Step35Model, Step3VLTextModel, Step3VLVisionModel

### Community 990 - "third_party/strata-llama/ggml #990"
Cohesion: 0.20
Nodes (11): apply_binary_op(), binary_op(), ggml_compute_forward_add_non_quantized(), ggml_compute_forward_div(), ggml_compute_forward_mul(), ggml_compute_forward_sub(), ggml_compute_params, ggml_tensor (+3 more)

### Community 991 - "third_party/strata-llama/ggml #991"
Cohesion: 0.16
Nodes (8): accessor, accessor<T, Memory, 2>, _data, _range, accessor<T, Memory, 3>, _data, _range, device_memory<T, Memory, 0>

### Community 992 - "third_party/strata-llama/tools #992"
Cohesion: 0.11
Nodes (16): mtmd_context_params, batch_max_tokens, cb_eval, cb_eval_user_data, device, flash_attn_type, image_marker, image_max_tokens (+8 more)

### Community 993 - "sycl/include/dpct #993"
Cohesion: 0.18
Nodes (14): clamp(), compare_mask(), complex_mul_add(), extend_shl_clamp(), extend_shl_sat_clamp(), extend_shr_clamp(), extend_shr_sat_clamp(), fmax_nan() (+6 more)

### Community 994 - "include/strata/artifact #994"
Cohesion: 0.11
Nodes (18): StrataHeader, engram_shard_sha256, flags, num_sections, profile, sections, StrataProfile, EngramShard (+10 more)

### Community 995 - "include/strata/prefill #995"
Cohesion: 0.11
Nodes (18): Product, bounds, dst, expert_bytes, ids, ld_dst, max_rows, n (+10 more)

### Community 996 - "sycl/include/dpct #996"
Cohesion: 0.14
Nodes (6): handle_manager, _deps, _h, _init_func, _q, _rel_func

### Community 997 - "metal/src/poly #997"
Cohesion: 0.11
Nodes (8): dequantize_iq2_s(), dequantize_iq3_s(), dot_iq3_s, grp_split_iq2_xs, grp_split_iq2_xxs, grp_split_iq3_s, grp_split_iq3_xxs, signed_grid4()

### Community 998 - "metal/src/ref_quant.cpp #998"
Cohesion: 0.26
Nodes (17): bf16_to_f32(), block_bytes(), block_elems(), deq_block(), deq_tq(), deq_tqp(), dequant(), f16_to_f32() (+9 more)

### Community 999 - "metal/tests/sample_chain_parity.cpp #999"
Cohesion: 0.11
Nodes (16): cpu_pick(), P, bias, counter, freq, greedy, min_keep, min_p (+8 more)

### Community 1000 - "metal/tests/sample_chain_parity.cpp #1000"
Cohesion: 0.11
Nodes (18): SampArgs, ctr_hi, ctr_lo, flags, freq, hist_len, inv_t, k (+10 more)

### Community 1001 - "src/hy4flash/metal #1001"
Cohesion: 0.11
Nodes (16): EPrep, err, fut, ok, p0, pending, raw, T (+8 more)

### Community 1002 - "src/image/dit #1002"
Cohesion: 0.13
Nodes (15): dit_gemm(), dit_gemm_buffer_bytes(), dit_gemm_release(), dit_gemm_x16(), gemm_impl(), grow(), st(), State (+7 more)

### Community 1003 - "src/image/sample #1003"
Cohesion: 0.22
Nodes (12): bits(), Cmp, differ, max_ulp, compare(), fixture_check(), main(), read_f32() (+4 more)

### Community 1004 - "src/kernels/cuda #1004"
Cohesion: 0.17
Nodes (12): cur_device(), cvec_apply(), cvec_kernel(), cvec_replicate(), cvec_tables(), cvec_upload(), DevTables, dir (+4 more)

### Community 1005 - "src/kernels/cuda #1005"
Cohesion: 0.11
Nodes (18): I8Smem, BM, bytes, GW, o_a, o_d, o_r, o_s (+10 more)

### Community 1006 - "src/kernels/cuda #1006"
Cohesion: 0.12
Nodes (15): B6X<Q6KTraits>, ok, W, d, sc, vh, vl, X (+7 more)

### Community 1007 - "src/poly/bell_test.cu #1007"
Cohesion: 0.24
Nodes (14): answer(), ck(), Clock, down(), expect(), host_live(), launch_layer(), main() (+6 more)

### Community 1008 - "src/poly/bell_test.cu #1008"
Cohesion: 0.11
Nodes (16): Rig, acc, bell, done, h_ids, h_w, hx, hy (+8 more)

### Community 1009 - "src/poly/fattn_test.cu #1009"
Cohesion: 0.20
Nodes (13): Cache, codes, halves, scales, check(), decode_main(), download(), draw() (+5 more)

### Community 1010 - "src/poly/inkling2_kernels.hpp #1010"
Cohesion: 0.11
Nodes (18): InkClips, alpha, at, cache, dim, eps, floor, heads (+10 more)

### Community 1011 - "src/poly/inkling2_wmma_test.cu #1011"
Cohesion: 0.21
Nodes (14): Case, ctx, gate, name, ring, rows, window, ck() (+6 more)

### Community 1012 - "src/poly/iq3_lanes_test.cu #1012"
Cohesion: 0.35
Nodes (13): bench(), ck(), main(), random_any_weights(), random_nvfp4(), random_q8_1(), random_weights(), same_bits() (+5 more)

### Community 1013 - "src/poly/prefill_q8_gemm.cu #1013"
Cohesion: 0.12
Nodes (18): DecodeMat, n_out, planes, scale, y, DevCaps, major, max_smem_optin (+10 more)

### Community 1014 - "src/poly/qwen4_loop.hpp #1014"
Cohesion: 0.11
Nodes (18): Qwen4LoopConfig, coda_lora_layers, core_end, core_start, delta_rms_match, entry_rank, format, hc_count (+10 more)

### Community 1015 - "src/split/tools #1015"
Cohesion: 0.26
Nodes (15): bf16_matrix(), bf16_of(), check(), main(), put32(), put64(), q6k_matrix(), raw() (+7 more)

### Community 1016 - "sycl/include/dpct #1016"
Cohesion: 0.11
Nodes (18): attribute, a_scale_pointer, absmax_d_pointer, b_scale_pointer, bias_data_type, bias_pointer, compute_type, d_scale_pointer (+10 more)

### Community 1017 - "sycl/include/strata #1017"
Cohesion: 0.14
Nodes (16): pipeline_auto_on(), PipelineAutoInputs, auto_off, batch, first_is_battlemage, has_mtp, helper_caches, later_is_battlemage (+8 more)

### Community 1018 - "sycl/src/kernels #1018"
Cohesion: 0.18
Nodes (13): cur_device(), cvec(), cvec_apply(), cvec_kernel(), cvec_replicate(), cvec_tables(), cvec_upload(), DevTables (+5 more)

### Community 1019 - "third_party/strata-gguf-py/converter #1019"
Cohesion: 0.16
Nodes (3): Plamo2Model, Plamo3Model, PlamoModel

### Community 1021 - "third_party/strata-llama/src #1021"
Cohesion: 0.12
Nodes (16): llama_sampler_chain_params, no_perf, llama_sampler, llama_vocab, llama_grammar, llama_sampler_chain, cur, info (+8 more)

### Community 1022 - "third_party/strata-llama/vendor #1022"
Cohesion: 0.31
Nodes (15): stbi__bit_reverse(), stbi__bitreverse16(), stbi__compute_huffman_codes(), stbi__fill_bits(), stbi__parse_huffman_block(), stbi__parse_uncompressed_block(), stbi__parse_zlib(), stbi__parse_zlib_header() (+7 more)

### Community 1023 - "third_party/zstd-dec/common #1023"
Cohesion: 0.10
Nodes (17): XXH3_state_s, bufferedSize, extSecret, nbStripesPerBlock, nbStripesSoFar, reserved64, secretLimit, seed (+9 more)

### Community 1024 - "third_party/strata-llama/ggml #1024"
Cohesion: 0.12
Nodes (13): get_device_hw_info(), sycl_hw_info, arch, arch_name, device_id, gpu_family, name, sycl_intel_gpu_family (+5 more)

### Community 1025 - "include/strata/core #1025"
Cohesion: 0.12
Nodes (15): adapt_async_self_decides(), AdaptAsyncAuto, adapt_overlap, adaptive, arena, batch, cuda, env (+7 more)

### Community 1026 - "include/strata/core #1026"
Cohesion: 0.13
Nodes (9): AdaptAsyncSelf, c_, ms_, n_, skipped_, tok_, wait_, wait_frac_ (+1 more)

### Community 1027 - "include/strata/core #1027"
Cohesion: 0.14
Nodes (9): SegmentPoolFiller, cv_, mu_, on_start_, permit_, quit_, running_, th_ (+1 more)

### Community 1028 - "include/strata/core #1028"
Cohesion: 0.12
Nodes (17): GpuPlanSink, cap, counts, cpu_jobs, ctx, device_hits_only, dst, dst2 (+9 more)

### Community 1029 - "include/strata/prefill #1029"
Cohesion: 0.15
Nodes (10): issue_walk(), RouteGate, n_expert_, n_layers_, pub_, routed_, WalkResult, dropped (+2 more)

### Community 1030 - "third_party/strata-llama/vendor #1030"
Cohesion: 0.12
Nodes (10): vendor_hash(), data, m_type, m_value, dump_integer(), is_negative_number(), namespace(), NLOHMANN_JSON_NAMESPACE_BEGIN() (+2 more)

### Community 1031 - "metal/include/metal_compat #1031"
Cohesion: 0.15
Nodes (15): accumulator, col_major, fill_fragment(), fragment, x, layout_t, mem_col_major, mem_row_major (+7 more)

### Community 1032 - "metal/poly_tests/fusion_barrier_parity.cpp #1032"
Cohesion: 0.23
Nodes (14): main(), make_weight(), rand_vec(), sig64(), test_b6_ten_boundaries(), test_gr_fused_moe_combine(), test_moe_combine_gr_write(), test_parallel_waves_direct_and_icb() (+6 more)

### Community 1033 - "src/hy4flash/metal #1033"
Cohesion: 0.14
Nodes (16): hy4_pick_slot(), hy4_reuse_start(), HyPickIn, fwd, hw, last_used, tok, HySlotT (+8 more)

### Community 1034 - "src/poly/cpu_experts_sme.hpp #1034"
Cohesion: 0.12
Nodes (17): SmeExpertJob, d_row_bytes, d_type, down_scale, expert_id, gate_scale, gu_row_bytes, gu_type (+9 more)

### Community 1035 - "src/poly/dflash2_poly_test.cu #1035"
Cohesion: 0.12
Nodes (17): ParityCase, anchor, block_size, ctx_len, ctx_taps, embed_rows, head_bf16, hidden (+9 more)

### Community 1036 - "src/poly/hip_prefill_gemm.cuh #1036"
Cohesion: 0.12
Nodes (17): Args, accumulate, alpha, B, b_stride, C, c_stride, codes (+9 more)

### Community 1037 - "src/poly/inkling2.cu #1037"
Cohesion: 0.12
Nodes (16): MoeConvMixArgs, a_scale, acc, cnorm, cw, fc, fo, m (+8 more)

### Community 1038 - "src/poly/kv_q8_test.cpp #1038"
Cohesion: 0.24
Nodes (10): byte_layout(), ck(), Dev, p, half_bits(), half_value(), main(), rand_val() (+2 more)

### Community 1039 - "src/poly/moe_mxfp8.cu #1039"
Cohesion: 0.12
Nodes (17): PrefillKernelArgs, a_codes, a_scales, base, blk_off, blobs, bounds, clamp_limit (+9 more)

### Community 1040 - "src/poly/win_direct_io.cpp #1040"
Cohesion: 0.13
Nodes (10): Completion, bytes, ok, tag, size, DirectReadSpan, dst, length (+2 more)

### Community 1041 - "src/program/generate.cpp #1041"
Cohesion: 0.12
Nodes (17): PfPart, cache, dev, first, first_now, lb, le, lent (+9 more)

### Community 1042 - "sycl/src/core #1042"
Cohesion: 0.19
Nodes (9): arch_problem(), base_arch(), compiled_for(), device_code_error(), device_count(), device_info(), device_summary(), gpu_arch_problem() (+1 more)

### Community 1043 - "sycl/include/strata #1043"
Cohesion: 0.13
Nodes (13): Bufs, fo, q, ti, w6, w8, x, xq (+5 more)

### Community 1044 - "sycl/src/prefill #1044"
Cohesion: 0.12
Nodes (16): gather_rows(), PairPiece, count, ids, inj, mixed, off, res (+8 more)

### Community 1045 - "tests/cuda/prefill_fused_iq_test.cpp #1045"
Cohesion: 0.12
Nodes (12): Dev, p, FusedBufs, dm, ha, ha_bytes, ids, scratch (+4 more)

### Community 1047 - "third_party/strata-llama/include #1047"
Cohesion: 0.12
Nodes (16): llama_token_attr, LLAMA_TOKEN_ATTR_BYTE, LLAMA_TOKEN_ATTR_CONTROL, LLAMA_TOKEN_ATTR_LSTRIP, LLAMA_TOKEN_ATTR_NORMAL, LLAMA_TOKEN_ATTR_NORMALIZED, LLAMA_TOKEN_ATTR_RSTRIP, LLAMA_TOKEN_ATTR_SINGLE_WORD (+8 more)

### Community 1048 - "third_party/strata-llama/tools #1048"
Cohesion: 0.12
Nodes (17): yasa2_block, dw_b, dw_w, grn_b, grn_w, ln_b, ln_w, pw1_b (+9 more)

### Community 1049 - "third_party/strata-llama/ggml #1049"
Cohesion: 0.12
Nodes (11): build_sdpa(), sdpa_partition, cp, id_k, id_mask, id_q, id_scale, id_v (+3 more)

### Community 1050 - "tests/core/expert_layout_test.cpp #1050"
Cohesion: 0.28
Nodes (10): arena(), check(), columns(), load(), main(), manifest(), real_packs(), TempDir (+2 more)

### Community 1051 - "include/strata/hip_compat #1051"
Cohesion: 0.29
Nodes (13): ballot_sync(), byte_perm(), dp4a(), require_full_wave_mask(), shfl_down_sync(), shfl_sync(), shfl_up_sync(), shfl_xor_sync() (+5 more)

### Community 1052 - "include/strata/core #1052"
Cohesion: 0.12
Nodes (12): CudaError, DeviceInfo, arch, cc_major, cc_minor, driver_version, free_bytes, multi_processor_count (+4 more)

### Community 1053 - "include/strata/core #1053"
Cohesion: 0.25
Nodes (11): gpu_pause_between_line(), gpu_pause_ms(), gpu_pause_ms_self(), gpu_pause_read_ms(), gpu_pause_request_line(), gpu_pause_stall_line(), GpuPauseIdle, from (+3 more)

### Community 1054 - "include/strata/core #1054"
Cohesion: 0.14
Nodes (14): default_lookup_max_t(), LookupDefaultIn, batch, dflash2, env_off, layer_split, lookup_chain, metal_build (+6 more)

### Community 1055 - "include/strata/core #1055"
Cohesion: 0.18
Nodes (12): close(), create(), is_valid_shm_name(), open(), operator=(), ShmRegion(), ShmView, ~ShmView() (+4 more)

### Community 1056 - "src/platform/memory_test.cpp #1056"
Cohesion: 0.24
Nodes (13): file_cache_keeps(), file_tier_prefers_direct(), file_cache_keeps_cases(), file_tier_prefers_direct_cases(), get_ws_win32(), gib(), is_page_locked_win32(), lock_resident_ranges_cases() (+5 more)

### Community 1057 - "include/strata/prefill #1057"
Cohesion: 0.23
Nodes (13): chunk(), chunk_count(), Cut, equal, opt_in, today, declined_equal(), equal_chunk() (+5 more)

### Community 1058 - "tests/cuda/prefill_fused_iq_test.cpp #1058"
Cohesion: 0.15
Nodes (9): env_value(), gyro_m_on(), parse_env(), Folded, dsh, on, sh, sx (+1 more)

### Community 1059 - "include/strata/program #1059"
Cohesion: 0.17
Nodes (14): batch_read_piece(), concurrent_read_off(), ConcurrentReadSetup, fs_slots, helper_caches, other_source, pcie_dma, prefill_help (+6 more)

### Community 1060 - "metal/src/engine #1060"
Cohesion: 0.12
Nodes (16): MoeArgs, d_row, d_stride, down_off, gate_off, gu_row, gu_stride, gx_dn (+8 more)

### Community 1061 - "metal/src/poly #1061"
Cohesion: 0.12
Nodes (16): Args, dim, eps, heads, kind, kv, p, pos (+8 more)

### Community 1062 - "metal/tests/fuse_parity.cpp #1062"
Cohesion: 0.12
Nodes (16): MoeArgs, d_row, d_stride, down_off, gate_off, gu_row, gu_stride, gx_dn (+8 more)

### Community 1063 - "metal/tests/nvfp4_parity.cpp #1063"
Cohesion: 0.12
Nodes (16): Args, d_row, d_stride, down_off, gate_off, gu_row, gu_stride, gx_dn (+8 more)

### Community 1064 - "metal/tests/route_parity.cpp #1064"
Cohesion: 0.12
Nodes (16): MoeArgs, d_row, d_stride, down_off, gate_off, gu_row, gu_stride, gx_dn (+8 more)

### Community 1065 - "metal/tests/token_chain.cpp #1065"
Cohesion: 0.12
Nodes (16): MoeArgs, d_row, d_stride, down_off, gate_off, gu_row, gu_stride, gx_dn (+8 more)

### Community 1066 - "src/core/peer_experts.cpp #1066"
Cohesion: 0.17
Nodes (9): primary_device(), ck(), p2p_copies_data(), p2p_topology_safe(), PeerExperts::adapt(), PeerExperts::finish(), PeerExperts::launch(), PeerExperts::open() (+1 more)

### Community 1067 - "src/hy4flash/metal #1067"
Cohesion: 0.38
Nodes (6): compute_dist_cand(), compute_dist_full(), dist_prob_of(), sample_from_dist(), SparseDist, test_specinfer_distribution()

### Community 1068 - "src/kernels/cuda #1068"
Cohesion: 0.33
Nodes (16): i8_ld16(), i8_ld32(), i8_ld8(), i8_ldw(), i8_load(), i8_load_bp(), I8P, i8m_iq1s_load() (+8 more)

### Community 1069 - "src/poly/defer_test.cu #1069"
Cohesion: 0.28
Nodes (12): answer_val(), ck(), Clock, down(), expect(), expected_split(), host_live(), main() (+4 more)

### Community 1070 - "src/poly/moe_grouped.hpp #1070"
Cohesion: 0.12
Nodes (16): PolyMoeFusedArgs, clamp_limit, down_off, gate_scale, grp_buf, hq, ids, n_embd (+8 more)

### Community 1071 - "src/poly/moe_mxfp8.cu #1071"
Cohesion: 0.12
Nodes (16): DecodeKernelArgs, a_codes, a_scales, clamp_limit, dst, gelu, ids, ld_dst (+8 more)

### Community 1072 - "src/poly/win_direct_io.hpp #1072"
Cohesion: 0.14
Nodes (6): DirectIoReader, kDefaultAlign, kDefaultPosixWorkers, kDefaultWinWorkers, kPieceBytes, kQueueDepth

### Community 1073 - "src/prefill/gdn_rec_parity.cu #1073"
Cohesion: 0.12
Nodes (13): Inputs, beta, gamma, gate, h, state0, T, z (+5 more)

### Community 1074 - "sycl/src/kernels #1074"
Cohesion: 0.24
Nodes (15): dequant_bf16(), dequant_bf16_supported(), dequant_f16_ld(), dequant_f32(), dequant_kernel(), f2bf(), geometry(), group32() (+7 more)

### Community 1075 - "sycl/src/kernels #1075"
Cohesion: 0.12
Nodes (16): Layout, acc, bytes, kp, kp_or_pv, misc, NT, parts (+8 more)

### Community 1076 - "sycl/src/kernels #1076"
Cohesion: 0.16
Nodes (9): append(), ck(), dalloc(), halloc(), main(), Pools, p, run() (+1 more)

### Community 1077 - "sycl/src/prefill #1077"
Cohesion: 0.17
Nodes (6): experts(), experts_native(), group(), quantize_act(), quantize_act_native(), unreachable()

### Community 1078 - "sycl/src/program #1078"
Cohesion: 0.12
Nodes (14): Drive, calls, cpu_ms, d, routing, SplitDrive, base, cache_base (+6 more)

### Community 1079 - "tests/cuda/prefill_expert_paths_bench.cpp #1079"
Cohesion: 0.19
Nodes (15): bf2f(), blck_size(), Card, arch, hip, major, minor, name (+7 more)

### Community 1081 - "third_party/strata-llama/ggml #1081"
Cohesion: 0.18
Nodes (13): conv_transpose_1d_t, conv_transpose_2d_t, im2col_ext_t, im2col_t, kernel_col2im_1d(), kernel_conv_2d(), kernel_conv_2d_dw(), kernel_conv_2d_dw_tiled() (+5 more)

### Community 1082 - "third_party/strata-llama/src #1082"
Cohesion: 0.13
Nodes (9): LLM_TN, arch, LLM_TN_IMPL, arch, bid, suffix, tensor, xid (+1 more)

### Community 1083 - "third_party/strata-llama/src #1083"
Cohesion: 0.15
Nodes (12): llm_bigram_bpe, comparator, left, rank, right, text, llm_bigram_spm, comparator (+4 more)

### Community 1084 - "include/strata/core #1084"
Cohesion: 0.15
Nodes (6): DeviceArena, poison_, DeviceArena::alloc(), human(), main(), DeviceArena::alloc()

### Community 1085 - "include/strata/core #1085"
Cohesion: 0.13
Nodes (9): StreamWatch, kSlots, mu_, Slot, device, stream, used, what (+1 more)

### Community 1086 - "include/strata/kernels #1086"
Cohesion: 0.13
Nodes (15): QsaAttnPools, k_pool, k_q, k_q4, k_scale, page_table, v_pool, v_q (+7 more)

### Community 1087 - "include/strata/kernels #1087"
Cohesion: 0.16
Nodes (12): coefficients(), key_float_host(), Layout, layout(), cnt, ids, kn, mode (+4 more)

### Community 1088 - "include/strata/kernels #1088"
Cohesion: 0.13
Nodes (15): SamplerParams, counter, greedy, gumbel, logit_bias, min_keep, min_p, penalty_freq (+7 more)

### Community 1089 - "metal/src/poly #1089"
Cohesion: 0.13
Nodes (15): RouteConsensusArgs, bias_from_rank, consensus_bias, experts, ids, in_scale, logits, norm (+7 more)

### Community 1090 - "metal/src/poly #1090"
Cohesion: 0.13
Nodes (15): Q4GdnSeqsArgs, conv_dim, eps, first, k_heads, n_seqs, p, rows (+7 more)

### Community 1091 - "third_party/strata-llama/vendor #1091"
Cohesion: 0.27
Nodes (8): hash_sha256_hex(), to_hex(), sha256_final(), sha256_hash(), sha256_init(), sha256_transform(), sha256_update(), sha256_write_byte_block()

### Community 1092 - "src/core/graph.cpp #1092"
Cohesion: 0.25
Nodes (8): CapturedGraph::begin(), CapturedGraph::end(), CapturedGraph::launch(), CapturedGraph::operator=(), fail(), GraphRegistry::find(), GraphRegistry::launch(), GraphRegistry::record()

### Community 1093 - "src/hy4flash/run #1093"
Cohesion: 0.13
Nodes (15): MoeWs, active, cnt, fill, h2, nact, off, pairs (+7 more)

### Community 1094 - "src/hy4flash/sycl #1094"
Cohesion: 0.13
Nodes (15): Perf, cache, ctx, gate, keys, nk, o, qa (+7 more)

### Community 1095 - "src/kernels/cuda #1095"
Cohesion: 0.13
Nodes (15): I8BSmem, bytes, GW, o_a, o_d, o_r, o_sg, o_src (+7 more)

### Community 1096 - "src/kernels/cuda #1096"
Cohesion: 0.13
Nodes (8): Q81Il, CP, d, DB, __forceinline__, nb, q, QB

### Community 1097 - "src/poly/attend_test.cu #1097"
Cohesion: 0.18
Nodes (14): Buffers, at, k, out, q, score, score_n, v (+6 more)

### Community 1098 - "src/poly/conversation_disk_store.hpp #1098"
Cohesion: 0.14
Nodes (14): DiskRestoredBlockMeta, block_index, content_key, prefix_key, DiskRestoredCheckpoint, is_root, pos, state (+6 more)

### Community 1099 - "src/poly/cpu_experts_sme.cpp #1099"
Cohesion: 0.19
Nodes (10): apply_activation_rows(), dequant_rows_f32(), ms_since(), pick_m_bucket(), SmeTimings, act_ms, dequant_ms, gather_ms (+2 more)

### Community 1100 - "src/poly/device_pick.hpp #1100"
Cohesion: 0.22
Nodes (10): apu_arch(), Dev, arch, integrated, is_integrated(), Pick, pick(), ids (+2 more)

### Community 1101 - "src/poly/engine.cpp #1101"
Cohesion: 0.13
Nodes (14): swap_, adds, done, e, freed, from, gets, il (+6 more)

### Community 1102 - "src/prefill/kv_host_dma_parity.cpp #1102"
Cohesion: 0.17
Nodes (11): Arr, row, arrays_of(), as_attn(), as_host(), ck(), fmt_name(), main() (+3 more)

### Community 1103 - "src/split/tools #1103"
Cohesion: 0.15
Nodes (10): Q8Twin, bytes, q8, td, tq, main(), q8_twins(), rel_diff() (+2 more)

### Community 1104 - "sycl/include/dpct #1104"
Cohesion: 0.17
Nodes (3): usm_allocator, _impl, rebind

### Community 1105 - "sycl/include/dpct #1105"
Cohesion: 0.15
Nodes (9): matrix_info, _diag, _index_base, matrix_type, ge, he, sy, tr (+1 more)

### Community 1106 - "sycl/include/strata #1106"
Cohesion: 0.13
Nodes (15): QsaAttnPools, k_pool, k_q, k_q4, k_scale, page_table, v_pool, v_q (+7 more)

### Community 1107 - "sycl/src/kernels #1107"
Cohesion: 0.13
Nodes (15): Layer, akp, base_a, base_m, gate, k, kn, ln_in (+7 more)

### Community 1108 - "sycl/src/poly #1108"
Cohesion: 0.13
Nodes (15): MoeConvMixArgs, a_scale, acc, cnorm, cw, fc, fo, m (+7 more)

### Community 1109 - "sycl/src/prefill #1109"
Cohesion: 0.29
Nodes (12): GdnConvPath, Battlemage, FusedL2, SeparateL2, Serial, convolution(), equal(), expect_path() (+4 more)

### Community 1110 - "tests/core/native_dense_hc_default_test.cpp #1110"
Cohesion: 0.23
Nodes (9): arch_keys(), check(), main(), make(), set_env(), t(), TempDir, path (+1 more)

### Community 1111 - "tests/cuda/prefill_fused_q36_test.cpp #1111"
Cohesion: 0.13
Nodes (10): Dev, p, FusedBufs, dm, ha, ids, scratch, slot (+2 more)

### Community 1112 - "tests/prefill/qsa_two_pass_test.cpp #1112"
Cohesion: 0.26
Nodes (14): eps_of(), fsum(), main(), mma_rn(), mma_trunc(), Op, h, l (+6 more)

### Community 1113 - "third_party/strata-ggml/ggml #1113"
Cohesion: 0.13
Nodes (15): ggml_conv_2d_dw_params, batch, channels, dilation_x, dilation_y, dst_h, dst_w, knl_h (+7 more)

### Community 1114 - "third_party/strata-llama/ggml #1114"
Cohesion: 0.13
Nodes (15): gguf_type, GGUF_TYPE_ARRAY, GGUF_TYPE_BOOL, GGUF_TYPE_COUNT, GGUF_TYPE_FLOAT32, GGUF_TYPE_FLOAT64, GGUF_TYPE_INT16, GGUF_TYPE_INT32 (+7 more)

### Community 1115 - "third_party/strata-llama/ggml #1115"
Cohesion: 0.13
Nodes (15): ggml_conv_2d_dw_params, batch, channels, dilation_x, dilation_y, dst_h, dst_w, knl_h (+7 more)

### Community 1116 - "third_party/strata-llama/ggml #1116"
Cohesion: 0.21
Nodes (8): bicubic(), ggml_cuda_op_upscale(), upscale_f32_bicubic(), upscale_f32_bicubic_cuda(), upscale_f32_bilinear_cuda(), upscale_f32_cuda(), weight1(), weight2()

### Community 1117 - "third_party/strata-llama/ggml #1117"
Cohesion: 0.17
Nodes (3): usm_allocator, _impl, rebind

### Community 1118 - "third_party/strata-llama/ggml #1118"
Cohesion: 0.27
Nodes (12): bicubic(), ggml_sycl_op_upscale(), ggml_sycl_upscale(), upscale_f32(), upscale_f32_bicubic(), upscale_f32_bicubic_sycl(), upscale_f32_bilinear(), upscale_f32_bilinear_antialias() (+4 more)

### Community 1119 - "third_party/strata-llama/src #1119"
Cohesion: 0.13
Nodes (15): llama_layer_switch_lora, a_down, a_gate, a_k, a_o, a_q, a_up, a_v (+7 more)

### Community 1120 - "third_party/strata-llama/tools #1120"
Cohesion: 0.13
Nodes (12): clip_context_params, cb_eval, cb_eval_user_data, device, flash_attn_type, image_max_tokens, image_min_tokens, no_alloc (+4 more)

### Community 1121 - "third_party/strata-llama/vendor #1121"
Cohesion: 0.13
Nodes (15): ma_sio_par, appbufsz, bits, bps, bufsz, le, __magic, msb (+7 more)

### Community 1122 - "third_party/strata-llama/ggml #1122"
Cohesion: 0.15
Nodes (8): ggml_cuda_kernel_launch_params, block_dims, block_nums, shmem, stream, ggml_cuda_pdl_config, attr, cfg

### Community 1123 - "sycl/include/dpct #1123"
Cohesion: 0.22
Nodes (5): external_mem_wrapper, _res_D3D11, _res_D3D11_set, _res_keyed_mutex, _res_win_nt_handle

### Community 1124 - "third_party/strata-llama/src #1124"
Cohesion: 0.16
Nodes (10): ggml_log_get(), ggml_log_set(), llama_log_callback_default(), llama_log_get(), llama_log_internal(), llama_log_internal_v(), llama_log_set(), llama_logger_state (+2 more)

### Community 1125 - "tests/core/kfd_quiet_test.cpp #1125"
Cohesion: 0.15
Nodes (12): teardown(), TeardownResult, drained, released, unregistered, FakeGpu, busy_s, hung (+4 more)

### Community 1126 - "include/strata/core #1126"
Cohesion: 0.19
Nodes (8): slot_cap(), slot_hold_emitted(), slot_hold_from(), slot_hold_reached(), SlotHold, id, n, on

### Community 1127 - "include/strata/core #1127"
Cohesion: 0.25
Nodes (3): test_demand_preempts_chunked_prefetch_and_drop_stale(), test_proj_ready_overlap_and_slot_reuse(), test_promote_to_demand()

### Community 1128 - "include/strata/poly #1128"
Cohesion: 0.14
Nodes (14): MetalBellSlot, all_ids, defer_n_jobs, has_cpu, has_def_cpu, il, job_e, job_k (+6 more)

### Community 1129 - "metal/src/engine #1129"
Cohesion: 0.18
Nodes (11): EmbArgs, j, n, row_bytes, kind_scale(), mtp_embed(), mtp_pick(), PickArgs (+3 more)

### Community 1130 - "metal/src/poly #1130"
Cohesion: 0.14
Nodes (14): ConvArgs, channels, kind, out, pad, rows, snap, snap_fmt (+6 more)

### Community 1131 - "metal/src/poly #1131"
Cohesion: 0.14
Nodes (14): Q4KvSeqsArgs, is_q8, k_data, k_scales, kv_elems, n_head, n_kv, n_rows (+6 more)

### Community 1132 - "src/hy4flash/metal #1132"
Cohesion: 0.16
Nodes (7): hy4_pread_all(), hy4_pwrite_all(), Job, hw, seq, set, tok

### Community 1133 - "src/hy4flash/run #1133"
Cohesion: 0.14
Nodes (13): CpuExpertStats, bytes, cold_bytes, cold_errors, cold_hits, cold_io_s, cold_reads, cold_wait_s (+5 more)

### Community 1134 - "src/hy4flash/sycl #1134"
Cohesion: 0.14
Nodes (11): DraftGraphEntry, exec, key, DraftGraphKey, bb_only, K, list_mask, rv (+3 more)

### Community 1135 - "src/hy4flash/sycl #1135"
Cohesion: 0.14
Nodes (13): MlaAttnArgs, cache_slots, keys, kmax, M, mode, NH, nkeys (+5 more)

### Community 1136 - "src/image/qi21_image_main.cpp #1136"
Cohesion: 0.16
Nodes (6): MemSampler, base_, mu_, stage_max_, stop_, th_

### Community 1137 - "src/image/qi21_image_main.cpp #1137"
Cohesion: 0.15
Nodes (11): dump_f32(), json_escape(), Stage, driver_gb, gpu_ms, host_gb, name, note (+3 more)

### Community 1138 - "src/kernels/cuda #1138"
Cohesion: 0.14
Nodes (12): load_int_b2(), Q80Block, d, qs, Q80Traits, BPI, DIV, KBY (+4 more)

### Community 1139 - "src/kernels/cuda #1139"
Cohesion: 0.14
Nodes (13): Q6KTraits, BPI, DIV, KBY, T, TYPE, W, bq8_offset (+5 more)

### Community 1140 - "src/kernels/decode_cluster_parity.cpp #1140"
Cohesion: 0.14
Nodes (14): AmPattern, aAllEqual, aAllNaN, aAllNegInf, aDenormal, aFirst, aLast, aNaNMax (+6 more)

### Community 1141 - "src/poly/conv_disk_writer.hpp #1141"
Cohesion: 0.14
Nodes (13): ConvDiskPayload, body_bytes, head, marks, row_segs, tokens, ConvSavedHeader, marks (+5 more)

### Community 1142 - "src/poly/nvfp4_x2_quant.hpp #1142"
Cohesion: 0.38
Nodes (12): quantize_kernel(), abs_f(), div_rn(), e2m1_value(), host_row_scale(), max_abs(), mul_rn(), quantize16() (+4 more)

### Community 1143 - "src/poly/poly_regression_test.cpp #1143"
Cohesion: 0.21
Nodes (11): expect(), main(), TempDir, path, write_synthetic_gemma4(), write_synthetic_inkling2(), write_synthetic_inkling2_nonzero_iq3s(), write_synthetic_qwen35_draft() (+3 more)

### Community 1144 - "src/prefill/gdn_tc.cuh #1144"
Cohesion: 0.16
Nodes (12): bench(), chunked_sweep(), gdn_chunk_scratch(), gdn_rec_chunked(), gdn_rec_tc(), gdn_tc_scratch(), GtcScratch, kq (+4 more)

### Community 1145 - "src/prefill/gemm.cu #1145"
Cohesion: 0.14
Nodes (10): RocBlasState, cache, fallbacks, handle, Pick, refusals, solution, tuned (+2 more)

### Community 1146 - "src/prefill/moe_f16_common.cuh #1146"
Cohesion: 0.14
Nodes (10): ActStage, BYTES, codes, d, FETCH, __forceinline__, slot, src (+2 more)

### Community 1147 - "src/program/generate.cpp #1147"
Cohesion: 0.14
Nodes (14): KvGrow, cells, evicted, floor, fresh, from_cache, grows, lo (+6 more)

### Community 1148 - "src/qwen35/q36_engine.cu #1148"
Cohesion: 0.25
Nodes (6): dalloc(), dalloc_t(), kv_name(), kv_row_bytes(), kv_scale_bytes(), kv_tok_bytes()

### Community 1149 - "src/split/src #1149"
Cohesion: 0.24
Nodes (10): bf2f(), convert(), dequantize(), f2h(), h2f(), kvalues_iq4nl(), quantize_q8_0(), repack_q2_0_to_q4_0() (+2 more)

### Community 1150 - "src/split/tools #1150"
Cohesion: 0.31
Nodes (7): expect_refused(), Kv, b, n, main(), make(), write()

### Community 1151 - "src/split/tools #1151"
Cohesion: 0.18
Nodes (7): Dots<0>, BYTES, Dots<1>, BYTES, Dots<2>, BYTES, k_cmp()

### Community 1152 - "sycl/include/dpct #1152"
Cohesion: 0.20
Nodes (6): device_allocator_traits, __has_construct, __has_construct_impl, __has_construct_impl<decltype((void)std::declval<_Alloc>().construct(
                                  std::declval<_Args>()...)),
                              _Alloc, _Args...>, __has_destroy, __has_destroy<_Alloc, _Pointer,
                       decltype((void)std::declval<_Alloc>().destroy(
                           std::declval<_Pointer>()))>

### Community 1153 - "sycl/include/strata #1153"
Cohesion: 0.14
Nodes (14): SessionGraphs, calls_total, captured, execs, ms_host, ms_to_ring, n, parts_dev (+6 more)

### Community 1154 - "sycl/src/core #1154"
Cohesion: 0.19
Nodes (10): RemoteExpertOpt::accumulate(), RemoteExpertOpt::attach(), RemoteExpertOpt::begin(), RemoteExpertOpt::combine(), RemoteExpertOpt::copy_rows(), RemoteExpertOpt::init(), RemoteExpertOpt::metadata_bytes(), RemoteExpertOpt::owns() (+2 more)

### Community 1155 - "tests/core/gguf_split_test.cpp #1155"
Cohesion: 0.27
Nodes (8): check(), error_of(), main(), real_model(), shard_name(), TempDir, path, write_model()

### Community 1156 - "tests/cuda/prefill_fused_q36_test.cpp #1156"
Cohesion: 0.18
Nodes (14): Ceiling, rms, worst, Err, rms, worst, judge(), kq_gu() (+6 more)

### Community 1157 - "tests/hip/ple_iq4.cpp #1157"
Cohesion: 0.18
Nodes (12): compare(), main(), make_input(), Parity, finite, max_abs_q8, rel_l1_f32, rel_l1_q8 (+4 more)

### Community 1158 - "tests/prefill/routed_stream_test.cpp #1158"
Cohesion: 0.14
Nodes (13): Case, compute_ticks, depth, layers, link_ticks, n_expert, publish, publish_delay (+5 more)

### Community 1160 - "src/poly/q35_scratch_arena.hpp #1160"
Cohesion: 0.27
Nodes (8): aligned(), offsets(), Plan, a, b, plan(), total, plus()

### Community 1161 - "include/strata/core #1161"
Cohesion: 0.15
Nodes (8): SessionLoopScratch, parts_bytes, pinned, pinned_core, probe, y_miss, ScratchFree, p

### Community 1162 - "sycl/include/dpct #1162"
Cohesion: 0.21
Nodes (5): external_mem_handle_desc, flags, handle_type, size_in_bytes, import_external_memory()

### Community 1163 - "src/core/dflash2.cpp #1163"
Cohesion: 0.15
Nodes (8): Dflash2Drafter::ensure_ctx_batch(), Dflash2Drafter::load(), Dflash2Drafter::make_streams(), Dflash2Drafter::Prof, ev, name, rounds, total

### Community 1164 - "include/strata/core #1164"
Cohesion: 0.18
Nodes (11): draft_line(), drop_file(), give_back(), meminfo_bytes(), Outcome, advised_behind, cached_after, cached_before (+3 more)

### Community 1165 - "include/strata/core #1165"
Cohesion: 0.15
Nodes (12): TokenHits, blob, cache_base, d_count, d_dst, d_res, d_slot, hit_out (+4 more)

### Community 1166 - "include/strata/kernels #1166"
Cohesion: 0.17
Nodes (10): Cvec, dir, first, hc, last, mode, n_embd, on (+2 more)

### Community 1167 - "include/strata/kernels #1167"
Cohesion: 0.15
Nodes (12): MmvqIds, group_buf, group_ready, ids, lanes, offset, table, x (+4 more)

### Community 1168 - "metal/kernels/gdn.metal #1168"
Cohesion: 0.18
Nodes (9): gdn_step_t(), GdnArgs, channels, commit, eps, h_k, h_v, plane (+1 more)

### Community 1169 - "metal/poly_tests/fusion_barrier_parity.cpp #1169"
Cohesion: 0.15
Nodes (12): B6State, basinkv_on, bell_or_partial_cache, chunk_end_boundary, df2_tap, dump, fused_epilogue, has_snaps_or_rows_of (+4 more)

### Community 1170 - "metal/poly_tests/prefill_chunk_parity.cpp #1170"
Cohesion: 0.23
Nodes (9): main(), max_f32_diff(), require(), run_schedule(), RunOut, greedy, kv_rows, logits (+1 more)

### Community 1171 - "metal/src/engine #1171"
Cohesion: 0.15
Nodes (8): cvec_replicate(), cvec_upload(), strata::core::RemoteExpertOpt::accumulate(), strata::core::RemoteExpertOpt::adapt(), strata::core::RemoteExpertOpt::attach(), strata::core::RemoteExpertOpt::init(), strata::core::RemoteExpertOpt::prepare(), strata::core::RemoteExpertOpt::reduce()

### Community 1172 - "metal/src/poly #1172"
Cohesion: 0.15
Nodes (6): dequantize_nvfp4(), nvfp4_scale(), dot_nvfp4, dot_nvfp4_tg, grp_split_nvfp4, split_nvfp4

### Community 1173 - "metal/src/poly #1173"
Cohesion: 0.15
Nodes (7): dot_iq2_s_c, dot_iq2_s_tg, dot_iq2_xs_c, dot_iq2_xxs_c, dot_iq3_s_c, dot_iq3_xxs_c, signed_grid16_i16()

### Community 1174 - "src/core/conversation_validation_test.cpp #1174"
Cohesion: 0.28
Nodes (9): check(), main(), __wrap_cudaDeviceSynchronize(), __wrap_cudaGetDevice(), __wrap_cudaGetLastError(), __wrap_cudaMemcpy(), __wrap_cudaMemcpyAsync(), __wrap_cudaStreamCreateWithFlags() (+1 more)

### Community 1175 - "src/core/remote_experts.cpp #1175"
Cohesion: 0.28
Nodes (7): check(), RemoteExperts::begin(), RemoteExperts::copy_cached_blobs(), RemoteExperts::finish(), RemoteExperts::open(), RemoteExperts::preflight(), RemotePrefillSource::warn()

### Community 1176 - "src/hy4flash/metal #1176"
Cohesion: 0.17
Nodes (10): HyKvSet, iv, kc, pl, FakeBuf, bytes, ptr, storage (+2 more)

### Community 1177 - "src/image/pipeline #1177"
Cohesion: 0.24
Nodes (8): main(), read_f32(), write_f32(), qi21_condition(), qi21_initial_latent(), qi21_parameters_text(), qi21_picture_to_unit(), tensor_mean()

### Community 1178 - "src/kernels/cuda #1178"
Cohesion: 0.15
Nodes (13): NibGgufArgs, bad, d, d_stride, dev, down16, first, gu (+5 more)

### Community 1179 - "src/kernels/cuda #1179"
Cohesion: 0.15
Nodes (11): Q4KTraits, BPI, DIV, KBY, T, TYPE, W, aux (+3 more)

### Community 1180 - "src/kernels/decode_cluster_parity.cpp #1180"
Cohesion: 0.15
Nodes (13): Pattern, kAllEqual, kAllNaN, kAscending, kDenormal, kDescending, kFewValues, kInfs (+5 more)

### Community 1181 - "src/kernels/pdl_parity.cpp #1181"
Cohesion: 0.15
Nodes (13): Bufs, q, q2, x0, y1, y2, y3, y4 (+5 more)

### Community 1182 - "src/kernels/qsa_two_pass_parity.cpp #1182"
Cohesion: 0.15
Nodes (13): Case, ctx, kind, queries, time, Kind, kDup, kIndexer (+5 more)

### Community 1183 - "src/poly/cpu_experts.cpp #1183"
Cohesion: 0.15
Nodes (12): ActFn, DotFn, Rows, act, act_blck, act_block, act_type, blck (+4 more)

### Community 1184 - "src/poly/engine.hpp #1184"
Cohesion: 0.15
Nodes (13): sme_can_dequant(), Engine::parse_sme_prefill_env(), Engine::read_sme_prefill_env(), Engine::sme_prefill_eligible_for(), SmePrefillEnv, auto_mode, enabled, fp32 (+5 more)

### Community 1185 - "src/poly/prefill_q8_gemm.cu #1185"
Cohesion: 0.18
Nodes (12): ck(), cs(), ensure_q8p_swiglu_smem(), from_q8_0(), mmvq_swiglu_q8_1(), q8_planes_bytes(), repack_q8_0_to_planes(), repack_q8_0_to_planes_inplace() (+4 more)

### Community 1186 - "src/poly/qwen4_loop.hpp #1186"
Cohesion: 0.35
Nodes (4): JsonParser, depth_, kMaxDepth, p_

### Community 1187 - "src/program/generate.cpp #1187"
Cohesion: 0.15
Nodes (12): PGroup, active, forced, hbase, inflight, pos, rows, S (+4 more)

### Community 1188 - "src/qwen35/q36_engine.cu #1188"
Cohesion: 0.23
Nodes (7): Ckpt, buf, pos, rdelta, Pin, n, p

### Community 1189 - "sycl/include/dpct #1189"
Cohesion: 0.17
Nodes (6): __buffer, __buf, _M_ptr, __roi_2d_index_functor, _num_cols, _row_stride

### Community 1190 - "sycl/include/dpct #1190"
Cohesion: 0.19
Nodes (3): optimize_info, _deps, _matrix_handle

### Community 1191 - "sycl/include/strata #1191"
Cohesion: 0.15
Nodes (13): TokenGraph, calls, captured, exec, flushes, ms_pool, ms_wait, n_layers (+5 more)

### Community 1192 - "sycl/include/strata #1192"
Cohesion: 0.15
Nodes (12): TokenHits, blob, cache_base, d_count, d_dst, d_res, d_slot, hit_out (+4 more)

### Community 1193 - "sycl/include/strata #1193"
Cohesion: 0.15
Nodes (13): SamplerParams, counter, greedy, min_keep, min_p, penalty_freq, penalty_last_n, penalty_present (+5 more)

### Community 1194 - "sycl/src/core #1194"
Cohesion: 0.18
Nodes (10): dev_queues(), DevQ, dev, q, is_copy_engine_queue(), load_ze(), make_copy_engine_queue(), ZeFns (+2 more)

### Community 1195 - "sycl/src/program #1195"
Cohesion: 0.17
Nodes (11): PcieAuto, acc_jobs, acc_ms, acc_win, blob_bytes, kPoolFactor, link_gbps, mark_jobs (+3 more)

### Community 1196 - "tests/cuda/prefill_expert_paths_bench.cpp #1196"
Cohesion: 0.15
Nodes (12): compare(), Err, rms, worst, PathRow, err, first_ms, name (+4 more)

### Community 1197 - "tests/cuda/prefill_expert_paths_bench.cpp #1197"
Cohesion: 0.15
Nodes (10): FusedBase, FusedPath, ha, ids, ng, rows, scratch, src_ (+2 more)

### Community 1198 - "tests/hip/prefill_wmma_gemm_parity.cpp #1198"
Cohesion: 0.15
Nodes (13): MismatchRecord, beta, col, delta, dtype, got, is_padding, K (+5 more)

### Community 1199 - "tests/platform/aux_cpus_test.cpp #1199"
Cohesion: 0.27
Nodes (9): cpus(), main(), mask_of(), smt(), test_derive(), test_live(), test_parse(), tid_of_self() (+1 more)

### Community 1200 - "tests/prefill/bench_blob_layout.hpp #1200"
Cohesion: 0.19
Nodes (12): BlockLayout, bytes, scale, type, values, is_scale(), layout_of(), perturb_offset() (+4 more)

### Community 1201 - "third_party/strata-llama/ggml #1201"
Cohesion: 0.15
Nodes (13): deduce_memcpy_direction(), get_pointer_attribute(), memcpy_direction, automatic, device_to_device, device_to_host, host_to_device, host_to_host (+5 more)

### Community 1203 - "third_party/strata-llama/src #1203"
Cohesion: 0.17
Nodes (9): llm_graph_input_msa, bias, blk, cell_blk, local, mctx, pos_mask, pos_slot_f (+1 more)

### Community 1204 - "third_party/strata-llama/tools #1204"
Cohesion: 0.15
Nodes (13): clip_seanet, conv_in_b, conv_in_w, conv_out_b, conv_out_w, stage, res_conv1_b, res_conv1_w (+5 more)

### Community 1205 - "third_party/strata-llama/vendor #1205"
Cohesion: 0.26
Nodes (12): XXH3_initCustomSecret_avx2(), XXH3_initCustomSecret_avx512(), XXH3_initCustomSecret_sse2(), XXH64_avalanche(), XXH64_digest(), XXH64_endian_align(), XXH64_finalize(), XXH64_hashFromCanonical() (+4 more)

### Community 1206 - "sycl/include/dpct #1206"
Cohesion: 0.18
Nodes (6): convolution_desc, _dilates, _group_count, _math_mode, _paddings, _strides

### Community 1207 - "third_party/strata-llama/ggml #1207"
Cohesion: 0.24
Nodes (4): no_quantize_q8_1, quantize_and_reorder_q8_1_soa, quantize_q8_1, quantize_q8_1_impl()

### Community 1208 - "tests/cuda/prefill_expert_paths_bench.cpp #1208"
Cohesion: 0.18
Nodes (4): FusedFlash, kMaxB, FusedQ36, kMaxB

### Community 1209 - "metal/src/engine #1209"
Cohesion: 0.27
Nodes (9): d_qk(), embed_type_supported(), gu_qk(), iq_row_bytes(), iq_supported(), is_iq(), is_tq(), native_expert_layout() (+1 more)

### Community 1210 - "include/strata/core #1210"
Cohesion: 0.20
Nodes (10): compute_pe128_scores(), MoeWavePlan, cold_waves, pinned_residents, total_active, total_misses, wave0_residents, plan_moe_waves() (+2 more)

### Community 1211 - "include/strata/prefill #1211"
Cohesion: 0.20
Nodes (9): gp100_fp16_rule(), Gp100PromptInputs, all_cc60, env, mmq_ws, nibble, peer_device, peer_device_requested() (+1 more)

### Community 1212 - "include/strata/quant #1212"
Cohesion: 0.17
Nodes (12): Caps, avx, avx2, avx512, avx512_vbmi, avx512_vnni, avx_vnni, bmi2 (+4 more)

### Community 1213 - "sycl/include/dpct #1213"
Cohesion: 0.27
Nodes (5): joint_matrix, matrix, matrix_accessor, num_elements, x

### Community 1214 - "third_party/strata-llama/vendor #1214"
Cohesion: 0.17
Nodes (4): invalid_iterator, other_error, out_of_range, type_error

### Community 1215 - "metal/src/engine #1215"
Cohesion: 0.27
Nodes (10): ple_conv_kw_elems(), ple_conv_kw_narrow(), ple_conv_kw_plan(), PleConvKw, file_f16, narrow_bf16, narrow_f32, unsupported (+2 more)

### Community 1216 - "metal/src/moe_tiles.h #1216"
Cohesion: 0.30
Nodes (10): dn2_tile(), gu2_tile(), moe_grid_x(), MoeTile, name, tn, check(), main() (+2 more)

### Community 1217 - "metal/src/poly #1217"
Cohesion: 0.17
Nodes (12): QArgs, count, every, kind, ni, no, offset, p (+4 more)

### Community 1218 - "metal/src/poly #1218"
Cohesion: 0.17
Nodes (12): QArgs, count, every, kind, ni, no, offset, p (+4 more)

### Community 1219 - "src/core/dflash2.cpp #1219"
Cohesion: 0.17
Nodes (12): Dflash2Drafter::CtxBatch, ev, fcy, h_logd, h_logq, kB, kc, pos (+4 more)

### Community 1220 - "src/core/verify.cpp #1220"
Cohesion: 0.17
Nodes (12): TraceEv, a, aux, b, flag, layer, seq, step (+4 more)

### Community 1221 - "src/hy4flash/metal #1221"
Cohesion: 0.27
Nodes (9): hy4_fnv(), hy4_fp_hex(), hy4_mkdirs(), hy4_rm_dir(), hy4_spill_clean_dead(), hy4_spill_fp(), hy4_spill_root(), main() (+1 more)

### Community 1222 - "src/image/png #1222"
Cohesion: 0.35
Nodes (8): chunk(), crc_table(), main(), png_adler32(), png_crc32(), png_encode(), png_write_file(), put32()

### Community 1223 - "src/image/te #1223"
Cohesion: 0.17
Nodes (12): Layer, attn_norm, down, ffn_norm, gate, k, k_norm, o (+4 more)

### Community 1224 - "src/kernels/batch_rows_parity.cpp #1224"
Cohesion: 0.47
Nodes (9): attn_case(), ck(), down(), f2h(), gdn_case(), main(), report(), scores_case() (+1 more)

### Community 1225 - "src/kernels/cuda #1225"
Cohesion: 0.17
Nodes (11): W, dw, v, W, dw, ls, v, W (+3 more)

### Community 1226 - "src/kernels/cuda #1226"
Cohesion: 0.17
Nodes (5): Q81One, DB, __forceinline__, QB, x

### Community 1227 - "src/ngram/ple_reader.cpp #1227"
Cohesion: 0.17
Nodes (11): Job, issued_us, keepalive, length, offset, ticket, uses, Use (+3 more)

### Community 1228 - "src/poly/dflash2_poly.hpp #1228"
Cohesion: 0.17
Nodes (11): DFlash2DrawContext, anchor, counter, n_drafts, pos, q_ids, q_p, seed (+3 more)

### Community 1229 - "src/poly/ggml_cuda_host.cu #1229"
Cohesion: 0.17
Nodes (7): CachingPool, Buf, p, size, used, bufs, mu

### Community 1230 - "src/poly/guesses_test.cpp #1230"
Cohesion: 0.21
Nodes (11): Cases, after_ask, after_cold, after_round, after_stretch, dear_rate, cases(), steady (+3 more)

### Community 1231 - "src/poly/inkling2_kernels.hpp #1231"
Cohesion: 0.17
Nodes (12): InkConv, a, acc, dyn, keep, mode, norm, out (+4 more)

### Community 1232 - "src/poly/mmq_own.cu #1232"
Cohesion: 0.17
Nodes (11): Ctx, blas, bounds, bounds_host, dq, dq_halves, own_blas, own_dq (+3 more)

### Community 1233 - "src/poly/qwen4_loop.hpp #1233"
Cohesion: 0.30
Nodes (7): bf16_to_f32_scalar(), f16_to_f32_scalar(), f32_to_bf16_rne(), load_qwen4_loop_adapter(), load_qwen4_loop_config(), read_text_file(), resolve_qwen4_loop_paths()

### Community 1234 - "src/poly/sparse_logits.hpp #1234"
Cohesion: 0.17
Nodes (11): SparseRecord, logsumexp, pos, tail_mass, target_logp, target_token_id, token_id, topk_ids (+3 more)

### Community 1235 - "src/poly/wide_cap_test.cpp #1235"
Cohesion: 0.38
Nodes (10): full(), main(), raise_to(), test_acceptance_fall_and_hold(), test_answer_start(), test_cold_spike(), test_inactive(), test_partial_window() (+2 more)

### Community 1236 - "src/poly/win_direct_io.cpp #1236"
Cohesion: 0.17
Nodes (8): Pending, buffer, length, offset, tag, WinReq, ov, tag

### Community 1237 - "src/prefill/gdn_harness.cu #1237"
Cohesion: 0.17
Nodes (11): RunOut, eligible, fallback_calls, logged, ms_conv, ms_gates, ms_rec, path (+3 more)

### Community 1238 - "src/spec/suffix_drafter_test.cpp #1238"
Cohesion: 0.26
Nodes (10): check(), main(), read_ids(), Sim, accepted, proposals, steps, tokens (+2 more)

### Community 1239 - "src/split/src #1239"
Cohesion: 0.24
Nodes (7): arch_tested(), selftest_decide(), SelftestDecision, lines, ok, run, main()

### Community 1240 - "src/split/tools #1240"
Cohesion: 0.36
Nodes (10): check(), choice(), choice_refused(), fail(), ggml_corr_dim(), ggml_corr_dims(), ggml_ramp(), ggml_theta() (+2 more)

### Community 1241 - "sycl/include/dpct #1241"
Cohesion: 0.21
Nodes (6): catch_batch_error(), catch_batch_error_f(), get_type_combination_id(), lib_data_traits, lib_data_traits<sycl::vec<T, 2>>, lib_data_traits_t

### Community 1242 - "sycl/include/strata #1242"
Cohesion: 0.27
Nodes (10): owned_prompt_mib(), pick_kv_resident(), ShortCache, chunk, reserve_mib, slots, size_short_cache(), slots_with_own_chunk() (+2 more)

### Community 1243 - "sycl/src/core #1243"
Cohesion: 0.21
Nodes (11): uma_meminfo_line(), uma_override(), uma_room(), device_free_bytes(), device_unified_memory(), own_drm_local_bytes(), uma_free_bytes(), uma_headroom_bytes() (+3 more)

### Community 1244 - "sycl/src/core #1244"
Cohesion: 0.18
Nodes (7): count_expert_routes(), RoutingAudit, layers, output, queue, snapshots, words

### Community 1245 - "sycl/src/core #1245"
Cohesion: 0.17
Nodes (12): TraceEv, a, aux, b, flag, layer, seq, step (+4 more)

### Community 1246 - "sycl/src/kernels #1246"
Cohesion: 0.17
Nodes (12): Args, alias, dx, K, M, MTILES, N, NTILES (+4 more)

### Community 1247 - "tests/cuda/prefill_expert_paths_bench.cpp #1247"
Cohesion: 0.17
Nodes (12): MmqPath, bounds, ctx, db, grp_d, grp_gu, gub, hq (+4 more)

### Community 1248 - "tests/cuda/prefill_fused_q36_test.cpp #1248"
Cohesion: 0.20
Nodes (9): fill_matrix(), Geo, bytes, d_row, down_off, gu_row, up_off, make_blob() (+1 more)

### Community 1249 - "tests/prefill/qsa_two_pass_test.cpp #1249"
Cohesion: 0.27
Nodes (10): Band, band(), again, cand, mode, down(), key(), kth() (+2 more)

### Community 1250 - "third_party/strata-llama/ggml #1250"
Cohesion: 0.24
Nodes (7): get_memory_size(), get_memory_size_by_sycl_api(), mem_api_int2str(), MemoryAPIType, MEMORY_API_TYPE_LEVEL_ZERO, MEMORY_API_TYPE_SYCL, query_free_memory_by_ze()

### Community 1251 - "third_party/strata-llama/src #1251"
Cohesion: 0.21
Nodes (5): llama_model_codeshell::build_arch_graph(), llama_model_codeshell::load_arch_hparams(), llama_model_codeshell::load_arch_tensors(), llama_model_codeshell, graph

### Community 1252 - "third_party/strata-llama/src #1252"
Cohesion: 0.17
Nodes (4): llama_model_eagle3::build_arch_graph(), llama_model_eagle3::graph<true>::build_inp_embd_enc(), llama_model_eagle3, graph

### Community 1253 - "third_party/strata-llama/src #1253"
Cohesion: 0.21
Nodes (5): llama_model_eurobert::build_arch_graph(), llama_model_eurobert::load_arch_hparams(), llama_model_eurobert::load_arch_tensors(), llama_model_eurobert, graph

### Community 1254 - "third_party/strata-llama/src #1254"
Cohesion: 0.21
Nodes (5): llama_model_internlm2::build_arch_graph(), llama_model_internlm2::load_arch_hparams(), llama_model_internlm2::load_arch_tensors(), llama_model_internlm2, graph

### Community 1255 - "third_party/strata-llama/src #1255"
Cohesion: 0.18
Nodes (6): llm_graph_input_la, hparams, inp_diag_decay, inp_k_decay, inp_q_decay, inp_slopes

### Community 1256 - "third_party/strata-llama/src #1256"
Cohesion: 0.17
Nodes (7): llama_model_minimax_m3, graph, msa_p, msa_params, blk, local, topk_blocks

### Community 1257 - "third_party/strata-llama/src #1257"
Cohesion: 0.21
Nodes (5): llama_model_pangu_embed, graph, llama_model_pangu_embed::build_arch_graph(), llama_model_pangu_embed::load_arch_hparams(), llama_model_pangu_embed::load_arch_tensors()

### Community 1258 - "third_party/strata-llama/src #1258"
Cohesion: 0.21
Nodes (5): llama_model_t5, graph, llama_model_t5::build_arch_graph(), llama_model_t5::load_arch_hparams(), llama_model_t5::load_arch_tensors()

### Community 1259 - "third_party/strata-llama/tools #1259"
Cohesion: 0.17
Nodes (12): upsample_block, conv_b, conv_w, dwconv_b, dwconv_w, gamma, norm_b, norm_w (+4 more)

### Community 1260 - "misc #1260"
Cohesion: 0.18
Nodes (5): cudaFuncSetAttribute(), cudaGraphInstantiate(), cudaInitDevice(), strata_device_get_attribute(), strata_host_alloc()

### Community 1261 - "include/strata/core #1261"
Cohesion: 0.29
Nodes (8): coupled_draft_cell(), coupled_draft_counter(), coupled_draft_env(), coupled_draft_state(), coupled_hist_len(), coupled_hist_start(), set_coupled_draft(), spec_prob_env()

### Community 1262 - "include/strata/core #1262"
Cohesion: 0.20
Nodes (7): Tensor, bytes, cols, dtype, name, off, rows

### Community 1263 - "include/strata/core #1263"
Cohesion: 0.18
Nodes (11): RingStats, cold_starts, ms_rebuild, ms_swap, rebuilds, requests, rows_missing, rows_rebuilt (+3 more)

### Community 1264 - "include/strata/core #1264"
Cohesion: 0.22
Nodes (8): build_lookahead_residual_input(), LookaheadPrediction, ahead, confidences, experts, layer, predict_router_topk_f32(), test_router_lookahead_v2()

### Community 1265 - "include/strata/core #1265"
Cohesion: 0.18
Nodes (4): LatestLookaheadMailbox, has_pending_, mu_, pending_

### Community 1266 - "include/strata/core #1266"
Cohesion: 0.24
Nodes (4): SlotProjState, active_key, cancelled, proj_ready

### Community 1267 - "include/strata/core #1267"
Cohesion: 0.18
Nodes (11): SsdSchedulerStats, bytes_read, demand_completed, demand_submitted, io_errors, prefetch_chunks, prefetch_completed, prefetch_dropped (+3 more)

### Community 1268 - "include/strata/kernels #1268"
Cohesion: 0.20
Nodes (6): Tr, k, q, t, vec_dot_type, traits()

### Community 1269 - "include/strata/prefill #1269"
Cohesion: 0.18
Nodes (6): Group, blob, first, j0, n, run()

### Community 1270 - "include/strata/qwen35 #1270"
Cohesion: 0.18
Nodes (10): Sampling, freq, last_n, min_p, present, repeat, seed, temperature (+2 more)

### Community 1271 - "metal/poly_tests/inkling_parity.cpp #1271"
Cohesion: 0.18
Nodes (11): AttnCase, at, batch, extent, fmt, name, nh, pos (+3 more)

### Community 1272 - "metal/poly_tests/qwen4_gr_fused_metal_test.cpp #1272"
Cohesion: 0.18
Nodes (11): CaseSpec, apply, down_wt, has_inject, inj_wt, n_embd, out_inj_nonnull, quant_out (+3 more)

### Community 1273 - "metal/src/engine #1273"
Cohesion: 0.27
Nodes (4): native_mmvq_weight_bytes(), native_q8_1_bytes(), native_q8_1_il_bytes(), validate_shape()

### Community 1274 - "metal/src/poly #1274"
Cohesion: 0.27
Nodes (8): q4_ep_block_sum_128(), q4_ep_sig(), q4_moe_combine_gr_write_kernel(), q4_router_plus_shgate_kernel(), Q4EpilogueArgs, n, p, tap_stride

### Community 1275 - "metal/src/poly #1275"
Cohesion: 0.18
Nodes (11): GuSituArgs, beta, count, every, lb, n_ff, ni, offset_g (+3 more)

### Community 1276 - "metal/src/poly #1276"
Cohesion: 0.18
Nodes (6): dot_iq2_s, dot_iq2_xs, dot_iq2_xxs, dot_iq3_xxs, signed_grid8(), signed_grid8_v4()

### Community 1277 - "src/poly/q35_scratch_arena_test.cpp #1277"
Cohesion: 0.42
Nodes (8): plan, check_empty_and_overflow(), check_family(), check_tiel_and_random_layouts(), check_unused_combined_size(), expect_overflow(), main(), require()

### Community 1278 - "metal/tests/gemv_parity.cpp #1278"
Cohesion: 0.18
Nodes (10): Cfg, K, L, cfg_ok(), R, S, kname(), rows_per_tg() (+2 more)

### Community 1279 - "metal/tests/gr2_parity.cpp #1279"
Cohesion: 0.18
Nodes (11): GrArgs3, apply, comb, eps, hc, hc_lr, n_embd, n_tok (+3 more)

### Community 1280 - "metal/tests/token_chain.cpp #1280"
Cohesion: 0.18
Nodes (11): GrArgs3, apply, comb, eps, hc, hc_lr, n_embd, n_tok (+3 more)

### Community 1281 - "src/core/weights.cpp #1281"
Cohesion: 0.18
Nodes (11): Conv, Bf16High, Copy, ToF16, WidenF16, Seg, conv, dst_bytes (+3 more)

### Community 1282 - "src/hy4flash/metal #1282"
Cohesion: 0.18
Nodes (10): SpecCfg, adaptive, check, cut, debug, early_cut, K, rv (+2 more)

### Community 1283 - "src/hy4flash/metal #1283"
Cohesion: 0.20
Nodes (6): Entry, bytes, hw, path, seq, tok

### Community 1284 - "src/hy4flash/run #1284"
Cohesion: 0.18
Nodes (10): FastConsts, cb125, ctrl125, ctrl3, ctrl5, effidx, idx4, perm125 (+2 more)

### Community 1285 - "src/hy4flash/run #1285"
Cohesion: 0.20
Nodes (9): Ent, body_bytes, dn, dn_off, gu, fnv(), rnd(), rndf() (+1 more)

### Community 1286 - "src/hy4flash/run #1286"
Cohesion: 0.18
Nodes (11): Fmt, FMT_F32, FMT_Q8ROW, FMT_S1_25, FMT_S1_5, FMT_S2, FMT_S3, FMT_S4 (+3 more)

### Community 1287 - "src/image/vae #1287"
Cohesion: 0.18
Nodes (8): Pool, Blk, n, p, used, blks, live, peak

### Community 1288 - "src/kernels/cuda #1288"
Cohesion: 0.20
Nodes (11): gemm_iq_i8_grouped(), gemm_iq_i8_takes(), i8m_card(), i8m_gfx1010(), i8m_type(), I8mCard, arch, on (+3 more)

### Community 1289 - "src/kernels/cuda #1289"
Cohesion: 0.20
Nodes (11): gdn_q8_1_store(), GdnQ81, ds, qs, step_body(), StepShared, red_kv, red_o (+3 more)

### Community 1290 - "src/kernels/native_dense_types_parity.cpp #1290"
Cohesion: 0.22
Nodes (8): Case, n_in, name, t, main(), make_weights(), rel(), run()

### Community 1291 - "src/kernels/quantize_act_parity.cpp #1291"
Cohesion: 0.29
Nodes (9): check(), f16_bits_to_f32(), f32_to_f16_bits(), main(), nearest_int_host(), reference_q8_0(), reference_q8_K(), run_case() (+1 more)

### Community 1292 - "src/kernels/route_prior_parity.cu #1292"
Cohesion: 0.20
Nodes (8): check(), ck(), main(), reference(), Row, logits, name, rankable

### Community 1293 - "src/kernels/spec_verify_parity.cpp #1293"
Cohesion: 0.20
Nodes (8): chain_list(), check(), host_philox_uniform(), main(), PList, id, p, pf

### Community 1294 - "src/poly/engine.hpp #1294"
Cohesion: 0.18
Nodes (11): Engine::kv_ceilings(), StageKvCeiling, coordinated_tokens, device, hi_layer, kv_bytes_for_coord, lo_layer, max_tokens (+3 more)

### Community 1295 - "src/poly/sink_attend_test.cu #1295"
Cohesion: 0.18
Nodes (10): Buffers, blas, k, out, q, score, score_n, sinks (+2 more)

### Community 1296 - "src/poly/sparse_logits.hpp #1296"
Cohesion: 0.18
Nodes (11): SparseHeader, eval_start_pos, flags, header_bytes, magic, n_records, n_vocab, record_bytes (+3 more)

### Community 1297 - "src/prefill/kernels.cu #1297"
Cohesion: 0.18
Nodes (11): gw_f4, GwChunk, b, g, k0, k1, q0, q1 (+3 more)

### Community 1298 - "src/split/src #1298"
Cohesion: 0.18
Nodes (10): RowGroup, count, n, s0, RowSegs, groups, order, r0 (+2 more)

### Community 1299 - "src/split/src #1299"
Cohesion: 0.18
Nodes (11): Kind, ADD, GADD, OUT, PACK, PASS, SEND, SIGNAL (+3 more)

### Community 1300 - "sycl/include/dpct #1300"
Cohesion: 0.22
Nodes (4): image_channel_data_type, fp, signed_int, unsigned_int

### Community 1301 - "sycl/include/dpct #1301"
Cohesion: 0.20
Nodes (4): args_selector<n_nondefault_params, n_default_params, R(Ts...)>, args_buffer, kernel_params, params_num

### Community 1302 - "sycl/include/strata #1302"
Cohesion: 0.24
Nodes (6): device_is_lost(), device_lost_flag(), is_device_lost(), mark_device_lost(), check(), main()

### Community 1303 - "sycl/include/strata #1303"
Cohesion: 0.18
Nodes (11): RingStats, cold_starts, ms_rebuild, ms_swap, rebuilds, requests, rows_missing, rows_rebuilt (+3 more)

### Community 1304 - "sycl/include/strata #1304"
Cohesion: 0.20
Nodes (8): SessionLoopScratch, parts_bytes, pinned, pinned_core, probe, y_miss, SessionLoopScratch::free(), SessionLoopScratch::init()

### Community 1305 - "sycl/src/core #1305"
Cohesion: 0.18
Nodes (11): Conv, Bf16High, Copy, ToF16, WidenF16, Seg, conv, dst_bytes (+3 more)

### Community 1306 - "sycl/src/prefill #1306"
Cohesion: 0.18
Nodes (11): Batch, count, experts, Expert, down, gate, hidden, output (+3 more)

### Community 1307 - "sycl/src/prefill #1307"
Cohesion: 0.18
Nodes (11): Cfg, BM, BN, KS, MT, NSG, NT, SG (+3 more)

### Community 1308 - "tests/cuda/prefill_fused_iq_test.cpp #1308"
Cohesion: 0.18
Nodes (10): MmqBufs, bounds, dm, grp_d, grp_gu, gu, h, hq (+2 more)

### Community 1309 - "tests/cuda/prefill_fused_q36_test.cpp #1309"
Cohesion: 0.18
Nodes (10): MmqBufs, bounds, dm, grp_d, grp_gu, gu, h, hq (+2 more)

### Community 1310 - "tests/hip/intrinsics.cpp #1310"
Cohesion: 0.33
Nodes (9): byte_perm_probe(), byte_perm_reference(), byte_sub_reference(), dp4a_reference(), intrinsic_probe(), main(), not_equal_reference(), signed_byte() (+1 more)

### Community 1311 - "third_party/strata-llama/include #1311"
Cohesion: 0.18
Nodes (10): ggml_set_param(), llama_opt_param_filter, llama_opt_params, get_opt_pars, get_opt_pars_ud, n_ctx_train, optimizer_type, param_filter (+2 more)

### Community 1312 - "third_party/strata-llama/src #1312"
Cohesion: 0.24
Nodes (7): llama_model_kv_override_type, LLAMA_KV_OVERRIDE_TYPE_BOOL, LLAMA_KV_OVERRIDE_TYPE_FLOAT, LLAMA_KV_OVERRIDE_TYPE_INT, LLAMA_KV_OVERRIDE_TYPE_STR, GKV, GKV_Base

### Community 1313 - "third_party/strata-llama/src #1313"
Cohesion: 0.18
Nodes (11): llama_gretype, LLAMA_GRETYPE_ALT, LLAMA_GRETYPE_CHAR, LLAMA_GRETYPE_CHAR_ALT, LLAMA_GRETYPE_CHAR_ANY, LLAMA_GRETYPE_CHAR_NOT, LLAMA_GRETYPE_CHAR_RNG_UPPER, LLAMA_GRETYPE_END (+3 more)

### Community 1314 - "third_party/strata-llama/src #1314"
Cohesion: 0.18
Nodes (11): llm_ffn_op_type, LLM_FFN_GEGLU, LLM_FFN_GELU, LLM_FFN_NONE, LLM_FFN_REGLU, LLM_FFN_RELU, LLM_FFN_RELU_SQR, LLM_FFN_SILU (+3 more)

### Community 1315 - "third_party/strata-llama/src #1315"
Cohesion: 0.18
Nodes (11): llama_layer_nextn, eh_proj, eh_proj_in_s, eh_proj_s, embed_tokens, enorm, hnorm, shared_head_head (+3 more)

### Community 1316 - "third_party/strata-llama/src #1316"
Cohesion: 0.24
Nodes (4): llama_model_clip::build_arch_graph(), llama_model_clip::load_arch_hparams(), llama_model_clip::load_arch_tensors(), llama_model_clip

### Community 1317 - "third_party/strata-llama/src #1317"
Cohesion: 0.24
Nodes (4): llama_model_jina_bert_v3::build_arch_graph(), llama_model_jina_bert_v3::load_arch_hparams(), llama_model_jina_bert_v3::load_arch_tensors(), llama_model_jina_bert_v3

### Community 1318 - "third_party/strata-llama/src #1318"
Cohesion: 0.24
Nodes (4): llama_model_t5encoder, llama_model_t5encoder::build_arch_graph(), llama_model_t5encoder::load_arch_hparams(), llama_model_t5encoder::load_arch_tensors()

### Community 1319 - "third_party/strata-llama/tools #1319"
Cohesion: 0.18
Nodes (11): mtmd_gen_out, audio, codes, embd, feats, is_eos, n_codes, n_feats (+3 more)

### Community 1320 - "sycl/include/dpct #1320"
Cohesion: 0.20
Nodes (9): mem_access_desc, flags, location, mem_location, id, type, mem_prop, location (+1 more)

### Community 1321 - "third_party/strata-llama/vendor #1321"
Cohesion: 0.20
Nodes (9): tagWAVEHDR, dwBufferLength, dwBytesRecorded, dwFlags, dwLoops, dwUser, lpData, lpNext (+1 more)

### Community 1322 - "sycl/include/dpct #1322"
Cohesion: 0.24
Nodes (3): is_iterator, is_iterator<
    Iter,
    typename std::enable_if<
        !std::is_void<typename Iter::iterator_category>::value, void>::type>, is_iterator<T *>

### Community 1323 - "include/strata/core #1323"
Cohesion: 0.20
Nodes (10): SessionRope, attn_factor, beta_fast, beta_slow, ext_factor, factor, freq_base, freq_scale (+2 more)

### Community 1324 - "include/strata/core #1324"
Cohesion: 0.29
Nodes (4): LayerView, table_, need(), need()

### Community 1325 - "include/strata/kernels #1325"
Cohesion: 0.20
Nodes (10): MkMat, cadd, cgap, cw, nr, pitch, radd, rlo (+2 more)

### Community 1326 - "include/strata/kernels #1326"
Cohesion: 0.20
Nodes (9): QsaIndexerLayers, block_pos, dead, gamma, kMax, pooled, tail, tail_src (+1 more)

### Community 1327 - "include/strata/prefill #1327"
Cohesion: 0.20
Nodes (10): Why, kBand, kS120Kq, kS120Large, kS120Mid, kS120Small, kS121, kS86Kq (+2 more)

### Community 1328 - "include/strata/prefill #1328"
Cohesion: 0.42
Nodes (8): next_tail(), reuse_ok(), segment_tail(), tail_layout(), tail_need(), walk_chunk(), grid(), main()

### Community 1329 - "tests/prefill/timer_marks_test.cpp #1329"
Cohesion: 0.36
Nodes (7): timer_mark_repeats(), fold_totals(), main(), Mark, phase, t, record()

### Community 1330 - "include/strata/program #1330"
Cohesion: 0.20
Nodes (10): ParEx, entries, hits, jobs_ms, misses, offload, pcie, run_ms (+2 more)

### Community 1331 - "src/qwen35/sampling_test.cpp #1331"
Cohesion: 0.29
Nodes (6): apply_penalties(), penalty_history_start(), check(), main(), old_penalties(), same_bits()

### Community 1332 - "src/poly/guesses.hpp #1332"
Cohesion: 0.20
Nodes (6): Gate, ms, pays, rounds, seen, tokens

### Community 1333 - "metal/src/engine #1333"
Cohesion: 0.20
Nodes (10): PgMm, d_row, d_stride, down_off, gate_off, gu_row, gu_stride, n_embd (+2 more)

### Community 1334 - "metal/src/poly #1334"
Cohesion: 0.20
Nodes (10): CtxBatch, fcy, hctx, kB, kc, pos, rt, vc (+2 more)

### Community 1335 - "metal/src/poly #1335"
Cohesion: 0.20
Nodes (6): dq_store(), DqStore, buf, bytes, mu, retired

### Community 1336 - "metal/tests/moe_mm_parity.cpp #1336"
Cohesion: 0.20
Nodes (10): MmArgs, d_row, d_stride, down_off, gate_off, gu_row, gu_stride, n_embd (+2 more)

### Community 1337 - "metal/tests/prompt_chain.cpp #1337"
Cohesion: 0.20
Nodes (10): MmArgs, d_row, d_stride, down_off, gate_off, gu_row, gu_stride, n_embd (+2 more)

### Community 1338 - "src/core/verify.cpp #1338"
Cohesion: 0.22
Nodes (7): route_resident_cfg(), RouteResidentCfg, blocks, hi, lo, margin, mu

### Community 1339 - "src/hy4flash/metal #1339"
Cohesion: 0.20
Nodes (10): SampleOpts, freq, last_n, min_p, pres, rep, seed, temperature (+2 more)

### Community 1340 - "src/hy4flash/run #1340"
Cohesion: 0.20
Nodes (9): FastConsts2, cb_hi, cb_lo, ctl125, effidx, hsidx, mul125, oddmask (+1 more)

### Community 1341 - "src/image/dit #1341"
Cohesion: 0.20
Nodes (10): Block, down, fused, gate_up, k, nk, nq, out (+2 more)

### Community 1342 - "src/kernels/cpu #1342"
Cohesion: 0.20
Nodes (10): Case, act, ap, d, n, q, rb, rows (+2 more)

### Community 1343 - "src/kernels/cuda #1343"
Cohesion: 0.31
Nodes (10): i8_d_type(), i8_env_int(), i8_gu_type(), i8_smem_bytes(), i8_smem_limit(), i8_tile8_type(), i8h_type(), native_expert_i8() (+2 more)

### Community 1344 - "src/kernels/dequant_wide_parity.cpp #1344"
Cohesion: 0.20
Nodes (8): ck(), f2h(), main(), make_blocks(), Type, block_bytes, id, name

### Community 1345 - "src/kernels/hip #1345"
Cohesion: 0.20
Nodes (10): HipSplit<14>, __forceinline__, has_grid, ipb, qk, step, W, d (+2 more)

### Community 1346 - "src/kernels/hip #1346"
Cohesion: 0.20
Nodes (10): HipSplit<18>, __forceinline__, has_grid, ipb, qk, step, W, d (+2 more)

### Community 1347 - "src/kernels/hip #1347"
Cohesion: 0.20
Nodes (9): HipSplit<8>, __forceinline__, has_grid, ipb, qk, step, W, d (+1 more)

### Community 1348 - "src/poly/conv_disk_writer.hpp #1348"
Cohesion: 0.20
Nodes (10): Stats, dedup_inflight, dedup_saved, dropped_full, dropped_too_large, errors, queued, skipped_space (+2 more)

### Community 1349 - "src/poly/conversation_disk_store.cpp #1349"
Cohesion: 0.20
Nodes (10): DiskConversationStore::Job, block_keys, check_keys, est_bytes, held, key, name, pre_held (+2 more)

### Community 1350 - "src/poly/ctrl_fast_test.cu #1350"
Cohesion: 0.38
Nodes (7): bf16_round(), ck(), main(), randf(), run_case(), up(), ink_set_fast_ctrl()

### Community 1351 - "src/poly/dflash2_poly.cu #1351"
Cohesion: 0.20
Nodes (10): CtxBatch, fcy, hctx, kB, kc, pos, rt, vc (+2 more)

### Community 1352 - "src/poly/draft_race_test.cpp #1352"
Cohesion: 0.27
Nodes (7): main(), run_once(), Seen, draft_calls, guesses, probs, state

### Community 1353 - "src/poly/engine.hpp #1353"
Cohesion: 0.20
Nodes (9): Engine::post_cache_vram_breakdown(), PostCacheVramBreakdown, batch, dmtp, draft, extra, graphs, screen (+1 more)

### Community 1354 - "src/poly/engine.hpp #1354"
Cohesion: 0.20
Nodes (10): kv_fmt_name(), KvFmt, kAuto, kFp16, kFp8, kInt8, kInt8K, kNvfp4 (+2 more)

### Community 1355 - "src/poly/inkling2.cu #1355"
Cohesion: 0.20
Nodes (10): ClipJob, alpha, cache, dim, floor_, heads, rms, scale (+2 more)

### Community 1356 - "src/poly/sparse_logits.hpp #1356"
Cohesion: 0.29
Nodes (6): append_json_float(), format_sparse_record_jsonl(), get_u64_le(), put_u64_le(), sparse_record_bytes(), test_stpk_binary_roundtrip_and_jsonl()

### Community 1357 - "src/poly/spill.cpp #1357"
Cohesion: 0.22
Nodes (4): Writer, cv, jobs, m

### Community 1358 - "src/poly/split_elastic_test.cpp #1358"
Cohesion: 0.22
Nodes (6): base_split_opts(), expect(), main(), TempDir, path, write_synthetic_qwen4_split_mtp()

### Community 1359 - "src/prefill/gdn_rec_parity.cu #1359"
Cohesion: 0.27
Nodes (6): coherent_k(), fill_gates(), fill_gauss(), gauss(), StRng, s

### Community 1360 - "sycl/include/dpct #1360"
Cohesion: 0.24
Nodes (3): descriptor, _engine, _engine_stream

### Community 1361 - "sycl/include/dpct #1361"
Cohesion: 0.27
Nodes (5): enqueue_free(), fill(), free(), get_default_queue(), kernel_name

### Community 1362 - "sycl/include/dpct #1362"
Cohesion: 0.20
Nodes (10): reduction_op, amax, max, mean, min, mul, mul_no_zeros, norm1 (+2 more)

### Community 1363 - "sycl/include/dpct #1363"
Cohesion: 0.47
Nodes (8): __accum_local_atomics_iter(), __ceiling_div(), __clear_wglocal_histograms(), __histogram_general_local_atomics(), __histogram_general_private_global_atomics(), __histogram_general_registers_local_reduction(), __histogram_general_select_best(), __reduce_out_histograms()

### Community 1364 - "sycl/include/dpct #1364"
Cohesion: 0.20
Nodes (9): extend_max(), extend_max_sat(), extend_vmax2(), extend_vmax2_add(), extend_vmax2_sat(), extend_vmax4(), extend_vmax4_add(), extend_vmax4_sat() (+1 more)

### Community 1365 - "sycl/include/dpct #1365"
Cohesion: 0.20
Nodes (9): extend_min(), extend_min_sat(), extend_vmin2(), extend_vmin2_add(), extend_vmin2_sat(), extend_vmin4(), extend_vmin4_add(), extend_vmin4_sat() (+1 more)

### Community 1366 - "sycl/include/poly_compat #1366"
Cohesion: 0.20
Nodes (10): cudaDeviceAttr, cudaDevAttrCanUseHostPointerForRegisteredMem, cudaDevAttrClockRate, cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor, cudaDevAttrGlobalMemoryBusWidth, cudaDevAttrIntegrated, cudaDevAttrMemoryClockRate (+2 more)

### Community 1367 - "sycl/include/strata #1367"
Cohesion: 0.20
Nodes (3): GraphRegistry, graphs_, stream_

### Community 1368 - "sycl/src/kernels #1368"
Cohesion: 0.20
Nodes (10): SmemW, alpha, lsum, mrow, p, part, qmax, v (+2 more)

### Community 1369 - "sycl/src/kernels #1369"
Cohesion: 0.47
Nodes (7): check(), main(), nearest_int_host(), reference_q8_0(), reference_q8_K(), run_case(), run_case_k()

### Community 1370 - "sycl/src/prefill #1370"
Cohesion: 0.20
Nodes (5): HipLtDescriptors, a, b, c, op

### Community 1371 - "tests/cuda/prefill_fused_q36_test.cpp #1371"
Cohesion: 0.20
Nodes (8): quant32(), RefWork, dn, gu, h, h2, hq, xq

### Community 1372 - "tests/prefill/equal_cut_rule_test.cpp #1372"
Cohesion: 0.31
Nodes (9): cut_of(), Cutout, hi, last, lo, n, main(), old_equal_chunk() (+1 more)

### Community 1373 - "tests/prefill/routed_stream_test.cpp #1373"
Cohesion: 0.22
Nodes (5): Entry, e, job, l, SimOps

### Community 1374 - "third_party/strata-llama/src #1374"
Cohesion: 0.20
Nodes (9): llama_context_type, LLAMA_CONTEXT_TYPE_DEFAULT, LLAMA_CONTEXT_TYPE_MTP, llama_memory_params, ctx_type, mem_other, swa_full, type_k (+1 more)

### Community 1375 - "third_party/strata-llama/src #1375"
Cohesion: 0.20
Nodes (10): llama_layer_convnext, dw, dw_b, gamma, norm, norm_b, pw1, pw1_b (+2 more)

### Community 1376 - "third_party/strata-llama/tools #1376"
Cohesion: 0.20
Nodes (10): qf_block, qf_proj_img_pos, qf_proj_layers, qf_proj_linear_b, qf_proj_linear_w, qf_proj_norm_b, qf_proj_norm_w, qf_proj_post_norm_b (+2 more)

### Community 1377 - "src/quant/arm #1377"
Cohesion: 0.33
Nodes (5): dispatch_bias_neon(), dispatch_nt_neon(), gemv_tile_neon(), gemv_tile_neon_impl(), store_tile_rows_neon()

### Community 1379 - "include/strata/prefill #1379"
Cohesion: 0.25
Nodes (7): StagedGuard, bad, left, Step, kCheck, kTrust, kUnstaged

### Community 1380 - "include/strata/prefill #1380"
Cohesion: 0.42
Nodes (7): device_on(), g1103_on(), g11_on(), pair_on(), parse_switch(), main(), want_device()

### Community 1381 - "include/strata/prefill #1381"
Cohesion: 0.39
Nodes (5): staged_entry_layer(), staged_fo_decide(), staged_fo_off(), staged_fo_switch(), main()

### Community 1382 - "metal/kernels/rt_bench.metal #1382"
Cohesion: 0.39
Nodes (7): k_chain(), k_copy(), k_empty(), k_read(), k_read_chunk(), k_read_u4(), k_small()

### Community 1383 - "metal/poly_tests/qwen4_ple_embed_parity.cpp #1383"
Cohesion: 0.47
Nodes (6): dequant_row_ref(), main(), quantize_rows(), test_embed_type(), test_mmap_nocopy_lifecycle(), test_ple_type()

### Community 1384 - "metal/poly_tests/repack_parity.cpp #1384"
Cohesion: 0.31
Nodes (7): main(), quantize_q8_0(), spawn_expect_sigabrt(), test_mutual_exclusion(), test_planar_prefill_mmq_parity(), test_repack_bit_exact(), test_zero_extra_vram()

### Community 1387 - "metal/src/engine #1387"
Cohesion: 0.22
Nodes (9): PcHost, emb, err, ms, ms_emb, nT, ok, ple (+1 more)

### Community 1388 - "metal/src/poly #1388"
Cohesion: 0.22
Nodes (9): BasicArgs, count, eps, kind, n, p, rows, scale (+1 more)

### Community 1389 - "metal/src/poly #1389"
Cohesion: 0.36
Nodes (7): beside_program(), read_source(), block_source(), mm_source(), native_mmvq_ids_group(), quant_source(), to_half()

### Community 1390 - "metal/src/poly #1390"
Cohesion: 0.22
Nodes (9): GuSwigluArgs, count, every, n_ff, ni, offset_g, offset_u, p (+1 more)

### Community 1391 - "metal/src/poly #1391"
Cohesion: 0.22
Nodes (5): dot_iq2_xs_tg, dot_iq2_xxs_tg, dot_iq3_s_tg, dot_iq3_xxs_tg, signed_grid16_s4_i16()

### Community 1392 - "metal/tools/q36_host.py #1392"
Cohesion: 0.42
Nodes (7): body(), clean(), end(), main(), launch(), metal_type(), split_args()

### Community 1393 - "sycl/include/dpct #1393"
Cohesion: 0.28
Nodes (6): get_fd_of_peer_process(), get_mem_ipc_handle(), ipc_mem_handle_ext_t, handle, pid, open_mem_ipc_handle()

### Community 1394 - "misc #1394"
Cohesion: 0.28
Nodes (4): check(), RemoteExpertOpt::adapt(), RemoteExpertOpt::init(), RemoteExpertOpt::reduce()

### Community 1395 - "src/hy4flash/metal #1395"
Cohesion: 0.22
Nodes (9): MlaArgs, kmax, M, mode, NH, p0, ring, scale (+1 more)

### Community 1396 - "src/hy4flash/metal #1396"
Cohesion: 0.22
Nodes (9): MlaArgs, kmax, M, mode, NH, p0, ring, scale (+1 more)

### Community 1397 - "src/hy4flash/metal #1397"
Cohesion: 0.22
Nodes (9): MlaArgs, kmax, M, mode, NH, p0, ring, scale (+1 more)

### Community 1398 - "src/hy4flash/metal #1398"
Cohesion: 0.22
Nodes (9): Hdr, fp, fwd, hw, magic, n_layers, ntok, pad (+1 more)

### Community 1399 - "src/hy4flash/run #1399"
Cohesion: 0.22
Nodes (9): WFmt, F_F32, F_Q8ROW, F_S2, F_S3, F_S4, F_S5, F_S6 (+1 more)

### Community 1400 - "src/hy4flash/run #1400"
Cohesion: 0.22
Nodes (9): Case, chunk, gate, kcount, M, mode, name, P (+1 more)

### Community 1401 - "src/hy4flash/sycl #1401"
Cohesion: 0.22
Nodes (9): Fmt, FMT_F32, FMT_Q8ROW, FMT_S2, FMT_S3, FMT_S4, FMT_S5, FMT_S6 (+1 more)

### Community 1402 - "src/kernels/cpu #1402"
Cohesion: 0.36
Nodes (5): reduce4(), rows4(), rows8(), rows_t(), tq_rows_avx512()

### Community 1403 - "src/kernels/cuda #1403"
Cohesion: 0.28
Nodes (8): fused_gdn_ab(), fused_gdn_conv_l2(), fused_gdn_step_norm(), fused_gdn_step_norm_silu(), gdn_ab_kernel(), gdn_conv_l2_kernel(), gdn_step_norm_kernel(), step_norm()

### Community 1404 - "src/kernels/cuda #1404"
Cohesion: 0.22
Nodes (8): Split<10>, W, dm, m0, m1, q, s0, s1

### Community 1405 - "src/kernels/cvec_parity.cpp #1405"
Cohesion: 0.47
Nodes (6): check(), ck(), dalloc(), down(), main(), up()

### Community 1406 - "src/kernels/qsa_scores_parity.cpp #1406"
Cohesion: 0.22
Nodes (8): Case, ctx, mode, queries, time, check(), ck(), main()

### Community 1407 - "src/poly/dflash2_poly.cu #1407"
Cohesion: 0.28
Nodes (5): Df2PdlScope, prev_poly, PolyPdlScope, prev_poly, poly_pdl_scope()

### Community 1408 - "src/poly/engine.hpp #1408"
Cohesion: 0.22
Nodes (9): Ahead, arrived, e, here, il, kSlots, n, read (+1 more)

### Community 1409 - "src/poly/qwen4_kernels.hpp #1409"
Cohesion: 0.22
Nodes (9): Q4GdnSegs, first, kMax, n_segs, past, rows, snap_past, snap_state (+1 more)

### Community 1410 - "src/poly/qwen4_kernels.hpp #1410"
Cohesion: 0.22
Nodes (9): QsaSegSlot, idx_pool, idx_raw_ring, k_aux, k_primary, k_q8_shadow, v_aux, v_primary (+1 more)

### Community 1411 - "src/poly/shortconv_test.cu #1411"
Cohesion: 0.47
Nodes (6): check(), download(), host_conv(), main(), upload(), worst()

### Community 1412 - "src/poly/sparse_logits.hpp #1412"
Cohesion: 0.25
Nodes (4): SparseReader, f_, path_, row_buf_

### Community 1413 - "src/poly/sparse_logits.hpp #1413"
Cohesion: 0.25
Nodes (4): SparseWriter, f_, path_, row_buf_

### Community 1414 - "src/poly/win_direct_io.hpp #1414"
Cohesion: 0.22
Nodes (4): DirectAccessHint, kRandom, kSequential, next_pow2_at_least()

### Community 1415 - "src/prefill/gemm_w16_parity.cu #1415"
Cohesion: 0.22
Nodes (9): Shape, K, N, production, qt, what, Weight, dev (+1 more)

### Community 1416 - "src/prefill/moe_fused_iq.cu #1416"
Cohesion: 0.22
Nodes (8): Tables, tables(), cnt, fill, off, tiles, ts, tiles_at()

### Community 1417 - "src/prefill/prefill.cpp #1417"
Cohesion: 0.22
Nodes (9): I8Count, ent, ent_few, ent_i8, groups_i8, layers, layers_few, layers_i8 (+1 more)

### Community 1418 - "src/program/generate.cpp #1418"
Cohesion: 0.22
Nodes (9): ASwap, exchange, from, home, in, j, layer, out (+1 more)

### Community 1419 - "src/qwen35/q36_engine.cu #1419"
Cohesion: 0.25
Nodes (7): TierSnap, blob, hits, in, launch, misses, out

### Community 1420 - "sycl/poly_tests/mmq_test.cpp #1420"
Cohesion: 0.22
Nodes (8): Fmt, bytes, e8m0, half_at, name, qk, type, ue4m3

### Community 1421 - "sycl/poly_tests/mmvq_test.cpp #1421"
Cohesion: 0.22
Nodes (8): Fmt, bytes, e8m0, half_at, name, qk, type, ue4m3

### Community 1422 - "sycl/src/kernels #1422"
Cohesion: 0.22
Nodes (9): Smem2, alpha, kv, lsum, mrow, p, part, qmax (+1 more)

### Community 1423 - "sycl/src/prefill #1423"
Cohesion: 0.22
Nodes (8): dma_direct(), Job, bytes, e, from, gsrc, l, src

### Community 1424 - "tests/gdn/gdn_fixture.hpp #1424"
Cohesion: 0.22
Nodes (9): FixtureSpec, alt_beta, coherent_keys, gate_scale, seed, state, T, tiny_k (+1 more)

### Community 1425 - "third_party/strata-llama/ggml #1425"
Cohesion: 0.22
Nodes (4): __nv_fp8_e4m3, raw, __nv_fp8x2_e4m3, __nv_fp8x4_e4m3

### Community 1426 - "third_party/strata-llama/include #1426"
Cohesion: 0.22
Nodes (9): llama_vocab_type, LLAMA_VOCAB_TYPE_BPE, LLAMA_VOCAB_TYPE_NONE, LLAMA_VOCAB_TYPE_PLAMO2, LLAMA_VOCAB_TYPE_RWKV, LLAMA_VOCAB_TYPE_SPM, LLAMA_VOCAB_TYPE_TEST, LLAMA_VOCAB_TYPE_UGM (+1 more)

### Community 1428 - "include/strata/core #1428"
Cohesion: 0.25
Nodes (7): Config, gain_min, measure_windows, trial_skip, trial_windows, wait_frac_min, warmup_windows

### Community 1429 - "include/strata/kernels #1429"
Cohesion: 0.25
Nodes (7): NumaSplitPlan, cores, nodes, on, test, why, active_numa_split()

### Community 1430 - "include/strata/prefill #1430"
Cohesion: 0.43
Nodes (6): copy_event_due(), copy_event_entry(), copy_event_every_from(), copy_wait_dedupe_ok(), check(), main()

### Community 1431 - "include/strata/prefill #1431"
Cohesion: 0.25
Nodes (7): NativeGeom, d_row, d_type, down_off, gu_row, gu_type, up_off

### Community 1432 - "include/strata/prefill #1432"
Cohesion: 0.43
Nodes (5): floor_with_share(), plain_floor_off(), plain_takes_discrete_floor(), main(), main()

### Community 1433 - "third_party/strata-llama/src #1433"
Cohesion: 0.36
Nodes (5): llm_chat_apply_template(), llm_chat_detect_template(), llm_chat_template_from_str(), trim(), llama_chat_apply_template()

### Community 1434 - "metal/src/engine #1434"
Cohesion: 0.25
Nodes (8): PgPlan, dn_gx, gu_gx, n_blocks, n_ent, n_expert, tm, topk

### Community 1435 - "metal/src/gguf_lite.cpp #1435"
Cohesion: 0.29
Nodes (5): Reader, end, ok, p, scalar_num()

### Community 1436 - "metal/src/poly #1436"
Cohesion: 0.25
Nodes (8): GemmPrec, BF16, F16, F16_BF16, F32, mm_gemm(), mm_gemm_ex(), use_gemm_64()

### Community 1438 - "metal/tests/df2_bench.cpp #1438"
Cohesion: 0.25
Nodes (8): TapArgs, bo_stride, hc, inj_stride, n, out_off, out_stride, R_stride

### Community 1439 - "metal/tests/moe_mm_parity.cpp #1439"
Cohesion: 0.25
Nodes (8): MmPlanArgs, dn_gx, gu_gx, n_blocks, n_ent, n_expert, tm, topk

### Community 1440 - "metal/tests/prompt_chain.cpp #1440"
Cohesion: 0.25
Nodes (8): MmPlanArgs, dn_gx, gu_gx, n_blocks, n_ent, n_expert, tm, topk

### Community 1441 - "src/core/conversation_buffer_pool_test.cpp #1441"
Cohesion: 0.25
Nodes (3): aligned_2m(), aligned_free(), FakeOs

### Community 1442 - "src/core/conversation_ckpt_race_test.cpp #1442"
Cohesion: 0.25
Nodes (5): Session, bytes, dev, ss, want

### Community 1444 - "src/core/remote_experts.cpp #1444"
Cohesion: 0.25
Nodes (5): DeviceScope, failed_step, ok, previous, status

### Community 1445 - "src/hy4flash/run #1445"
Cohesion: 0.25
Nodes (8): DecCal, calibrated, cpu_exp_acc, cpu_ms_acc, gpu_exp_acc, gpu_ms_acc, samples, share

### Community 1446 - "src/kernels/cuda #1446"
Cohesion: 0.25
Nodes (7): Split<29>, W, delta, dw, g, sc0, sc1

### Community 1447 - "src/kernels/mmvq_il_parity.cpp #1447"
Cohesion: 0.25
Nodes (8): Case, block_bytes, block_elems, n_in, n_out, name, scale_at, type

### Community 1448 - "src/poly/conversation_disk_store.cpp #1448"
Cohesion: 0.25
Nodes (8): SectionKind, kSecBlockRefs, kSecBlockRows, kSecCheck, kSecIds, kSecLiveState, kSecState, kSecTailSpan

### Community 1449 - "src/poly/conversations_test.cpp #1449"
Cohesion: 0.25
Nodes (5): ChatT, due, e, kept, rng

### Community 1450 - "src/poly/dflash2_poly_test.cu #1450"
Cohesion: 0.32
Nodes (7): load_parity_case(), run_real_mode(), StTensor, bf16, name, shape, write_safetensors()

### Community 1451 - "src/poly/engine.hpp #1451"
Cohesion: 0.25
Nodes (8): PoolSize, at, bytes, first, hand, n, nprot, prot_max

### Community 1452 - "src/poly/engine.cpp #1452"
Cohesion: 0.25
Nodes (8): StepWayEntry, Arm, ms, n, backoff, calls, last_choice, way

### Community 1453 - "src/poly/prefill_slice_test.cpp #1453"
Cohesion: 0.61
Nodes (7): main(), require(), test_all_cached_multiples_of_64_and_adaptation(), test_disabled_default_is_legacy_byte_identical(), test_partial_cache_m4_never_shrinks_below_512(), test_simulated_clock_room_a_tpot_under_25ms(), test_weight_floor_guard_prevents_collapse()

### Community 1454 - "src/poly/sparse_logits_test.cpp #1454"
Cohesion: 0.46
Nodes (7): summarize_sparse_logits(), check(), main(), ref_log_softmax(), test_large_vocab_topk_and_conservation(), test_numerical_stability(), test_padded_inf_and_nan()

### Community 1455 - "src/poly/win_direct_io.hpp #1455"
Cohesion: 0.25
Nodes (8): DirectReadStats, bounce_bytes, bounce_pieces, direct_bytes, direct_pieces, fallback_bytes, total_bytes, unbuffered

### Community 1457 - "src/prefill/gemm_mxfp8.cuh #1457"
Cohesion: 0.25
Nodes (6): ShapeKey, k, ldc, m, n, ShapeKeyHash

### Community 1458 - "src/program/generate.cpp #1458"
Cohesion: 0.25
Nodes (8): Blk, b, ended, f, keep, n, nx, rd

### Community 1459 - "sycl/include/dpct #1459"
Cohesion: 0.25
Nodes (5): translate_key, flip_key, flip_sign, mask, shift

### Community 1460 - "sycl/include/strata #1460"
Cohesion: 0.25
Nodes (7): Tensor, bytes, cols, dtype, name, off, rows

### Community 1461 - "sycl/src/kernels #1461"
Cohesion: 0.25
Nodes (7): W, dw, ls, v, W, dw, v

### Community 1462 - "sycl/src/poly #1462"
Cohesion: 0.25
Nodes (8): W, d, dmin, hl, ib, scd, scm, v

### Community 1463 - "sycl/src/poly #1463"
Cohesion: 0.25
Nodes (8): W, dl, h0, h1, hl, ib, l0, l1

### Community 1464 - "sycl/src/poly #1464"
Cohesion: 0.25
Nodes (8): KW, a, d, dmin, m, p, qt, sc

### Community 1465 - "sycl/src/poly #1465"
Cohesion: 0.25
Nodes (3): Float2, x, y

### Community 1466 - "sycl/src/prefill #1466"
Cohesion: 0.25
Nodes (8): WgLayout, ASZ, DSZ, PART, SPLIT, STAGE, TB, TOTAL

### Community 1467 - "tests/cuda/hc_q8_stream_test.cu #1467"
Cohesion: 0.36
Nodes (4): check(), ck(), main(), reference()

### Community 1468 - "tests/cuda/prefill_expert_paths_bench.cpp #1468"
Cohesion: 0.25
Nodes (8): dense_shapes(), DenseShape, bf16, K, N, name, site, uses

### Community 1469 - "tests/hip/gdn_chunked.cpp #1469"
Cohesion: 0.29
Nodes (5): Error, finite, max_error, max_reference, square

### Community 1470 - "tests/prefill/tuning_header_arch_family_test.cpp #1470"
Cohesion: 0.25
Nodes (4): load(), main(), TempDir, path

### Community 1471 - "third_party/strata-ggml/ggml #1471"
Cohesion: 0.25
Nodes (8): ggml_backend_sched_split, backend_id, graph, i_end, i_start, inputs, inputs_capacity, n_inputs

### Community 1472 - "third_party/strata-llama/include #1472"
Cohesion: 0.25
Nodes (8): llama_token_type, LLAMA_TOKEN_TYPE_BYTE, LLAMA_TOKEN_TYPE_CONTROL, LLAMA_TOKEN_TYPE_NORMAL, LLAMA_TOKEN_TYPE_UNDEFINED, LLAMA_TOKEN_TYPE_UNKNOWN, LLAMA_TOKEN_TYPE_UNUSED, LLAMA_TOKEN_TYPE_USER_DEFINED

### Community 1473 - "third_party/strata-llama/tools #1473"
Cohesion: 0.25
Nodes (5): build_vit_opts, attn_mask, attn_mask_layers, callback_layer_out, skip_post_ln

### Community 1474 - "third_party/strata-llama/tools #1474"
Cohesion: 0.32
Nodes (4): mtmd_helper_logger, default_callback, log_callback, log_callback_user_data

### Community 1475 - "third_party/strata-llama/vendor #1475"
Cohesion: 0.32
Nodes (6): XXH3_accumulate_512_vsx(), XXH3_scrambleAcc_vsx(), XXH_vec_loadu(), XXH_vec_mule(), XXH_vec_mulo(), XXH_vec_revb()

### Community 1476 - "third_party/strata-llama/vendor #1476"
Cohesion: 0.25
Nodes (8): XXH_VECTOR_TYPE, XXH_AVX2, XXH_AVX512, XXH_NEON, XXH_SCALAR, XXH_SSE2, XXH_SVE, XXH_VSX

### Community 1477 - "third_party/strata-llama/vendor #1477"
Cohesion: 0.25
Nodes (8): ma_sio_cap, confs, enc, nconf, __pad, pchan, rate, rchan

### Community 1478 - "third_party/strata-llama/vendor #1478"
Cohesion: 0.43
Nodes (7): stbi__gif_header(), stbi__gif_load_next(), stbi__gif_parse_colortable(), stbi__load_gif_main(), stbi__load_gif_main_outofmem(), stbi__out_gif_code(), stbi__process_gif_raster()

### Community 1479 - "third_party/zstd-dec/common #1479"
Cohesion: 0.25
Nodes (8): XXH_VECTOR_TYPE, XXH_AVX2, XXH_AVX512, XXH_NEON, XXH_SCALAR, XXH_SSE2, XXH_SVE, XXH_VSX

### Community 1480 - "src/program/generate.cpp #1480"
Cohesion: 0.33
Nodes (3): GatedDraftLimit, active_, configured_

### Community 1481 - "metal/src/resource_path.h #1481"
Cohesion: 0.62
Nodes (4): exe_dir(), exists(), resource(), resource2()

### Community 1482 - "include/strata/core #1482"
Cohesion: 0.52
Nodes (3): copy_blobs(), copy_expert_blobs(), host_alias()

### Community 1483 - "include/strata/core #1483"
Cohesion: 0.29
Nodes (7): CgroupMemoryStat, current, file, file_dirty, file_writeback, inactive_file, valid

### Community 1484 - "include/strata/core #1484"
Cohesion: 0.29
Nodes (7): InflightMeta, cancelled, gen, is_prefetch, layer, promoted_to_demand, slot

### Community 1485 - "include/strata/core #1485"
Cohesion: 0.29
Nodes (7): VerifyHits, blob, cache_base, d_res, h_res, n_slots, slot_off

### Community 1486 - "include/strata/kernels #1486"
Cohesion: 0.29
Nodes (7): NativeExpertI8Launch, down_bytes, down_err, gu_bytes, gu_err, tile, native_expert_i8_last_launch()

### Community 1487 - "include/strata/quant #1487"
Cohesion: 0.38
Nodes (6): BlockQ8_1_G64_Dev, d, qs, s, dp4a_i8(), gemv_s4k_q8_1_kernel()

### Community 1488 - "sycl/include/dpct #1488"
Cohesion: 0.29
Nodes (4): flags, RUNTIME_MPI, RUNTIME_OPENSHMEM, init_attr()

### Community 1489 - "metal/include/strata #1489"
Cohesion: 0.33
Nodes (3): ParallelScope, active, s

### Community 1490 - "metal/src/engine #1490"
Cohesion: 0.29
Nodes (7): GdnArgs, channels, commit, eps, h_k, h_v, plane

### Community 1491 - "metal/src/engine #1491"
Cohesion: 0.29
Nodes (7): GemvArgs, n_in, n_out, n_tok, row_bytes, x_stride, y_stride

### Community 1492 - "metal/src/engine #1492"
Cohesion: 0.29
Nodes (7): GrArgs, apply, eps, hc, hc_lr, n_embd, n_tok

### Community 1493 - "metal/src/engine #1493"
Cohesion: 0.29
Nodes (7): HadArgs, has_signs, pad, scale, width, x_stride, y_stride

### Community 1494 - "metal/src/engine #1494"
Cohesion: 0.29
Nodes (7): PgGdnP, channels, eps, f32, h_k, h_v, n_tok

### Community 1495 - "metal/src/engine #1495"
Cohesion: 0.29
Nodes (7): Prof, all, fin, gpu, n, pre, rg

### Community 1496 - "metal/src/gpu #1496"
Cohesion: 0.29
Nodes (7): FlushReason, Auto, Other, Prof2, RecordEvent, Submit, Sync

### Community 1497 - "metal/src/poly #1497"
Cohesion: 0.29
Nodes (7): ExpertArgs, e, kind, limit, n, rows, p

### Community 1498 - "metal/src/poly #1498"
Cohesion: 0.29
Nodes (7): SituArgs, beta, e, lb, n, p, rows

### Community 1499 - "metal/src/poly #1499"
Cohesion: 0.29
Nodes (7): MArgs, ld, ni, no, p, stride, total

### Community 1500 - "metal/src/poly #1500"
Cohesion: 0.29
Nodes (7): MetalKvCompactLayer, k_aux, k_primary, k_q4, v_aux, v_primary, v_q4

### Community 1501 - "metal/src/poly #1501"
Cohesion: 0.29
Nodes (7): Q4GdnRoLayerMetal, alpha, beta, past, qkv, raw_qkv, state

### Community 1502 - "metal/tests/fuse_parity.cpp #1502"
Cohesion: 0.29
Nodes (7): GemvArgs, n_in, n_out, n_tok, row_bytes, x_stride, y_stride

### Community 1503 - "metal/tests/fuse_parity.cpp #1503"
Cohesion: 0.29
Nodes (7): GrArgs, apply, eps, hc, hc_lr, n_embd, n_tok

### Community 1504 - "metal/tests/gdn_chunk_bench.cpp #1504"
Cohesion: 0.29
Nodes (7): GdnPArgs, channels, eps, f32, h_k, h_v, n_tok

### Community 1505 - "metal/tests/gdn_layer_bench.cpp #1505"
Cohesion: 0.29
Nodes (7): GdnPArgs, channels, eps, f32, h_k, h_v, n_tok

### Community 1506 - "metal/tests/gdn_parity.cpp #1506"
Cohesion: 0.29
Nodes (7): GdnArgs, channels, commit, eps, h_k, h_v, plane

### Community 1507 - "metal/tests/gdn_prompt_parity.cpp #1507"
Cohesion: 0.29
Nodes (7): GdnArgs, channels, commit, eps, h_k, h_v, plane

### Community 1508 - "metal/tests/gdn_prompt_parity.cpp #1508"
Cohesion: 0.29
Nodes (7): GdnPArgs, channels, eps, f32, h_k, h_v, n_tok

### Community 1509 - "metal/tests/gemv_parity.cpp #1509"
Cohesion: 0.29
Nodes (7): GemvArgs, n_in, n_out, n_tok, row_bytes, x_stride, y_stride

### Community 1510 - "metal/tests/gr2_parity.cpp #1510"
Cohesion: 0.29
Nodes (7): GrArgs, apply, eps, hc, hc_lr, n_embd, n_tok

### Community 1511 - "metal/tests/gr_parity.cpp #1511"
Cohesion: 0.29
Nodes (5): Err, mr, mx, se, sr

### Community 1512 - "metal/tests/gr_parity.cpp #1512"
Cohesion: 0.29
Nodes (7): GrArgs, apply, eps, hc, hc_lr, n_embd, n_tok

### Community 1513 - "metal/tests/mma_parity.cpp #1513"
Cohesion: 0.29
Nodes (7): GemvArgs, n_in, n_out, n_tok, row_bytes, x_stride, y_stride

### Community 1514 - "metal/tests/pair_parity.cpp #1514"
Cohesion: 0.29
Nodes (7): GemvArgs, n_in, n_out, n_tok, row_bytes, x_stride, y_stride

### Community 1515 - "metal/tests/prompt_chain.cpp #1515"
Cohesion: 0.29
Nodes (7): GdnArgs, channels, commit, eps, h_k, h_v, plane

### Community 1516 - "metal/tests/prompt_chain.cpp #1516"
Cohesion: 0.29
Nodes (7): GdnPArgs, channels, eps, f32, h_k, h_v, n_tok

### Community 1517 - "metal/tests/prompt_chain.cpp #1517"
Cohesion: 0.29
Nodes (7): GemvArgs, n_in, n_out, n_tok, row_bytes, x_stride, y_stride

### Community 1518 - "metal/tests/prompt_chain.cpp #1518"
Cohesion: 0.29
Nodes (7): GrArgs, apply, eps, hc, hc_lr, n_embd, n_tok

### Community 1519 - "metal/tests/prompt_parity.cpp #1519"
Cohesion: 0.29
Nodes (7): GrArgs, apply, eps, hc, hc_lr, n_embd, n_tok

### Community 1520 - "metal/tests/token_chain.cpp #1520"
Cohesion: 0.29
Nodes (7): GdnArgs, channels, commit, eps, h_k, h_v, plane

### Community 1521 - "metal/tests/token_chain.cpp #1521"
Cohesion: 0.29
Nodes (7): GemvArgs, n_in, n_out, n_tok, row_bytes, x_stride, y_stride

### Community 1522 - "metal/tests/token_chain.cpp #1522"
Cohesion: 0.29
Nodes (7): GrArgs, apply, eps, hc, hc_lr, n_embd, n_tok

### Community 1523 - "src/core/layer.cpp #1523"
Cohesion: 0.29
Nodes (6): StageTimer, a, b, names, nslots, on

### Community 1524 - "src/core/peer_experts.cpp #1524"
Cohesion: 0.29
Nodes (7): Meta, count, dst, out_row, ptr, start, tok

### Community 1525 - "src/core/pinned.cu #1525"
Cohesion: 0.29
Nodes (7): SharedArenaHeader, arena_bytes, header_bytes, magic, pack_hash, reserved, version

### Community 1526 - "src/kernels/cpu #1526"
Cohesion: 0.29
Nodes (3): LinuxCpuSet, bytes, set

### Community 1527 - "src/kernels/cuda #1527"
Cohesion: 0.29
Nodes (7): I8Off, o0, o1, o2, o4, o8, oh

### Community 1528 - "src/kernels/cuda #1528"
Cohesion: 0.29
Nodes (6): S27<13>, W, aux, dm, vh, vl

### Community 1529 - "src/kernels/expdec_bench.cpp #1529"
Cohesion: 0.29
Nodes (4): StreamEvents, a, b, s

### Community 1530 - "src/kernels/mmvq_il_parity.cpp #1530"
Cohesion: 0.29
Nodes (7): Cell, il, n_out, pf, ref, T, type

### Community 1531 - "src/poly/defer_test.cu #1531"
Cohesion: 0.29
Nodes (7): SplitJobs, def_e, def_r, def_w, imm_e, imm_r, imm_w

### Community 1532 - "src/poly/dense_tc.cu #1532"
Cohesion: 0.29
Nodes (7): ThinSegs, ldy, N, scale, tile0, W, Y

### Community 1533 - "src/poly/engine.hpp #1533"
Cohesion: 0.29
Nodes (7): Call, at, m, mark, pos, seq, tok

### Community 1534 - "src/poly/hip_split_attend.cuh #1534"
Cohesion: 0.33
Nodes (3): mode(), requested(), run()

### Community 1535 - "src/poly/qwen4_loop.hpp #1535"
Cohesion: 0.29
Nodes (6): JsonVal, arr, b, num, obj, str

### Community 1536 - "src/poly/qwen4_loop.hpp #1536"
Cohesion: 0.29
Nodes (7): Kind, kArr, kBool, kNull, kNum, kObj, kStr

### Community 1537 - "src/poly/wide_mmvq.cu #1537"
Cohesion: 0.29
Nodes (7): Q80MmaA, a0, a1, a2, a3, da, db

### Community 1538 - "src/poly/win_direct_io.cpp #1538"
Cohesion: 0.29
Nodes (7): Piece, copy, direct, dst, file_off, io_len, skip

### Community 1539 - "src/prefill/gemm_dequant_side_parity.cu #1539"
Cohesion: 0.29
Nodes (7): Weight, at, bytes_per_block, dev, K, N, type

### Community 1540 - "src/prefill/gemm_mxfp8.cuh #1540"
Cohesion: 0.29
Nodes (7): CachedWeight, fp8, k, n, sf, src_ptr, type

### Community 1541 - "src/program/generate.cpp #1541"
Cohesion: 0.29
Nodes (7): AState, Commit, CopyBack, Idle, Pick, RamFence, SwapIn

### Community 1542 - "src/program/generate.cpp #1542"
Cohesion: 0.29
Nodes (7): ReqTimes, ckpts, evict_ms, read_ms, save_ms, sync_ms, windows_ms

### Community 1543 - "src/split/tools #1543"
Cohesion: 0.29
Nodes (7): Slot, addends, consumed, full, part, seq, step

### Community 1544 - "tests/hip/gdn_stage_bench.cpp #1544"
Cohesion: 0.29
Nodes (4): Rng, g, n, u

### Community 1545 - "sycl/include/private_mtp_demand.hpp #1545"
Cohesion: 0.48
Nodes (5): begin(), can_enqueue_s1(), drain(), get(), state()

### Community 1546 - "sycl/include/strata #1546"
Cohesion: 0.29
Nodes (7): VerifyHits, blob, cache_base, d_res, h_res, n_slots, slot_off

### Community 1547 - "sycl/poly_tests/q4small_test.cpp #1547"
Cohesion: 0.29
Nodes (5): main(), q8_bad(), QB, ds, qs

### Community 1548 - "sycl/probe/fp64_cost.cpp #1548"
Cohesion: 0.62
Nodes (5): l2norm(), main(), sampler_tail(), silu(), us_per_launch()

### Community 1549 - "sycl/src/core #1549"
Cohesion: 0.29
Nodes (6): StageTimer, a, b, names, nslots, on

### Community 1550 - "sycl/src/core #1550"
Cohesion: 0.29
Nodes (7): SharedArenaHeader, arena_bytes, header_bytes, magic, pack_hash, reserved, version

### Community 1551 - "sycl/src/kernels #1551"
Cohesion: 0.29
Nodes (6): Df2Seg, d, n_out, q, row0, y

### Community 1552 - "sycl/src/kernels #1552"
Cohesion: 0.29
Nodes (6): native_flash_attn_short_step(), Span, alignment, n, p, validate_spans()

### Community 1553 - "sycl/src/poly #1553"
Cohesion: 0.29
Nodes (7): GateSet, count, cur, forget, gain, msg, out

### Community 1554 - "sycl/src/poly #1554"
Cohesion: 0.29
Nodes (7): W, d, h0, h1, l0, l1, s

### Community 1555 - "sycl/src/poly #1555"
Cohesion: 0.43
Nodes (6): block_sum_256(), q4_loop_cd_hidden(), q4_loop_entry_combine(), q4_loop_entry_prep(), q4_loop_mixer_combine(), with_part()

### Community 1556 - "sycl/src/prefill #1556"
Cohesion: 0.29
Nodes (7): Pick, blob, cnt, e, rb0, row0, tile0

### Community 1557 - "tests/core/run_manifest_test.cpp #1557"
Cohesion: 0.48
Nodes (4): main(), run_a(), run_b(), slurp()

### Community 1558 - "tests/cuda/prefill_fused_iq_test.cpp #1558"
Cohesion: 0.29
Nodes (6): Geo, bytes, d_row, down_off, gu_row, up_off

### Community 1559 - "tests/gdn/gdn_fixture.hpp #1559"
Cohesion: 0.38
Nodes (3): make_fixture(), Rng, s

### Community 1560 - "tests/hip/prefill_wmma_gemm_parity.cpp #1560"
Cohesion: 0.29
Nodes (7): DeclinedShape, beta, K, ldy, N, reason, T

### Community 1561 - "tests/prefill/tuning_header_arch_family_test.cpp #1561"
Cohesion: 0.29
Nodes (7): Expect, accept, file_arch, file_version, runtime_arch, runtime_version, why

### Community 1562 - "third_party/strata-llama/ggml #1562"
Cohesion: 0.29
Nodes (7): ggml_compute_params, ith, nth, threadpool, use_ref, wdata, wsize

### Community 1563 - "third_party/strata-llama/ggml #1563"
Cohesion: 0.57
Nodes (4): ggml_sycl_conv3d_calc_knl_n_total(), ggml_sycl_conv3d_calc_patch_total(), ggml_sycl_conv3d_write_output(), ggml_sycl_op_conv_3d()

### Community 1564 - "third_party/strata-llama/include #1564"
Cohesion: 0.29
Nodes (7): llama_load_mode, LLAMA_LOAD_MODE_AUTO, LLAMA_LOAD_MODE_DIRECT_IO, LLAMA_LOAD_MODE_MLOCK, LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_MMAP_MLOCK, LLAMA_LOAD_MODE_NONE

### Community 1565 - "third_party/strata-llama/include #1565"
Cohesion: 0.29
Nodes (7): llama_pooling_type, LLAMA_POOLING_TYPE_CLS, LLAMA_POOLING_TYPE_LAST, LLAMA_POOLING_TYPE_MEAN, LLAMA_POOLING_TYPE_NONE, LLAMA_POOLING_TYPE_RANK, LLAMA_POOLING_TYPE_UNSPECIFIED

### Community 1567 - "third_party/strata-llama/tools #1567"
Cohesion: 0.29
Nodes (5): clip_log_internal(), clip_log_internal_v(), clip_logger_state, log_callback, log_callback_user_data

### Community 1568 - "third_party/strata-llama/vendor #1568"
Cohesion: 0.48
Nodes (4): XXH128_hash_t
XXH3_hashLong_128b_withSeed_internal(), XXH3_consumeStripes(), XXH64_hash_t
XXH3_hashLong_64b_internal(), XXH64_hash_t
XXH3_hashLong_64b_withSeed_internal()

### Community 1569 - "third_party/zstd-dec/common #1569"
Cohesion: 0.29
Nodes (7): XXH32_state_s, large_len, mem32, memsize, reserved, total_len_32, v

### Community 1572 - "include/strata/core #1572"
Cohesion: 0.33
Nodes (6): IoJob, bytes, conf, deadline, expert, layer

### Community 1573 - "include/strata/core #1573"
Cohesion: 0.33
Nodes (6): Span, at, fd, n, off, p

### Community 1575 - "include/strata/kernels #1575"
Cohesion: 0.33
Nodes (6): NativeMmvqMany, count, n_out, w, x_q8_1, y

### Community 1576 - "include/strata/kernels #1576"
Cohesion: 0.33
Nodes (6): QsaStep, kStepCount, kStepNBid, kStepNKv, kStepPos, kStepWidth

### Community 1577 - "include/strata/prefill #1577"
Cohesion: 0.47
Nodes (3): lm_expert_count(), lm_streamed_experts(), main()

### Community 1578 - "src/prefill/warm_policy_test.cpp #1578"
Cohesion: 0.40
Nodes (3): warm_gemm_wanted(), expect(), main()

### Community 1579 - "include/strata/spec #1579"
Cohesion: 0.33
Nodes (6): ChainState, best_rows, best_v, e, kept, q

### Community 1580 - "include/strata/spec #1580"
Cohesion: 0.33
Nodes (6): HeldCost, age, bucket, end, ms, t

### Community 1582 - "metal/include/strata #1582"
Cohesion: 0.33
Nodes (6): ProfCounts, barriers, dispatches, parallel_begins, parallel_skipped_barriers, prof_counts()

### Community 1583 - "metal/kernels/gridbar.metal #1583"
Cohesion: 0.60
Nodes (3): grid_barrier(), k_phase1(), k_phases()

### Community 1584 - "metal/src/engine #1584"
Cohesion: 0.33
Nodes (6): QsaArgs, eps, max_cells, n_tok, pos0, pos_base

### Community 1585 - "metal/src/poly #1585"
Cohesion: 0.33
Nodes (3): ScopedDevice, prev, switched

### Community 1586 - "metal/src/poly #1586"
Cohesion: 0.33
Nodes (6): Args, f, n, p, pos, stride

### Community 1587 - "metal/src/poly #1587"
Cohesion: 0.33
Nodes (6): GArgs, k, m, n, p, pad

### Community 1588 - "metal/tests/df2_bench.cpp #1588"
Cohesion: 0.33
Nodes (6): ConvArgs, dyn_stride, group, H, has_resid, rows

### Community 1589 - "metal/tests/df2_bench.cpp #1589"
Cohesion: 0.33
Nodes (6): MmaArgs, n_in, n_out, row_bytes, x_stride, y_stride

### Community 1590 - "metal/tests/df2_bench.cpp #1590"
Cohesion: 0.33
Nodes (6): NrArgs, eps, has_rope, heads, in_stride, slot_mod

### Community 1591 - "metal/tests/gemv_parity.cpp #1591"
Cohesion: 0.33
Nodes (6): Shape, n_in, n_out, name, per_token, type

### Community 1592 - "metal/tests/mma_parity.cpp #1592"
Cohesion: 0.33
Nodes (6): MmaArgs, n_in, n_out, row_bytes, x_stride, y_stride

### Community 1593 - "metal/tests/prompt_chain.cpp #1593"
Cohesion: 0.33
Nodes (6): QsaArgs, eps, max_cells, n_tok, pos0, pos_base

### Community 1594 - "metal/tests/qsa_parity.cpp #1594"
Cohesion: 0.33
Nodes (6): QsaArgs, eps, max_cells, n_tok, pos0, pos_base

### Community 1595 - "metal/tests/qsa_prompt_parity.cpp #1595"
Cohesion: 0.33
Nodes (6): QsaArgs, eps, max_cells, n_tok, pos0, pos_base

### Community 1596 - "metal/tests/token_chain.cpp #1596"
Cohesion: 0.33
Nodes (6): QsaArgs, eps, max_cells, n_tok, pos0, pos_base

### Community 1597 - "sycl/include/dpct #1597"
Cohesion: 0.33
Nodes (3): sequence_fun, init, step

### Community 1598 - "src/core/conversation_split_failure_test.cpp #1598"
Cohesion: 0.47
Nodes (4): equal(), main(), operator delete(), operator new()

### Community 1599 - "src/core/remote_experts.cpp #1599"
Cohesion: 0.33
Nodes (6): RemoteMeta, count, dst, ptr, start, tok

### Community 1600 - "src/hy4flash/metal #1600"
Cohesion: 0.33
Nodes (6): ExpertDev, body_off, dn_code, dn_off, gu_code, pad

### Community 1601 - "src/hy4flash/metal #1601"
Cohesion: 0.60
Nodes (5): h2f(), hh(), qv(), sbb(), wval()

### Community 1602 - "src/hy4flash/metal #1602"
Cohesion: 0.60
Nodes (5): h2f(), hh(), qv(), sbb(), wv()

### Community 1603 - "src/hy4flash/metal #1603"
Cohesion: 0.33
Nodes (6): ExpertDev, body_off, dn_code, dn_off, gu_code, pad

### Community 1604 - "src/hy4flash/metal #1604"
Cohesion: 0.33
Nodes (6): ExpertDev, body_off, dn_code, dn_off, gu_code, pad

### Community 1605 - "src/hy4flash/run #1605"
Cohesion: 0.47
Nodes (4): kAdd(), kEmpty(), main(), now()

### Community 1606 - "src/hy4flash/sycl #1606"
Cohesion: 0.33
Nodes (6): EngramDev, egate, hcs, kvb, lnw, pre_gamma

### Community 1607 - "misc #1607"
Cohesion: 0.40
Nodes (3): expect(), main(), make_nodes()

### Community 1608 - "src/kernels/cuda #1608"
Cohesion: 0.33
Nodes (6): I8LastLaunch, down_bytes, down_err, gu_bytes, gu_err, tile

### Community 1609 - "src/kernels/cuda #1609"
Cohesion: 0.33
Nodes (6): S26Bal, P0, QA, QB, QB0, THR

### Community 1610 - "src/kernels/cuda #1610"
Cohesion: 0.33
Nodes (5): Split<14>, W, d, sc, vi

### Community 1611 - "src/kernels/cuda #1611"
Cohesion: 0.33
Nodes (5): Split<19>, W, d1q, delta, g

### Community 1612 - "src/kernels/cuda #1612"
Cohesion: 0.33
Nodes (6): w2_traits<20>, ntab, raw_b, raw_k, segw, segw_s

### Community 1613 - "src/kernels/cuda #1613"
Cohesion: 0.33
Nodes (6): w2_traits<40>, ntab, raw_b, raw_k, segw, segw_s

### Community 1614 - "src/kernels/cuda #1614"
Cohesion: 0.33
Nodes (5): apply(), norm_rope_kernel(), RopeReg, scaling, tab

### Community 1615 - "src/kernels/q8_gemv_bench.cpp #1615"
Cohesion: 0.33
Nodes (3): ck(), ints(), main()

### Community 1616 - "src/poly/basinkv.hpp #1616"
Cohesion: 0.40
Nodes (3): BasinKvBlockLost, before_change, seqs

### Community 1617 - "src/poly/basinkv.cu #1617"
Cohesion: 0.33
Nodes (3): ScopedDevice, prev, switched

### Community 1618 - "src/poly/checkpoint_dtype.hpp #1618"
Cohesion: 0.47
Nodes (6): bf16_to_f32_bits(), f32_bits_to_bf16(), pack_state_f32_to_bf16(), unpack_state_bf16_to_f32(), checkpoint_dtype_bf16_and_peak_ram(), read

### Community 1619 - "src/poly/conversation_disk_store.cpp #1619"
Cohesion: 0.33
Nodes (6): classify_name(), NameKind, kBlock, kConv, kOther, kState

### Community 1620 - "src/poly/cpu_experts_sme.cpp #1620"
Cohesion: 0.33
Nodes (3): AlignedBuf, cap, ptr

### Community 1624 - "src/prefill/gemm_bf16_parity.cu #1624"
Cohesion: 0.33
Nodes (6): Shape, K, ldy, N, T, what

### Community 1625 - "src/prefill/gemm_w16_parity.cu #1625"
Cohesion: 0.33
Nodes (6): QType, at, bytes, elems, name, type

### Community 1626 - "src/prefill/moe_fused_iq.cu #1626"
Cohesion: 0.33
Nodes (4): LdIssue, __forceinline__, k, pc

### Community 1627 - "src/prefill/moe_fused_iq.cu #1627"
Cohesion: 0.33
Nodes (4): LdTake, __forceinline__, k, pc

### Community 1628 - "src/prefill/prefill.cpp #1628"
Cohesion: 0.33
Nodes (6): PePhase, kPeCount, kPeIdle, kPeMoeGemm, kPeMoeIn, kPeMoeOut

### Community 1629 - "src/program/generate.cpp #1629"
Cohesion: 0.33
Nodes (6): PartStat, cap, cnt, lb, le, used

### Community 1631 - "sycl/include/dpct #1631"
Cohesion: 0.33
Nodes (4): memory_traits, mode, target, type_size

### Community 1633 - "sycl/include/strata #1633"
Cohesion: 0.33
Nodes (6): CgroupMemoryStat, current, file_dirty, file_writeback, inactive_file, valid

### Community 1634 - "sycl/src/core #1634"
Cohesion: 0.33
Nodes (6): RemoteMeta, count, dst, ptr, start, tok

### Community 1635 - "sycl/src/kernels #1635"
Cohesion: 0.40
Nodes (4): main(), rel(), synthetic_blob(), type_of()

### Community 1636 - "sycl/src/ngram #1636"
Cohesion: 0.33
Nodes (6): TicketState, jobs, pending, t_first, t_issue, t_last

### Community 1637 - "sycl/src/poly #1637"
Cohesion: 0.33
Nodes (6): MixMany, n, nq, out, query, s

### Community 1638 - "sycl/src/poly #1638"
Cohesion: 0.33
Nodes (6): W, delta, dl, hl, ib, v

### Community 1639 - "sycl/src/poly #1639"
Cohesion: 0.33
Nodes (6): GW, c, d, hf, l, sc

### Community 1640 - "sycl/src/prefill #1640"
Cohesion: 0.33
Nodes (6): Shape, K, ldy, N, T, what

### Community 1641 - "sycl/src/prefill #1641"
Cohesion: 0.33
Nodes (6): PePhase, kPeCount, kPeIdle, kPeMoeGemm, kPeMoeIn, kPeMoeOut

### Community 1642 - "misc #1642"
Cohesion: 0.33
Nodes (3): main(), ok(), run()

### Community 1643 - "third_party/strata-llama/ggml #1643"
Cohesion: 0.33
Nodes (5): quantize_row_q8_K(), quantize_row_q8_K(), quantize_row_q8_K_generic(), dequantize_row_q8_K(), quantize_row_q8_K_ref()

### Community 1644 - "third_party/strata-llama/ggml #1644"
Cohesion: 0.33
Nodes (4): memory_traits, mode, target, type_size

### Community 1645 - "third_party/zstd-dec/common #1645"
Cohesion: 0.33
Nodes (4): seqDef_s, litLength, mlBase, offBase

### Community 1646 - "third_party/zstd-dec/common #1646"
Cohesion: 0.33
Nodes (5): ZSTD_CCtx_params_s, ZSTD_CCtx_s, ZSTD_DCtx_s, ZSTD_Trace, ZSTD_TraceCtx

### Community 1648 - "bench/micro/cuda_callback_affinity.cpp #1648"
Cohesion: 0.40
Nodes (3): State, done, mask

### Community 1649 - "include/strata/core #1649"
Cohesion: 0.40
Nodes (5): Phase, Done, Measure, Off, Trial

### Community 1650 - "include/strata/core #1650"
Cohesion: 0.40
Nodes (5): Exchange, bytes, in, out, q

### Community 1651 - "include/strata/core #1651"
Cohesion: 0.40
Nodes (5): Fill, dst, e, layer, v

### Community 1652 - "include/strata/core #1652"
Cohesion: 0.40
Nodes (5): HostMemory, available, cgroup_limit, commit, why

### Community 1653 - "include/strata/core #1653"
Cohesion: 0.60
Nodes (3): kv_host_dma_on(), kv_host_dma_use(), main()

### Community 1655 - "include/strata/kernels #1655"
Cohesion: 0.40
Nodes (5): KvFormat, kKvF16, kKvHybrid, kKvInt8, kKvQ4

### Community 1656 - "include/strata/kernels #1656"
Cohesion: 0.40
Nodes (5): MmvqSlots, lanes, w, x, y

### Community 1657 - "include/strata/platform #1657"
Cohesion: 0.40
Nodes (5): ProcIo, major_faults, read_bytes, valid, proc_io_sample()

### Community 1659 - "include/strata/prefill #1659"
Cohesion: 0.80
Nodes (4): share_layer_keeps_own_kernels(), share_own_off(), share_own_switch(), main()

### Community 1660 - "metal/include/strata #1660"
Cohesion: 0.40
Nodes (5): Stats, blits, command_buffers, dispatches, host_syncs

### Community 1662 - "metal/poly_tests/nvfp4_parity.cpp #1662"
Cohesion: 0.60
Nodes (4): blocks(), dequant(), main(), same_bits()

### Community 1663 - "metal/probe/mtl_probe.cpp #1663"
Cohesion: 0.40
Nodes (5): AxpyArgs, a, n, x, y

### Community 1664 - "metal/probe/mtl_probe.cpp #1664"
Cohesion: 0.40
Nodes (5): ProbeArgs, base, n, offs, out

### Community 1665 - "metal/src/engine #1665"
Cohesion: 0.40
Nodes (5): GlueArgs, n, n_embd, n_tok, topk

### Community 1666 - "metal/src/engine #1666"
Cohesion: 0.40
Nodes (5): PgEpi, hc, hc_lr, n_embd, n_tok

### Community 1667 - "metal/src/engine #1667"
Cohesion: 0.40
Nodes (5): PgGemm, K, M, N, pad

### Community 1668 - "metal/src/poly #1668"
Cohesion: 0.40
Nodes (5): K1Config, disabled, enabled, lpr, nr

### Community 1669 - "metal/src/poly #1669"
Cohesion: 0.40
Nodes (5): MmvqIdsGroup, expert_id, member, n_groups, start

### Community 1670 - "metal/src/poly #1670"
Cohesion: 0.70
Nodes (4): gdn_step(), gdn_step_impl(), gdn_step_seqs_sigmoid(), gdn_step_sigmoid()

### Community 1671 - "metal/src/poly #1671"
Cohesion: 0.40
Nodes (5): PlanarRepackArgs, dst, ni, no, src

### Community 1672 - "metal/tests/dense_mm_parity.cpp #1672"
Cohesion: 0.40
Nodes (5): DqArgs, n_in, n_out, perm, row_bytes

### Community 1673 - "metal/tests/dense_mm_parity.cpp #1673"
Cohesion: 0.40
Nodes (5): GemmArgs, K, M, N, pad

### Community 1674 - "metal/tests/df2_bench.cpp #1674"
Cohesion: 0.40
Nodes (5): MmArgs, K, rows, x_stride, y_stride

### Community 1675 - "metal/tests/fuse_parity.cpp #1675"
Cohesion: 0.40
Nodes (5): GlueArgs, n, n_embd, n_tok, topk

### Community 1676 - "metal/tests/fuse_parity.cpp #1676"
Cohesion: 0.40
Nodes (5): HcfArgs, eps, hc, n_embd, pad

### Community 1677 - "metal/tests/gdn_layer_bench.cpp #1677"
Cohesion: 0.40
Nodes (5): DqArgs, n_in, n_out, perm, row_bytes

### Community 1678 - "metal/tests/gdn_layer_bench.cpp #1678"
Cohesion: 0.40
Nodes (5): GemmArgs, K, M, N, pad

### Community 1679 - "metal/tests/gdn_parity.cpp #1679"
Cohesion: 0.40
Nodes (3): Err, se, sr

### Community 1680 - "metal/tests/gr2_parity.cpp #1680"
Cohesion: 0.40
Nodes (3): Err, se, sr

### Community 1681 - "metal/tests/prompt_chain.cpp #1681"
Cohesion: 0.40
Nodes (5): DqArgs, n_in, n_out, perm, row_bytes

### Community 1682 - "metal/tests/prompt_chain.cpp #1682"
Cohesion: 0.40
Nodes (5): EpiArgs, hc, hc_lr, n_embd, n_tok

### Community 1683 - "metal/tests/prompt_chain.cpp #1683"
Cohesion: 0.40
Nodes (5): GemmArgs, K, M, N, pad

### Community 1684 - "metal/tests/prompt_parity.cpp #1684"
Cohesion: 0.40
Nodes (5): DqArgs, n_in, n_out, perm, row_bytes

### Community 1685 - "metal/tests/prompt_parity.cpp #1685"
Cohesion: 0.40
Nodes (5): EpiArgs, hc, hc_lr, n_embd, n_tok

### Community 1686 - "metal/tests/prompt_parity.cpp #1686"
Cohesion: 0.40
Nodes (5): GemmArgs, K, M, N, pad

### Community 1687 - "metal/tests/qsa_parity.cpp #1687"
Cohesion: 0.40
Nodes (3): Err, se, sr

### Community 1688 - "metal/tests/runtime_hello.cpp #1688"
Cohesion: 0.40
Nodes (5): Axpy, a, n, x, y

### Community 1689 - "metal/tests/token_chain.cpp #1689"
Cohesion: 0.40
Nodes (5): GlueArgs, n, n_embd, n_tok, topk

### Community 1690 - "metal/tests/token_chain.cpp #1690"
Cohesion: 0.40
Nodes (5): HcfArgs, eps, hc, n_embd, pad

### Community 1693 - "src/core/adapt_async_default_test.cpp #1693"
Cohesion: 0.60
Nodes (4): cfg0(), feed(), good(), main()

### Community 1694 - "src/core/conversation_memory.cpp #1694"
Cohesion: 0.40
Nodes (5): Kind, absent, bad, max, number

### Community 1695 - "src/core/native_head.cpp #1695"
Cohesion: 0.40
Nodes (3): ScopedDev, prev, switched

### Community 1696 - "src/core/pinned_alias_test.cpp #1696"
Cohesion: 0.70
Nodes (4): address_free(), alias_of(), main(), round_trip()

### Community 1697 - "src/hy4flash/run #1697"
Cohesion: 0.40
Nodes (5): Case, fmt, K, N, name

### Community 1698 - "src/image/vae #1698"
Cohesion: 0.40
Nodes (5): GatherMode, G_NORM, G_NORM_SILU, G_PLAIN, G_UP2

### Community 1699 - "src/kernels/bf16_bits_test.cpp #1699"
Cohesion: 0.70
Nodes (4): ggml_bf16(), is_nan_bits(), main(), previous_bf16()

### Community 1701 - "src/kernels/cuda #1701"
Cohesion: 0.40
Nodes (4): S27<8>, W, d, q

### Community 1702 - "src/kernels/cuda #1702"
Cohesion: 0.40
Nodes (5): W, d, s0, s1, w

### Community 1703 - "src/kernels/cuda #1703"
Cohesion: 0.40
Nodes (5): W, dw, g, ls0, ls1

### Community 1706 - "src/poly/cpu_experts_sme.cpp #1706"
Cohesion: 0.40
Nodes (4): Nvfp4F16Lut, hi, lo, ue4m3_formula()

### Community 1707 - "src/poly/dflash2_poly.cu #1707"
Cohesion: 0.40
Nodes (3): OnDevice, prev, restore

### Community 1709 - "src/poly/engine.hpp #1709"
Cohesion: 0.40
Nodes (5): Pack, at, first, m, n

### Community 1710 - "src/poly/engine.hpp #1710"
Cohesion: 0.40
Nodes (5): Pick, e, il, prior, recent

### Community 1711 - "src/poly/engine.hpp #1711"
Cohesion: 0.40
Nodes (5): PoolJob, dst, n, s, src

### Community 1712 - "src/poly/engine.hpp #1712"
Cohesion: 0.40
Nodes (5): Run, c, j, m, most

### Community 1713 - "src/poly/qwen4_kernels.hpp #1713"
Cohesion: 0.40
Nodes (5): QsaSegKvMode, kQsaSegFp16, kQsaSegNvfp4, kQsaSegQ4_0, kQsaSegQ8_0

### Community 1714 - "src/poly/qwen4_loop.hpp #1714"
Cohesion: 0.40
Nodes (5): StEntry, dtype, off0, off1, shape

### Community 1715 - "misc #1715"
Cohesion: 0.40
Nodes (3): should_auto_ple_direct(), fread_all(), main()

### Community 1716 - "src/prefill/gemm_f32_parity.cu #1716"
Cohesion: 0.40
Nodes (5): Shape, K, N, t_min, what

### Community 1717 - "src/program/generate.cpp #1717"
Cohesion: 0.40
Nodes (5): Img, n, nx, ny, off

### Community 1718 - "src/program/generate.cpp #1718"
Cohesion: 0.40
Nodes (5): Swap, gain, in, layer, out

### Community 1719 - "src/qwen35/q36_engine.cu #1719"
Cohesion: 0.40
Nodes (5): MtpRow, cell, seed, slot, tok

### Community 1720 - "src/split/src #1720"
Cohesion: 0.50
Nodes (3): Cur, p, read_int()

### Community 1721 - "src/split/src #1721"
Cohesion: 0.40
Nodes (5): Job, n, out, w, y

### Community 1722 - "src/split/tools #1722"
Cohesion: 0.40
Nodes (5): Bar, kl_mean, kl_slack, prompt, top1_pct

### Community 1723 - "sycl/include/dpct #1723"
Cohesion: 0.40
Nodes (4): batch_normalization_ops, activation, add_activation, none

### Community 1724 - "sycl/include/dpct #1724"
Cohesion: 0.60
Nodes (3): __composition_functor, _in, _out

### Community 1725 - "sycl/include/dpct #1725"
Cohesion: 0.40
Nodes (5): matrix_c_datatype_t, mcd_double, mcd_double2, mcd_float, mcd_float2

### Community 1726 - "sycl/include/poly_compat #1726"
Cohesion: 0.40
Nodes (5): cudaStreamCaptureStatus, cudaStreamCaptureStatusActive, cudaStreamCaptureStatusInvalidated, cudaStreamCaptureStatusNone, cudaStreamIsCapturing()

### Community 1728 - "sycl/src/core #1728"
Cohesion: 0.60
Nodes (3): no_host_wants_device_plan(), check(), main()

### Community 1729 - "sycl/src/core #1729"
Cohesion: 0.50
Nodes (3): budget_adapter(), first_mem_get_info(), mem_get_info()

### Community 1730 - "sycl/src/poly #1730"
Cohesion: 0.40
Nodes (5): W, db, hl, ib, v

### Community 1731 - "sycl/src/poly #1731"
Cohesion: 0.40
Nodes (5): W, db, hl, ib, v

### Community 1732 - "sycl/src/poly #1732"
Cohesion: 0.40
Nodes (5): W, db, hl, ib, v

### Community 1733 - "sycl/src/poly #1733"
Cohesion: 0.40
Nodes (5): W, d, hi, lo, s

### Community 1734 - "sycl/src/poly #1734"
Cohesion: 0.40
Nodes (5): W, db, hl, ib, v

### Community 1735 - "sycl/src/poly #1735"
Cohesion: 0.40
Nodes (5): W, db, hl, ib, v

### Community 1736 - "tests/cuda/prefill_fused_iq_test.cpp #1736"
Cohesion: 0.40
Nodes (5): Routing, cnt, off, row_of, src

### Community 1737 - "tests/cuda/prefill_fused_q36_test.cpp #1737"
Cohesion: 0.40
Nodes (5): Routing, cnt, off, row_of, src

### Community 1738 - "tests/hip/mapped_alias.cpp #1738"
Cohesion: 0.60
Nodes (3): kernel_reads(), main(), report()

### Community 1742 - "tests/tp/nccl_runtime_test.cpp #1742"
Cohesion: 0.40
Nodes (3): Graph, executable, graph

### Community 1743 - "third_party/strata-ggml/ggml #1743"
Cohesion: 0.80
Nodes (4): rvv_simd_gemm_dispatch_tail(), rvv_simd_gemm_ukernel(), simd_gemm(), simd_gemm_ukernel()

### Community 1744 - "third_party/strata-llama/ggml #1744"
Cohesion: 0.40
Nodes (4): quantize_row_q8_0(), quantize_row_q8_0_generic(), dequantize_row_q8_0(), quantize_row_q8_0_ref()

### Community 1745 - "third_party/strata-llama/ggml #1745"
Cohesion: 0.40
Nodes (5): memory_region, constant, global, local, shared

### Community 1746 - "third_party/strata-llama/tools #1746"
Cohesion: 0.40
Nodes (5): dsv4_block_layout, n_out, pad_last, row_len, rows

### Community 1747 - "third_party/strata-llama/tools #1747"
Cohesion: 0.40
Nodes (5): clamp_info, inp_max, inp_min, out_max, out_min

### Community 1748 - "third_party/strata-llama/tools #1748"
Cohesion: 0.40
Nodes (5): mtmd_decoder_pos, t, x, y, z

### Community 1749 - "src/prefill/gemm_mxfp8.cuh #1749"
Cohesion: 0.50
Nodes (3): CachedAlgo, algo, ok

### Community 1751 - "include/strata/core #1751"
Cohesion: 0.50
Nodes (4): Action, None, ToAsync, ToBlocking

### Community 1752 - "include/strata/core #1752"
Cohesion: 0.50
Nodes (4): Peer, remote, sum, RemoteExperts

### Community 1756 - "include/strata/kernels #1756"
Cohesion: 0.50
Nodes (4): SplitBufMulti, a2, ff, hq

### Community 1758 - "include/strata/platform #1758"
Cohesion: 0.50
Nodes (4): Completion, bytes, ok, tag

### Community 1760 - "include/strata/prefill #1760"
Cohesion: 0.50
Nodes (4): Batch, blob, e0, e1

### Community 1763 - "metal/include/strata #1763"
Cohesion: 0.50
Nodes (4): Grid, x, y, z

### Community 1764 - "metal/probe/mtl_probe.cpp #1764"
Cohesion: 0.50
Nodes (4): SumArgs, base, n4, out

### Community 1767 - "metal/src/mtl_rt.h #1767"
Cohesion: 0.50
Nodes (4): V, index, type, v

### Community 1768 - "metal/src/poly #1768"
Cohesion: 0.50
Nodes (3): lut_const, Storage, dummy

### Community 1769 - "metal/src/poly #1769"
Cohesion: 0.50
Nodes (3): lut_iq2_s, Storage, grid

### Community 1770 - "metal/src/poly #1770"
Cohesion: 0.50
Nodes (3): lut_none, Storage, dummy

### Community 1771 - "metal/tests/df2_bench.cpp #1771"
Cohesion: 0.50
Nodes (4): CopyArgs, cols, rows, slot_mod

### Community 1772 - "metal/tests/mm_bench.cpp #1772"
Cohesion: 0.50
Nodes (4): MmArgs, K, M, N

### Community 1773 - "metal/tests/mm_i8_bench.cpp #1773"
Cohesion: 0.50
Nodes (4): MmArgs, K, M, N

### Community 1774 - "metal/tests/runtime_hello.cpp #1774"
Cohesion: 0.50
Nodes (4): Scale, n, s, y

### Community 1775 - "src/core/concurrent_main.cpp #1775"
Cohesion: 0.50
Nodes (4): Run, cpu_gb, gpu_experts, seconds

### Community 1776 - "src/core/dflash2_q4_parity.cpp #1776"
Cohesion: 0.50
Nodes (3): Case, n_in, n_out

### Community 1777 - "src/core/remote_expert_opt.cu #1777"
Cohesion: 0.50
Nodes (3): RemoteExpertOpt::accumulate(), RemoteExpertOpt::attach(), RemoteExpertOpt::prepare()

### Community 1778 - "src/hy4flash/metal #1778"
Cohesion: 0.50
Nodes (4): TreeArgs, anc, depth, n

### Community 1779 - "src/hy4flash/metal #1779"
Cohesion: 0.50
Nodes (4): MmArgs, K, M, N

### Community 1780 - "src/hy4flash/run #1780"
Cohesion: 0.50
Nodes (4): MlaMode, MLA_CAUSAL, MLA_LIST, MLA_WINDOW

### Community 1781 - "src/hy4flash/sycl #1781"
Cohesion: 0.50
Nodes (4): MlaMode, MLA_CAUSAL, MLA_LIST, MLA_WINDOW

### Community 1782 - "src/kernels/cpu #1782"
Cohesion: 0.50
Nodes (3): HiSpread, iq2s, iq3s

### Community 1783 - "src/kernels/cpu #1783"
Cohesion: 0.50
Nodes (3): ScaleVecs, s16, s32

### Community 1784 - "src/kernels/cpu #1784"
Cohesion: 0.50
Nodes (4): Task, blob, nt, pair

### Community 1785 - "src/kernels/cuda #1785"
Cohesion: 0.50
Nodes (4): DwsIq4W, dw, t0, t1

### Community 1786 - "src/kernels/cuda #1786"
Cohesion: 0.50
Nodes (4): Fmt<19>, ipb, qk, step

### Community 1787 - "src/kernels/cuda #1787"
Cohesion: 0.50
Nodes (4): Fmt<20>, ipb, qk, step

### Community 1788 - "src/kernels/cuda #1788"
Cohesion: 0.50
Nodes (4): Fmt<23>, ipb, qk, step

### Community 1789 - "src/kernels/cuda #1789"
Cohesion: 0.50
Nodes (4): Fmt<29>, ipb, qk, step

### Community 1790 - "src/kernels/cuda #1790"
Cohesion: 0.50
Nodes (4): Fmt<3>, ipb, qk, step

### Community 1791 - "src/kernels/cuda #1791"
Cohesion: 0.50
Nodes (4): Fmt<7>, ipb, qk, step

### Community 1792 - "src/kernels/cuda #1792"
Cohesion: 0.50
Nodes (4): Fmt<8>, ipb, qk, step

### Community 1793 - "src/kernels/cuda #1793"
Cohesion: 0.50
Nodes (4): W, dw, g, ls

### Community 1794 - "src/kernels/cuda #1794"
Cohesion: 0.50
Nodes (4): W, dw, g, ls

### Community 1795 - "src/kernels/cuda #1795"
Cohesion: 0.50
Nodes (4): W, d2, qx, qy

### Community 1796 - "src/kernels/cuda #1796"
Cohesion: 0.67
Nodes (3): launch(), launch_m(), mk_gdn_dense()

### Community 1797 - "src/kernels/cuda #1797"
Cohesion: 0.50
Nodes (4): SlotPtrs, w, x, y

### Community 1798 - "src/kernels/q8_gemv_bench.cpp #1798"
Cohesion: 0.50
Nodes (4): Shape, n_in, n_out, what

### Community 1799 - "src/poly/bell_test.cu #1799"
Cohesion: 0.50
Nodes (4): Big, out, pad, filler_kernel()

### Community 1800 - "src/poly/conv_disk_writer.hpp #1800"
Cohesion: 0.50
Nodes (4): ConvMarkView, bytes, data, pos

### Community 1801 - "src/poly/conversation_disk_store.cpp #1801"
Cohesion: 0.50
Nodes (4): FileKind, kBlockFile, kConvFile, kStateFile

### Community 1802 - "src/poly/defer_test.cu #1802"
Cohesion: 0.50
Nodes (4): Big, out, pad, filler_kernel()

### Community 1804 - "src/poly/engine.hpp #1804"
Cohesion: 0.50
Nodes (4): Refill, e, il, slot

### Community 1805 - "src/poly/engine.hpp #1805"
Cohesion: 0.50
Nodes (4): Row, pos, seq, snap

### Community 1807 - "src/poly/hip_prefill_gemm.cuh #1807"
Cohesion: 0.83
Nodes (3): gemm_q8(), load_codes(), unpack8()

### Community 1808 - "src/poly/sparse_logits.hpp #1808"
Cohesion: 0.83
Nodes (3): get_f32_le(), get_i32_le(), get_u32_le()

### Community 1809 - "src/poly/sparse_logits.hpp #1809"
Cohesion: 0.83
Nodes (3): put_f32_le(), put_i32_le(), put_u32_le()

### Community 1810 - "src/prefill/prefill.cpp #1810"
Cohesion: 0.50
Nodes (4): MoeRange, a, b, rel

### Community 1811 - "src/qwen35/q36_engine.cu #1811"
Cohesion: 0.50
Nodes (3): Row, slot, tok

### Community 1812 - "src/split/src #1812"
Cohesion: 0.50
Nodes (4): Load, ATTACH, HOLD, PLAIN

### Community 1813 - "src/split/tools #1813"
Cohesion: 1.00
Nodes (3): check(), main(), refuses()

### Community 1814 - "sycl/include/dpct #1814"
Cohesion: 0.50
Nodes (4): parameter_inout_prop, in, in_out, out

### Community 1815 - "sycl/include/strata #1815"
Cohesion: 0.50
Nodes (4): HostMemory, available, cgroup_limit, commit

### Community 1816 - "sycl/include/strata #1816"
Cohesion: 0.50
Nodes (4): LayerType, GDN, QSA, to_string()

### Community 1818 - "sycl/src/core #1818"
Cohesion: 0.50
Nodes (4): Run, cpu_gb, gpu_experts, seconds

### Community 1819 - "sycl/src/core #1819"
Cohesion: 0.50
Nodes (3): Bump, base, used

### Community 1821 - "sycl/src/core #1821"
Cohesion: 0.50
Nodes (3): Bump, base, used

### Community 1822 - "sycl/src/kernels #1822"
Cohesion: 0.50
Nodes (4): Ty, bytes_per_256, id, name

### Community 1823 - "sycl/src/prefill #1823"
Cohesion: 0.50
Nodes (4): Phase, Dequant, Down, GateUp

### Community 1824 - "sycl/src/prefill #1824"
Cohesion: 0.50
Nodes (4): PsEntry, blob, e, l

### Community 1825 - "sycl/tools/build.sh #1825"
Cohesion: 0.83
Nodes (3): known_bad_ocloc(), ocloc_version(), build.sh script

### Community 1826 - "tests/cuda/prefill_fused_iq_test.cpp #1826"
Cohesion: 0.50
Nodes (4): BitsRun, hash, slot, y

### Community 1829 - "third_party/strata-llama/include #1829"
Cohesion: 0.50
Nodes (4): llama_attention_type, LLAMA_ATTENTION_TYPE_CAUSAL, LLAMA_ATTENTION_TYPE_NON_CAUSAL, LLAMA_ATTENTION_TYPE_UNSPECIFIED

### Community 1830 - "third_party/strata-llama/include #1830"
Cohesion: 0.50
Nodes (4): llama_flash_attn_type, LLAMA_FLASH_ATTN_TYPE_AUTO, LLAMA_FLASH_ATTN_TYPE_DISABLED, LLAMA_FLASH_ATTN_TYPE_ENABLED

### Community 1831 - "third_party/strata-llama/include #1831"
Cohesion: 0.50
Nodes (4): llama_lazy_mode, LLAMA_LAZY_MODE_AUTO, LLAMA_LAZY_MODE_OFF, LLAMA_LAZY_MODE_ON

### Community 1832 - "third_party/strata-llama/include #1832"
Cohesion: 0.50
Nodes (4): llama_model_imatrix_data, data, name, size

### Community 1833 - "third_party/strata-llama/src #1833"
Cohesion: 0.50
Nodes (4): llm_fused_op_probe, n_tokens_per_seq, name, op

### Community 1834 - "third_party/strata-llama/src #1834"
Cohesion: 0.50
Nodes (4): llama_layer_shortconv, conv, in_proj, out_proj

### Community 1835 - "third_party/strata-llama/src #1835"
Cohesion: 0.50
Nodes (4): range_nfd, first, last, nfd

### Community 1836 - "third_party/strata-llama/tools #1836"
Cohesion: 0.50
Nodes (4): clip_init_result, ctx_a, ctx_gen_a, ctx_v

### Community 1837 - "third_party/strata-llama/tools #1837"
Cohesion: 0.50
Nodes (4): clip_modality, CLIP_MODALITY_AUDIO, CLIP_MODALITY_GEN_AUDIO, CLIP_MODALITY_VISION

### Community 1838 - "third_party/strata-llama/tools #1838"
Cohesion: 0.50
Nodes (4): mtmd_gen_audio_type, MTMD_GEN_AUDIO_TYPE_NONE, MTMD_GEN_AUDIO_TYPE_POCKETTTS, MTMD_GEN_AUDIO_TYPE_QWEN3TTS

### Community 1842 - "include/strata/poly #1842"
Cohesion: 0.67
Nodes (3): Likeliest, prob, token

### Community 1843 - "include/strata/poly #1843"
Cohesion: 0.67
Nodes (3): RowHalves, kMax, rows

### Community 1850 - "metal/tests/df2_bench.cpp #1850"
Cohesion: 0.67
Nodes (3): AttnArgs, ring, window

### Community 1851 - "metal/tests/df2_bench.cpp #1851"
Cohesion: 0.67
Nodes (3): RmsArgs, eps, n

### Community 1853 - "metal/tests/prompt_chain.cpp #1853"
Cohesion: 0.67
Nodes (3): ArgArgs, n_vocab, parts

### Community 1854 - "metal/tests/token_chain.cpp #1854"
Cohesion: 0.67
Nodes (3): ArgArgs, n_vocab, parts

### Community 1856 - "src/core/overlap_main.cpp #1856"
Cohesion: 0.67
Nodes (3): Timing, name, seconds

### Community 1862 - "src/hy4flash/run #1862"
Cohesion: 0.67
Nodes (3): TreePos, depth, n

### Community 1864 - "src/poly/moe_mxfp8.cu #1864"
Cohesion: 0.67
Nodes (3): BlockMxfp8, qs, scales

### Community 1865 - "src/poly/moe_mxfp8.cu #1865"
Cohesion: 0.67
Nodes (3): Q80Block, d_bits, qs

### Community 1866 - "src/poly/multi_seg_batch_test.cu #1866"
Cohesion: 0.67
Nodes (3): RowSpec, pos, slot

### Community 1867 - "src/poly/prefill_q8_gemm.cu #1867"
Cohesion: 0.67
Nodes (3): Q8PPick, bx, k

### Community 1868 - "src/poly/qwen4_gr_fused.hpp #1868"
Cohesion: 0.67
Nodes (3): Q4GrFusedScratch, part_floats, ssg_floats

### Community 1869 - "src/poly/qwen4_kernels.hpp #1869"
Cohesion: 0.67
Nodes (3): Q4GrFusedScratch, part_floats, ssg_floats

### Community 1870 - "src/split/src #1870"
Cohesion: 0.67
Nodes (3): TypeInfo, block, bytes

### Community 1872 - "sycl/include/dpct #1872"
Cohesion: 0.67
Nodes (3): error_code, default_error, success

### Community 1873 - "sycl/include/dpct #1873"
Cohesion: 0.67
Nodes (3): matrix_size_traits<a, m, n, k>, cols, rows

### Community 1874 - "sycl/include/dpct #1874"
Cohesion: 0.67
Nodes (3): matrix_size_traits<accumulator, m, n, k>, cols, rows

### Community 1875 - "sycl/include/dpct #1875"
Cohesion: 0.67
Nodes (3): matrix_size_traits<b, m, n, k>, cols, rows

### Community 1876 - "sycl/include/strata #1876"
Cohesion: 0.67
Nodes (3): FlagSet, flag, value

### Community 1879 - "sycl/src/core #1879"
Cohesion: 0.67
Nodes (3): Timing, name, seconds

### Community 1881 - "tests/cuda/prefill_fused_iq_test.cpp #1881"
Cohesion: 0.67
Nodes (3): Ceiling, rms, worst

### Community 1882 - "tests/prefill/qsa_two_pass_test.cpp #1882"
Cohesion: 0.67
Nodes (3): Pair, k, q

### Community 1883 - "tests/prefill/routed_stream_test.cpp #1883"
Cohesion: 0.67
Nodes (3): Copy, k, slot

### Community 1884 - "third_party/strata-llama/ggml #1884"
Cohesion: 0.67
Nodes (3): gguf_init_params, ctx, no_alloc

### Community 1887 - "third_party/strata-llama/include #1887"
Cohesion: 0.67
Nodes (3): llama_chat_message, content, role

### Community 1888 - "third_party/strata-llama/include #1888"
Cohesion: 0.67
Nodes (3): llama_model_tensor_override, pattern, type

### Community 1889 - "third_party/strata-llama/include #1889"
Cohesion: 0.67
Nodes (3): llama_perf_sampler_data, n_sample, t_sample_ms

### Community 1891 - "third_party/strata-llama/tools #1891"
Cohesion: 0.67
Nodes (3): clip_cap, has_audio, has_vision

### Community 1892 - "third_party/strata-llama/tools #1892"
Cohesion: 0.67
Nodes (3): mtmd_caps, inp_audio, inp_vision

## Knowledge Gaps
- **30682 isolated node(s):** `s`, `state`, `p`, `done`, `mask` (+30677 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 42442 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **133 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Engine` connect `Poly Engine Class` to `src/poly/engine.hpp #1408`, `sycl/src/poly #129`, `CUDA Core Runtime`, `src/poly/qwen35.hpp #133`, `Qwen4 Metal Toggles`, `src/poly/engine.hpp #390`, `src/poly/engine.hpp #1803`, `src/poly/engine.hpp #1804`, `src/poly/host_res_alloc_test.cpp #653`, `src/poly/engine.hpp #142`, `Metal Memory Growth Tests`, `src/poly/engine.hpp #1805`, `src/poly/gemma4.hpp #148`, `src/poly/glm5next.hpp #151`, `Inkling2 Model`, `src/poly/engine.hpp #160`, `Poly Attention Kernels`, `Poly Engine Memory Probes`, `metal/src/poly #162`, `src/quant/tmac.cpp #550`, `src/poly/engine.hpp #1451`, `src/poly/qwen4.cu #45`, `src/poly/engine.hpp #1709`, `src/poly/laguna.hpp #47`, `src/poly/engine.hpp #1710`, `src/poly/engine.hpp #1711`, `src/poly/engine.hpp #1712`, `src/program/generate.cpp #1718`, `include/strata/poly #183`, `src/poly/engine.hpp #825`, `src/poly/engine.hpp #1353`, `src/poly/engine.cpp #1101`, `src/poly/engine.hpp #205`, `src/poly/engine.hpp #979`, `src/poly/engine.hpp #1622`, `src/poly/prefill_ttft_test.cpp #347`, `src/poly/engine.hpp #221`, `src/poly/kolibri1.hpp #349`, `src/poly/engine.cpp #482`, `src/poly/main.cpp #381`, `src/poly/cpu_experts.hpp #630`, `include/strata/poly #248`, `src/poly/engine.hpp #1533`, `src/poly/engine.hpp #126`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **What connects `s`, `state`, `p` to the rest of the system?**
  _30682 weakly-connected nodes found - possible missing edges._
- **Should `llama.cpp Graph Context` be split into smaller, more focused modules?**
  _Cohesion score 0.0023651659807266212 - nodes in this community are weakly interconnected._
- **Why does `Verifier` connect `Strata Core Session State` to `include/strata/core #929`, `CUDA Core Runtime`, `src/core/verify.cpp #69`, `misc #1896`, `misc #1897`, `misc #1898`, `include/strata/core #1899`, `include/strata/core #1900`, `include/strata/core #813`, `include/strata/core #1485`, `include/strata/core #1840`, `include/strata/core #1841`, `sycl/include/strata #1876`, `include/strata/core #1654`, `include/strata/core #57`, `include/strata/core #1754`, `CUDA Native Embedding`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Should `SYCL Kernel Utilities` be split into smaller, more focused modules?**
  _Cohesion score 0.005619104006315374 - nodes in this community are weakly interconnected._
- **Why does `llm_type` connect `third_party/strata-llama/src #171` to `CUDA Core Runtime`, `third_party/strata-llama/src #67`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Should `CUDA Core Runtime` be split into smaller, more focused modules?**
  _Cohesion score 0.0065407213306858504 - nodes in this community are weakly interconnected._