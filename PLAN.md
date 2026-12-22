# Shoplifting detection from CCTV: project plan

Status: **the original plan, 22 Dec 2026, kept for the record.** The project is built: see [README.md](README.md) for results. The data counts in section 3 and the open points in section 12 were settled by the audit described there, and scripts in `kaggle/` replaced the planned notebooks.

## 1. What we are building

A program that watches a CCTV stream, notices behaviour that looks like concealing an item, and saves a short clip for a person to review.

It flags clips for review. It does not identify people, accuse anyone or trigger any action by itself. Section 9 explains why.

**Out of scope for v1:** face recognition, re-identifying people across cameras, matching against the till, weapons or violence, and a multi-store cloud dashboard.

## 2. What the research says

| Finding | Evidence | Effect on the plan |
|---|---|---|
| Skeleton-only (pose) models fail on real thefts | The best model, STG-NF, scores 87-88 AUC-ROC on staged thefts but 61-63 on real ones [1] | Pose is not the main model |
| Models that see pixels do better | On the same staged data, V-JEPA2 video features score 0.849 AUC-ROC and a pose pipeline 0.509 [2]. The authors call this a system-level comparison, not a controlled one | Use an RGB video model |
| Popular Kaggle sets are copies of each other | My check of file sizes, section 3 | Remove duplicates before splitting, or the scores are fake |
| Public data is mostly staged | Dataset pages, section 3 | Real footage is held back for testing only |
| Published work rarely tests on an unseen source | [2] reports none and recommends splits with separate actors, cameras and sessions | Our headline score is on an unseen source |

**Expect this:** scores around 0.85-0.90 AUC on staged data are realistic, because published work reaches them. Scores on real footage will probably be much lower. A 95%+ accuracy claim on these datasets should be treated as a sign of leakage.

## 3. Data (public only)

| Dataset | Content | Licence | Role |
|---|---|---|---|
| MNNIT Shoplifting 2022 [3] | 182 staged clips, 640x480, 30 fps | CC BY 4.0 | Train |
| Zenodo 10149996 [4] | About 790 clips from phones and IP cameras | CC BY 4.0 | Train |
| Kaggle `omarelg/shoplifting-videos-dataset` [5] | 855 files, many repeated | Apache 2.0 according to the uploader; original source unknown | Train, after removing duplicates |
| Kaggle `mohamedhisham20/shoplifting-dataset-2-0-4-labels` [6] | 360 files, labelled normal, shoplifting, "see and let" and "take and buy" | Not specified | Train. Its two extra labels are the hard negatives we need |
| UCF-Crime [7] | 50 real shoplifting videos, plus real normal footage | Not stated on the official page | **Test only** |

**Duplicates found.** I compared exact file sizes. Matching sizes strongly suggest copies, and hashing in step 1 will confirm it.

- All 179 distinct MNNIT file sizes reappear in `vanhung23668291/retail-shoplifting-video-dataset`, which bundles MNNIT and Zenodo.
- 153 of 153 sizes in `shabahmd/shoplifting-vs-normal-dataset` match MNNIT.
- 306 of 360 sizes in the 4-label set match `omarelg`.
- `omarelg` contains 218 repeated sizes within itself.

**Considered and left out**

- **PoseLift and RetailS:** real store data, but only skeletons were released, so an RGB model cannot use them.
- **DCSASS:** cut from UCF-Crime, so training on it would contaminate the test set. It is also non-commercial.
- **RetailAction:** 21,000 real take/put/touch clips, but about 32 GB, ceiling fisheye views and no thefts. A possible v2 pretraining set.
- **MERL Shopping:** overhead lab-style view, no thefts, and a third-party listing says non-commercial.
- **Simuletic:** synthetic and non-commercial.

## 4. System design

```
camera / file -> person detector -> tracker -> 3-4 s clip per person -> video classifier -> alert rule -> saved clip -> human review
```

| Stage | Choice | Why |
|---|---|---|
| Person detector | **YOLO26n**, pretrained, not retrained | Smallest YOLO26. About 67 ms per image on a Raspberry Pi 5 CPU [10] |
| Tracker | ByteTrack | Standard, light, no training |
| Video classifier, plain CPU | **X3D-S**, pretrained on Kinetics-400 | 13 frames per clip, about 3 GFLOPs, 73.3% on Kinetics-400 [9] |
| Video classifier, Raspberry Pi 5 | **X3D-XS**, pretrained on Kinetics-400 | 4 frames per clip, about 0.9 GFLOPs, 69.1% on Kinetics-400 [9] |
| Accuracy reference (never ships) | Frozen V-JEPA2 ViT-L features with a small head | Best published approach on this data [2]. Shows how much accuracy the small model gives up |
| Alert rule | Score above threshold in 2 of 3 consecutive windows, then a cooldown | Cheap way to cut one-off false alarms |

**Two builds, one codebase.** Both classifiers use the same data, splits and training code; only the model size and frame count change. The detector and tracker are shared.

**Licence:** YOLO26 is AGPL-3.0, so the public repository will be AGPL-3.0 too. That is fine for an open portfolio project. Closed-source use later would need a paid licence or a swap to RF-DETR Nano (Apache 2.0) [8].

**Why not MoViNet?** It is a strong edge model, but the official version is TensorFlow. X3D keeps everything in PyTorch.

**Main design risk:** classifying each person's crop is my choice, and [2] used the full frame. Crops tell us *who* triggered the alert and stop the model memorising the background, but may lose context. Step 3 tests both.

## 5. Preprocessing

1. **Check files:** drop unreadable or very short clips and log what was dropped.
2. **Remove duplicates:** SHA-256 for exact copies, then perceptual hashes on sampled frames for re-encoded copies and overlapping cuts.
3. **Group:** everything linked by a duplicate match or the same original recording gets one group ID. A group never crosses a split.
4. **Fix labels:** where copies disagree, keep the more detailed 4-label version. I list the conflicts for you to decide.
5. **Normalise:** resample by timestamp to a fixed rate, because sources differ in fps.
6. **Detect and track:** extract one padded, square crop sequence per person.
7. **Window:** 13 frames (X3D-S) or 4 frames (X3D-XS) spread over about 3-4 s, with 50% overlap. Annotated thefts average about 4 s [2].
8. **Cache:** store crops as a private Kaggle dataset, so GPU time is not spent decoding video again.

**Training augmentation:** flip, crop, brightness, blur, JPEG compression, low resolution and frame dropping, to imitate poor CCTV.

## 6. Training

- **The label problem:** clips are labelled as a whole, but a theft clip also contains innocent people and ordinary moments. We use multiple-instance learning: the clip's score is the average of its top few person-windows, so the model is not told that everyone in the clip is stealing.
- **Imbalance:** balanced sampling by class and by source.
- **Schedule:** train the head first, then unfreeze the backbone at a lower learning rate. Mixed precision and early stopping on validation AUC-PR.
- **Distillation from V-JEPA2:** only if it clearly beats the X3D models. Otherwise we skip it.

**Kaggle limits we design for**

- About 30 GPU hours a week, 12-hour sessions and 20 GB of saved output, according to third-party guides. Your account settings show your actual quota.
- We target T4 x2. Reports conflict on whether P100 is still offered.
- Every run saves a checkpoint each epoch and can resume.
- The first training run is a short timing test. I will give you a GPU-hour estimate from that measurement, not a guess.

## 7. How we judge it

| Test | What it tells us |
|---|---|
| Grouped 5-fold on the training sources | Is it learning at all? |
| Leave one source out | Does it work on a camera and scene it never saw? |
| **UCF-Crime, touched once at the end** | Best available estimate for real footage |

**Metrics:** AUC-PR, AUC-ROC, recall at a fixed false-alarm rate, and **false alarms per camera-hour**. Plain accuracy is not a headline number. All results carry bootstrap confidence intervals. With only 50 real theft videos, those intervals will be wide.

The alert threshold is chosen on validation data, never on the test set.

**Known gap:** most UCF-Crime normal footage is not from shops, so its false-alarm rate is only a rough guide. A real figure needs normal footage from an actual store, which is not available for this project, so the README will say so.

## 8. Deployment

- **Export:** PyTorch to ONNX, run with OpenVINO on both targets. On this laptop CPU (4 threads) it ran X3D-S in 31 ms and X3D-XS in 11 ms per clip, against 137 and 50 ms for ONNX Runtime. Pi speed is not measured. A test checks that exported scores match PyTorch.
- **Input:** RTSP camera or video file, with automatic reconnection.
- **Output:** an SQLite event log, a short clip per alert, and one local web page to mark alerts as correct or false.
- **Improvement loop:** reviewed clips become new training data. This matters most, since a new store will not look like the public data.
- **Target devices:** a plain CPU (laptop or mini PC) and a Raspberry Pi 5. Your RTX 3050 laptop can test the CPU build.
- **Speed goal:** one camera, analysed at about 5 frames per second. The Pi may need fewer people or a smaller image. Without a physical Pi, its speed stays unmeasured and the README will say so.

## 9. Safety, privacy and law

A false alarm here can mean an innocent person being confronted, so these are requirements:

- A person reviews every alert, and the interface says "review", never "thief".
- No face recognition and no inference of age, gender or ethnicity.
- Video stays on the device. Clips are deleted after a set period, 30 days by default.
- The review page requires a login and listens only on the local machine by default.
- The model card states the data sources, the limits and the failure cases.

Rules differ by country, and I found no clear guidance on this exact use. Get local legal advice before running it on real customers.

## 10. Steps and checkpoints

| Step | Output | Continue only if |
|---|---|---|
| 1. Data audit | Clean manifest, duplicate report, fixed splits | You approve the report, and enough unique theft clips remain |
| 2. Preprocessing | Cached crops, sample images to inspect | The detector finds the person in most sampled clips |
| 3. Baselines | X3D-S on crops and on full frames, X3D-XS, plus V-JEPA2 | Clearly better than chance on an unseen source |
| 4. Main training | Tuned X3D-S and X3D-XS, error analysis | You accept the recall and false-alarm trade-off |
| 5. Final test | One UCF-Crime run, model card | Reported as it is, good or bad |
| 6. Edge app | Export, live pipeline, review page | Keeps up at about 5 frames per second on your laptop CPU, and scores match PyTorch |

If step 3 fails, the fix is better data, not a bigger model. We would stop and discuss it.

**Planned files**

```
notebooks/01_audit.ipynb  02_preprocess.ipynb  03_train.ipynb  04_evaluate_export.ipynb
theft/data.py  model.py  pipeline.py  app.py
tests/  requirements.txt  README.md  MODEL_CARD.md
```

**Who does what:** I write the code and notebooks. You run them on your Kaggle account with phone verification on, which third-party guides say GPU access needs.

## 11. Decisions made

1. **Purpose:** a public portfolio project for LinkedIn, so it is open source.
2. **Targets:** plain CPU (X3D-S) and Raspberry Pi 5 (X3D-XS).
3. **Real shop footage:** not available. UCF-Crime is the only real-world test.

**Demo video:** use only MNNIT or Zenodo clips (CC BY 4.0), with credit. Do not post UCF-Crime clips: they show real people and have no stated licence.

**Claims:** describe it as a research prototype, and quote the unseen-source score beside any staged-data score.

## 12. Not verified yet

- Duplicates are based on file size, not content.
- I have not watched the videos, so label quality is unknown.
- Zenodo's description says 790 videos, but its class counts add up to 820. The Kaggle bundle holds 794.
- Which Kaggle mirror has the complete UCF-Crime videos. The official download also exists.
- Speeds are published figures, not measurements on your hardware.

## Sources

1. RetailS paper: https://arxiv.org/abs/2603.04723
2. V-JEPA2 shoplifting paper (preprint, single run): https://arxiv.org/abs/2612.05594
3. MNNIT: https://data.mendeley.com/datasets/r3yjf35hzr
4. Zenodo: https://zenodo.org/records/10149996
5. https://www.kaggle.com/datasets/omarelg/shoplifting-videos-dataset
6. https://www.kaggle.com/datasets/mohamedhisham20/shoplifting-dataset-2-0-4-labels
7. UCF-Crime: https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/ (class count from https://arxiv.org/abs/2309.13925)
8. RF-DETR: https://github.com/roboflow/rf-detr and https://roboflow.com/blog/best-vision-models-for-edge-deployment-2
9. X3D: https://github.com/facebookresearch/pytorchvideo
10. YOLO26: https://www.ultralytics.com/blog/jetson-vs-raspberry-pi-5
11. Others: PoseLift https://github.com/TeCSAR-UNCC/PoseLift, RetailAction https://huggingface.co/datasets/standard-cognition/RetailAction, MERL https://www.merl.com/research/downloads/MERL_Shopping_Dataset, DCSASS https://www.kaggle.com/datasets/mateohervas/dcsass-dataset, Kaggle limits https://fastero.com/blog/kaggle-notebooks
