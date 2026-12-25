# Shoplifting review from CCTV

**Watches shop cameras on an ordinary CPU, saves clips of unusual movement, and leaves every decision to a person.** It comes with a strict test of how well that works in shops it has never seen. The short answer is: not well enough yet.

![The review page: four live cameras, then a saved clip being scrubbed and marked for follow-up](docs/demo.gif)

[Watch it in full quality](docs/demo.mp4) · [Results](#results) · [Run it](#run-it) · [Model card](MODEL_CARD.md) · [Licence and AI use](#licence-and-ai-use)

*A real recording of the app watching four looped videos through simulated cameras. The clips are staged and come from its own training data, so it looks better here than it would in your shop. Heads were blurred beforehand. [Credits](#data-and-credits)*

| | |
|---|---|
| **No graphics card, no cloud** | Four simulated cameras kept up on one laptop CPU. The app sends nothing anywhere. |
| **A person decides** | It shows a clip and says "look at this". It never calls anyone a thief, and does no face recognition. |
| **Tested on unseen places** | AUC falls from 0.73 to 0.60 on one source and from 0.80 to 0.59 on another when the place is new. 0.5 is guessing. |
| **Data leaks found and removed** | Hundreds of duplicates, and 18 training clips cut from the final test videos. |

> [!WARNING]
> **Do not rely on this to protect a real shop.** On real-world videos it missed more than half of the shoplifting and raised 28 to 50 false alerts an hour.

## How it works

```mermaid
flowchart LR
    A[Camera or video file] --> B[YOLO26n<br>finds people]
    B --> C[ByteTrack<br>follows each one]
    C --> D[X3D scores each<br>3.2 s of movement]
    D --> E{2 of 3 windows<br>over the threshold?}
    E -- no --> C
    E -- yes --> F[Clip saved]
    F --> G([A person reviews it])
```

| | Plain CPU | Raspberry Pi 5 |
|---|---|---|
| Classifier | X3D-S, 13 frames | X3D-XS, 4 frames |
| Laptop CPU, whole pipeline, two short clips | 1.9 to 3.3x real time | 2.7 to 2.9x real time |
| Measured on a Pi | not applicable | **no, I did not have one** |

Training labels cover whole clips, not moments, so a clip's score is the average of its three highest windows. The two exported models match PyTorch to within 0.00001.

## Run it

Python 3.11. Choose your own password of 8 or more characters.

```powershell
pip install -r requirements.txt
```
```powershell
$env:THEFT_PASSWORD = "choose-your-own"
```
```powershell
python -m theft.app --source video.mp4 --camera "Aisle 2"
```

Open http://127.0.0.1:8000 with any user name and that password. For one camera use `--source rtsp://...`; on a Raspberry Pi add `--model x3d_xs`.

- Pick a clip on the right, watch it, then press `F` (needs follow-up) or `X` (false alarm). The next clip opens by itself, and you can undo. Drag across the frames under the video to move through it, or press space to play. "Live cameras" shows what each camera sees, with a white box round everyone being followed.
- The page is only reachable from the same machine, and the app sends nothing anywhere.
- Events and clips are in `events/` and are deleted after 30 days while the app is running. They are not encrypted.
- No face recognition, and no guessing of age, gender or ethnicity.
- Get local legal advice before pointing it at real customers.

Tests: `python -m pytest tests`

### Several CCTV cameras

**Tested only with simulated cameras on one computer, never with real ones.** Given the results above, use this to try the system out, not to protect a shop.

1. Copy `cameras.example.json` to `cameras.json` and fill in each camera's RTSP address, which is in the manual of the camera or recorder. Pick its low-resolution "substream" and a view-only login.
2. Put the camera password in the environment as `CAMERA_PASSWORD`, not in the file.
3. Run `python -m theft.app --cameras cameras.json`.

The page lists every camera as connected, not connected, or too slow. Lost cameras are retried until they return. A noisy camera can have its own `"threshold"` between 0 and 1: higher means fewer alerts and more missed thefts. The newest 5,000 clips are kept, for up to 30 days.

On a 20-thread laptop CPU, every simulated camera kept up (at least 4 of the intended 5 frames a second) in short runs of under a minute with:

| Classifier | Camera picture | Most cameras tried |
|---|---|---|
| X3D-S | 640x480 | 4 |
| X3D-S | 1440x1080 | 4 |
| X3D-XS | 640x480 | 6 |

I did not look for the upper limit. All of them showed the same video with about three people in view, so busy scenes will manage fewer. The page warns you when a camera is too slow.

**To keep it running after a crash or reboot,** use Docker. Put `THEFT_PASSWORD=...` and `CAMERA_PASSWORD=...` in a file named `.env`, then run `docker compose up -d --build`. **I have not been able to build or run this container yet;** only its settings file was checked. The page stays reachable from that computer only. To open it to other computers, put an HTTPS proxy in front, because the login is otherwise sent unprotected.

**No camera?** With ffmpeg installed, this turns any video into a simulated one:

```powershell
python tools/simulate_camera.py video.mp4
```

Then use `rtsp://127.0.0.1:8554/a` as a camera address.

### Known problems

- **It can point at the wrong person.** In one test recording it boxed a bystander instead of the person putting things in a bag.
- **One unexplained crash.** The four-camera app crashed once while starting. 15 more starts of the same setup did not repeat it. The program now prints where a crash happened; if you see one, please open an issue. Docker is set to restart it.

## Results

AUC is the chance that a theft clip scores higher than a normal one: 0.5 is guessing, 1.0 is perfect.

| Source tested | X3D-S, same source also in training | X3D-S, source never seen | X3D-XS, source never seen |
|---|---|---|---|
| Store (one shop's CCTV) | 0.73 | **0.60** [0.50, 0.70] | 0.50 [0.40, 0.63] |
| Zenodo (staged, supermarkets) | 0.80 | **0.59** [0.52, 0.65] | 0.59 [0.54, 0.64] |
| MNNIT (staged, one room) | not measurable, only one room | **0.87** [0.81, 0.92] | 0.77 [0.70, 0.84] |

Brackets are 95% bootstrap intervals over recording groups. MNNIT is a single group, so its interval is over clips and is too narrow. Each number is one training run.

- **Part of the unseen-source score is not about behaviour.** Clips where no one is tracked are mostly normal. Counting only clips with a visible person, X3D-S drops to 0.56 on Store and 0.51 on Zenodo.
- **At a threshold that flags 5% of an unseen source's normal clips**, X3D-S finds 12% (Store), 15% (Zenodo) and 46% (MNNIT) of thefts. Guessing finds 5%.
- **A much larger model did not help.** Frozen V-JEPA2 ViT-L features with a small head scored 0.53, 0.59 and 0.68 on the same unseen sources.
- **Cropping to each person did help.** On full frames X3D-S scored 0.35, 0.53 and 0.55.

### Final test: UCF-Crime

**The models failed this test.** It uses 195 real-world videos, 50 of them shoplifting. It was run once, by [rules written beforehand](reports/final_test_rules.md), and nothing was retuned afterwards.

| | X3D-S | X3D-XS | Video length alone |
|---|---|---|---|
| AUC, all videos | 0.64 [0.55, 0.72] | 0.64 [0.55, 0.72] | **0.67** [0.58, 0.75] |
| AUC, only videos with a trackable person | 0.55 [0.45, 0.65] | 0.55 [0.45, 0.65] | |
| Shoplifting videos that raised an alert | 21 of 50 | 23 of 50 | |
| Normal videos that raised an alert | 49 of 145 | 47 of 145 | |
| Alerts per hour of normal video | 50 | 28 | |

Shoplifting videos in this set are longer, so simply guessing "theft" for long videos does as well as either model. Most of the normal videos are not from shops, so the alert rate is only a rough guide, but 28 to 50 false alerts an hour is far too many to use. Full numbers are in [reports/ucf_result.json](reports/ucf_result.json).

## The leaks that would have hidden this

The public datasets overlap heavily. Splitting them at random gives flattering scores. Before training I found and removed:

| Problem | Found |
|---|---|
| Exact copies inside one Kaggle set | 855 files, only 637 different ones |
| Clips cut from the UCF-Crime **test** videos, inside a training set | 18 |
| MNNIT clips that are re-saved copies of overlapping footage | 115 pairs, 69 of them across a first draft of the split |
| The same footage labelled both "theft" and "normal" | 19 pairs |
| Store clips filmed at overlapping times | 57 pairs, found by reading the on-screen clock in all 673 clips |

Copies were removed, or kept on one side of every split. `tests/test_data.py` fails if known overlapping footage crosses a split again. No footage is shared between the three training sources. A few Zenodo overlaps may remain, because the image check found 12 of 14 known overlaps when tested on the store set. The same people do reappear within a source, which is why the unseen-source column is the one to trust.

## Repeat the training

<details>
<summary>Five steps on free Kaggle GPUs, about 7 hours in total</summary>

With the `kaggle` command set up and `ME` as your Kaggle user name:

1. `python kaggle/push.py audit --user ME -d vanhung23668291/retail-shoplifting-video-dataset -d omarelg/shoplifting-videos-dataset -d mohamedhisham20/shoplifting-dataset-2-0-4-labels -d bypktt/ucf-crimes`
2. Download its output to `data/audit`, run `python -m theft.data data/audit`, and upload `data/manifest` as a private dataset named `theft-manifest`.
3. `python kaggle/push.py preprocess --gpu`, with the four datasets above and `-d ME/theft-manifest`.
4. `python kaggle/push.py train --gpu -k ME/theft-preprocess -d ME/theft-manifest --set EPOCHS=15 --set "RUNS=x3d_s:person:all;x3d_xs:person:all"`. Use `loso-store`, `loso-zenodo`, `loso-mnnit` or `cv0` to `cv4` in place of `all` for the tests above.
5. Download the results to `data/runs`, then `python tools/export.py data/runs` and `python tools/scores.py data/runs`.

</details>

## Data and credits

- **Training:** [MNNIT](https://data.mendeley.com/datasets/r3yjf35hzr) (CC BY 4.0), [Zenodo 10149996](https://zenodo.org/records/10149996) (CC BY 4.0) and two Kaggle sets of one shop ([1](https://www.kaggle.com/datasets/omarelg/shoplifting-videos-dataset), [2](https://www.kaggle.com/datasets/mohamedhisham20/shoplifting-dataset-2-0-4-labels)) whose original source is not documented.
- **Final test:** [UCF-Crime](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/). None of its footage is in this repository.
- **Demo footage:** "Shoplifting Dataset (2022) - CV Laboratory MNNIT Allahabad" by Mohd. Aquib Ansari and Dushyant Kumar Singh, and "Development of Dataset for Detection of Various Events" by Muneer Iqra and Saddique Mubbashar. Both are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I resized some clips, looped them and blurred the heads.
- **Models and font:** [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (AGPL-3.0), X3D from [PyTorchVideo](https://github.com/facebookresearch/pytorchvideo), and [Archivo](https://github.com/Omnibus-Type/Archivo) (SIL Open Font License 1.1).

## Licence and AI use

**Code: [GNU AGPL-3.0](LICENSE).** You may use, change and share it. If you share a changed version, or let people use one over a network, you must offer them its source under the same licence. It is AGPL because it builds on Ultralytics YOLO. The demo video and picture keep the CC BY 4.0 licence of their footage.

**Please do not use this repository to train AI models.** That covers its code, text, model weights and demo, and includes collecting it into training datasets. This is a request from the author and not a licence condition: the AGPL does not let me add restrictions of my own.

[PLAN.md](PLAN.md) is the original plan, and [MODEL_CARD.md](MODEL_CARD.md) covers limits and misuse.
