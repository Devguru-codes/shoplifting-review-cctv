# Model card: X3D-S and X3D-XS shoplifting review models

| | |
|---|---|
| Task | Score a 3.2 second crop of one person, 0 to 1, for looking like the concealment clips in the training data |
| Models | X3D-S (13 frames) and X3D-XS (4 frames), 3.8 million parameters each, pretrained on Kinetics-400 |
| Training data | 1,615 clips, 840 labelled theft: Store 673, Zenodo 780, MNNIT 162. Mostly or entirely staged |
| Final test | UCF-Crime: 50 shoplifting and 145 normal videos, 8.97 hours of video in total, used once |
| Thresholds | X3D-S 0.60, X3D-XS 0.57: 5% of normal clips flagged in validation clips from familiar sources |

## Use

**Meant for:** research, teaching, and showing a full video pipeline on a small computer.

**Not for:** accusing, stopping, searching, banning or reporting anyone; running without a person reviewing each clip; or judging staff or customers. A high score is not evidence of theft.

## Results

See the tables in [README.md](README.md). In short: near chance on two of three unseen sources.

On the real videos of UCF-Crime both scored 0.64 AUC, no better than using video length alone (0.67). They raised an alert on 21 (X3D-S) and 23 (X3D-XS) of 50 shoplifting videos, and on 49 and 47 of 145 normal ones.

## Known limits

- **New places:** expect far worse results than on the training sources. More data from the new place would be needed, and I have not tested how much.
- **False alarms:** 50 (X3D-S) and 28 (X3D-XS) an hour on 6 hours of normal UCF-Crime video, most of it not from shops. Not measured in a real shop.
- **People:** the clips show few people, in few places, and I have no information on their demographics. I did not test whether errors differ between groups, clothing or body types, or for people using mobility aids. They might.
- **Small or hidden people:** anyone under 40 pixels tall, or seen in fewer than 10 of 16 frames, is not scored at all.
- **Labels:** taken from the dataset authors at clip level. Some of the same footage carried opposite labels, which suggests other labelling mistakes remain.
- **One run each:** no repeated training, so small differences between models mean little.
- **Store data:** the original source and consent of the people filmed are not documented.
