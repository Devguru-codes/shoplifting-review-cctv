# Rules for the UCF-Crime test, written before running it

1. Both final models are tested once, together. Nothing is retrained, retuned or re-thresholded afterwards.
2. Data: 195 videos (50 shoplifting, 145 normal, 8.97 hours), as fixed in the manifest.
3. Clip score: mean of the three highest window scores. Videos with no trackable person get the lowest score.
4. Threshold: the 95th percentile of clip scores of normal clips in each final model's own validation split.
5. Reported: AUC-ROC and AUC-PR with 95% bootstrap intervals over videos, the same on videos with a visible person,
   and, with the app's real alert rule, the share of shoplifting videos that raise an event and events per hour of normal video.
6. Trivial baseline: video length alone scores 0.67 AUC here, because shoplifting videos are longer. A model must beat this.
7. The result is published whatever it is.
