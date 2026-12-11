# Q&A preparation: How Many Bits Can You Lose?

Likely questions with short, honest answers. Numbers come from the same results as the report.

**1. Why inject faults into the stored model and not into the input data?**

Our research question is about memory errors. The model stays in memory for the whole life of the device, so its bits are exposed to faults for years; a sensor window is new every 2.56 seconds. Corrupting the inputs tests a different property, robustness to noisy sensors. We ran that test too (report Section 5.2.9): there HDC has no consistent advantage. Under Gaussian noise it loses a little less than logistic regression and the MLP, but with 40% of the features set to 0 it keeps 47.0% while logistic regression keeps 82.6%.

**2. Does flipping the most significant bit of an input feature destroy the models too?**

It depends on the input format. In float32, yes, for every model: flipping bit 30 of one feature multiplies it by 2^128 (about 3.4 x 10^38), and with one such feature per window the baselines fall to 16.8-17.7% and HDC to 19.8-20.1%, close to a constant guess. The huge feature dominates every score; in HDC, P(x - mu) is dominated by one column of P, so the hypervector no longer depends on the window. In int8 the damage is bounded, because a bit-7 flip moves a feature by 128 steps (about 1.0): one flipped feature per window costs at most 0.7 points, ten cost 0.8-7.9. HDC's robustness protects the stored model, not the input.

**3. Why split by volunteer instead of at random?**

Windows overlap by 50% and come from the same people, so a random split puts nearly identical windows in training and validation and inflates the scores. The official test set is a different group of volunteers, so we tuned on 7 folds of 3 training volunteers each and tested once on the 9 test volunteers.

**4. How do you know the test set did not influence your choices?**

Only scripts run with a --final flag can load it, and every load is written to a log. The log has 8 entries: a one-time integrity check of the downloaded files; the three final-stage scripts, after every choice was fixed; their re-run after we fixed a bug in a post-processing step (every trial reproduced exactly); and one run that added two analyses on the fixed models (the nearest-mean comparison and float32 input flips). D* was chosen by a rule fixed in advance on the validation folds, and validation predicted the test well: D* is 1.2 points below the best D on test, and the best baseline on validation (LDA) is 0.4 points below the best on test.

**5. Why int8, and why per-tensor quantization?**

Int8 is the standard compressed format for models on small devices, and it is the natural competitor of 1-bit HDC. Symmetric per-tensor quantization is the simplest scheme. It costs at most 0.2 points of clean accuracy, except for LDA, which falls to 56.4% because its coefficients are large and cancel each other. Per-channel scales would likely help LDA.

**6. Is it fair to keep the HDC projection matrix fault-free?**

In scenario S1 we assume that hardware rebuilds the random matrix on the fly instead of storing it, which published HDC hardware does (Schmuck et al.). Scenario S2 drops that assumption and stores the matrix in the same faulty memory. HDC then loses some robustness (AUC at D = 10,000 from 0.908 to 0.879), but it is still far ahead of every baseline: 84.6% at p = 0.1.

**7. Is the same flip probability fair to models of different sizes?**

Yes for our question: all models would sit in the same memory, where each bit fails with the same probability, so a model with more bits suffers more flips. That is a real cost of a large model. The MSB experiment (E2) also counts flips directly: one top-exponent flip in a random float32 weight lowers logistic regression from 96.1% to 44.4%.

**8. Why is HDC less accurate on clean data?**

The projection is random, not learned, and the model stores only the signs of six prototypes. Even with retraining, a nearest-prototype rule in Hamming space is less flexible than a trained linear model or MLP. The gap is 3.6 to 4.8 points against LDA (McNemar p < 10^-6).

**9. How does a nearest-mean classifier in a high dimension compare with other methods? (the instructor's question)**

With real-valued class means of the lifted vectors it reaches 85.4% at D = 256, 88.0% at D = 10,000, and 88.4% in the limit of infinite D, which we compute through the arc-cosine kernel. Nearest centroid without lifting has 84.5%, and LDA, logistic regression, the SVM and the MLP have 96.0-96.7%. So the lifting closes a quarter to a third of the gap (33% on test, 26% on validation), and a larger D cannot close the rest. Retraining the prototypes on the same lifted vectors adds 3.6-4.7 points. A nearest-mean rule assumes a shared isotropic covariance; more dimensions do not remove that assumption.

**10. What does the lifting / Bayes view add?**

Nearest centroid is the Bayes rule for Gaussian classes with equal priors and a shared isotropic covariance. For plus-or-minus-one vectors the squared distance is four times the Hamming distance, so single-pass HDC is the same nearest-mean rule applied to a random sign lifting, which approximates an angular (arc-cosine) kernel; retraining then tunes the prototypes. The lifting raises accuracy over nearest centroid on the raw features (87.2% vs 84.5% without retraining; significant over windows but not over volunteers), but none of our controls shows a robustness gain from it.

**11. Then where does HDC's robustness come from?**

From 1-bit storage first: the same HDC model stored with 8-bit prototypes loses 5 points at p of about 2.2 × 10^{−3}, like the int8 baselines. A flipped bit changes one dot product by exactly 2 out of D, while a flipped high-order bit in an int8 value moves it by 128 steps. The dimension adds robustness on top: the AUC grows from 0.798 at D = 256 to 0.913 at D = 20,000.

**12. Does retraining make HDC less robust?**

It depends on the flip rate. Retraining adds 4.3 points of clean accuracy and a higher AUC (0.884 vs 0.863), but from p = 0.1 upward the single-pass model is more accurate, and its p@5 is higher (0.244 vs 0.0843). Retraining shrinks the margins of correctly classified windows (median 0.017 vs 0.034 of D), and small margins flip first under faults.

**13. Why did you pick D = 5,000 and not 10,000?**

A rule fixed before the experiments: the smallest D whose validation accuracy is within 0.5 points of the best. D = 5,000 met it. We also report D = 10,000, the setting of our proposal, everywhere.

**14. How good is your theory?**

Each prototype flip changes a Hamming distance by plus or minus one, so the faulty distances are sums of binomials with mean Ham(1 - 2p) + Dp and variance Dp(1 - p). A Gaussian model built from each test window's clean distances predicts the measured accuracy within 1.6 points at every p and D. The remaining gap comes from ties, Monte Carlo noise, and the shared fault pattern within a trial.

**15. What would change on real hardware?**

Real faults can be correlated (bursts, stuck-at cells), can depend on the bit value, and can hit the code or the scales we protected. Real float32 arithmetic would also overflow more often than our float64 evaluation, which can only make the float32 baselines worse. HDC hardware would use XOR and popcount instead of our floating-point matrix products, so our timing numbers are not hardware numbers.

**16. What are the main limitations?**

Simulated, independent flips; one dataset with engineered features; protected scales and code; per-tensor int8 only; and only 9 test volunteers, so intervals over windows understate the variation between people (we also report volunteer-level intervals). The selected retraining epochs for small D sit at the edge of the grid.

**17. Did you use AI tools?**

[Left blank on purpose: answer with the AI-use statement the team writes into the report at submission.]
