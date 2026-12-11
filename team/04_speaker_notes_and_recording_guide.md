# Speaker notes: How Many Bits Can You Lose?

Talk track for the recorded video presentation. The course allows at most 10 minutes (shorter is fine). The notes have 1114 spoken words; the per-slide times add up to about 8.5 minutes, which leaves a margin below 10:00. The team assigns the four speaker blocks. For a shorter video (about 5 minutes), skip slides 3, 5, 9, 10 (marked below) and say the research question on slide 2.

Every number here comes from `report/generated/numbers.json`, the same source as the report.

## Recording the video

1. Open `slides/EECE5644_Final_Presentation.pptx` in PowerPoint and record the narration slide by slide (Slide Show > Record Slide Show on a Mac; Record > From Beginning on Windows). A slide can be re-recorded without redoing the others, so each speaker can record their own block.
2. Export with the recorded timings and narration: File > Export > MP4 (Mac) or File > Export > Create a Video (Windows), choosing "Use Recorded Timings and Narrations".
3. A shared video call (for example Zoom) with screen sharing and cloud or local recording also works, if the team prefers to present live together.
4. Before submitting: play the whole file once, check that every voice is audible, and check that the length is at most 10:00. One team member submits it together with the report PDF and the code.

## Speaker A (assign a name): slides 1-3

### Slide 1: Title and team

Hello, we are Tanay, Saket, Shubham and Mohammad. Our project asks: how many bits can a classifier lose before it stops working? The row of squares is a stored number in memory; the red square is one flipped bit. We show what such flips do to standard classifiers and to hyperdimensional computing, and where the difference comes from. (About 25 seconds.)

### Slide 2: Motivation

Wearable devices can save energy by running their memory at a lower voltage, but then stored bits flip at random, and silently. A 32-bit float has a sign bit, 8 exponent bits and 23 mantissa bits. If bit 30, the top exponent bit, flips in the value 0.01, the value becomes about 3.4 times 10 to the 36. Nothing crashes; the model just computes with a huge wrong weight. Work on deep networks showed that such flips can change predictions. HDC, which stores long vectors of bits, is said to tolerate them. We tested that claim fairly. (About 45 seconds.)

### Slide 3: Research question  **[skip for a 5-minute video]**

Our question has two parts. How robust is binary HDC to random bit flips in its stored model, compared with standard classifiers under exactly the same faults? And which design choice makes it robust? HDC differs from logistic regression in four ways at once: a high dimension, one bit per element, one averaged prototype per class, and nearest mean after a random lifting. Our controls change one factor at a time. (About 35 seconds.)

## Speaker B (assign a name): slides 4-6

### Slide 4: HDC in one picture

Here is HDC in one picture. A window of 561 features is centered and multiplied by a fixed random plus-or-minus-one matrix P; keeping only the signs gives a hypervector of D bits. Each class keeps the signs of its summed hypervectors as one binary prototype, and retraining corrects mistakes. A new window gets the class of the nearest prototype in Hamming distance. The course connection: nearest class mean is the Bayes rule for Gaussian classes with equal priors and a shared isotropic covariance. For plus-or-minus-one vectors, the squared distance is four times the Hamming distance, so single-pass HDC is that rule after a random lifting, and nearest centroid on the raw features is the same rule without lifting. Only the six prototypes are stored, and that is where the faults go. (About 60 seconds.)

### Slide 5: Data and protocol  **[skip for a 5-minute video]**

We use the UCI Human Activity Recognition data: 30 volunteers, six activities, and 561 features per window. The official split is by volunteer: 21 people for training and 9 others for testing. As our instructor advised, we tuned every hyperparameter, including D, on seven validation folds of three volunteers. A rule fixed in advance chose D-star, the smallest D within half a point of the best: 5,000. Only then did we touch the test set, and our code logs every access. Validation predicted the test well: D-star is 1.2 points below the best D on test. (About 40 seconds.)

### Slide 6: Fault model

Every model faces one fault model: a pattern e flips each stored bit independently with probability p, and the faulty model stores b XOR e. Every model gets the same p, 30 trials per p, and the same test windows. The baselines are stored as 32-bit floats and as 8-bit integers; HDC stores one bit per prototype element. A model with more stored bits suffers more flips at the same p, as in real faulty memory. Scenario S1 hits the prototypes or weights; S2 also hits a stored copy of P. (About 45 seconds.)

## Speaker C (assign a name): slides 7-9

### Slide 7: Main result

Here is the main result: test accuracy against the flip probability p, averaged over 30 trials. The bold blue curves are binary HDC. On the left the baselines are float32: they collapse at p of 10 to the minus 4 or earlier. On the right they are int8: they last longer, but each loses 5 points before p reaches 1 percent. HDC stays flat: at D = 10,000 it keeps 89.7 percent at p = 0.1, where the best baseline has 58.3. HDC loses 5 points only at p of about 0.147, 25 times the rate the most robust baseline tolerates. One honest detail: at p = 10 to the minus 3 the int8 MLP is still more accurate, because its clean accuracy is higher. (About 55 seconds.)

### Slide 8: What makes HDC robust

Where does the robustness come from? On the left we keep the same HDC model and only change how the prototypes are stored. With 8 bits it fails at p of about 2.2 × 10^{−3}, like the int8 baselines. So 1-bit storage is the key: a flipped prototype bit changes a dot product by only 2, while a flipped high-order int8 bit moves a value by 128 steps. A larger D adds robustness on top, as the middle number shows. On the right is our instructor's prediction about the most significant bit: one top-exponent flip in a random float32 weight drops logistic regression from 96.1 to 44.4 percent, while HDC hardly notices 500 flips. The same flip in a float32 input feature breaks every model, HDC included: its robustness protects the stored model, not the input. (About 60 seconds.)

### Slide 9: Theory vs experiment  **[skip for a 5-minute video]**

We also wanted to understand the curves. When each prototype bit flips with probability p, the Hamming distance to a prototype becomes a sum of two binomials. The gap between the right and a wrong class shrinks by the factor 1 minus 2p, and the noise grows like the square root of D while the gap grows like D, so the signal-to-noise ratio grows with the square root of D. This Gaussian model, fed with each window's clean distances, predicts the measured accuracy within 1.6 points at every p and D. (About 45 seconds.)

## Speaker D (assign a name): slides 10-12

### Slide 10: Accuracy-memory trade-off  **[skip for a 5-minute video]**

Robustness has a price. On clean data HDC reaches 91.5 to 92.7 percent, the linear models and the MLP 96.0 to 96.7. Our instructor asked how a nearest-mean classifier in a high dimension compares with other methods. With real-valued class means it reaches 88.0 percent at D = 10,000 and 88.4 percent in the limit of infinite D: better than nearest centroid's 84.5 percent, but still 7.9 points below LDA. In memory, HDC at D-star needs about as much as an int8 logistic regression. And corrupting the inputs instead of the model is a different problem: there HDC has no consistent advantage. (About 45 seconds.)

### Slide 11: Takeaways and limitations

Four takeaways. First, binary HDC keeps its accuracy up to a flip rate about 25 times higher than the best standard classifier. Second, 1-bit storage matters most, and the dimension adds robustness on top. Third, to answer our instructor: the lifted nearest-mean rule beats nearest centroid but stays 7.9 points behind LDA, even with infinite D. Fourth, he was right about off-the-shelf models: one flipped exponent bit can halve a float32 model's accuracy, and in a float32 input it breaks every model. Our limits: simulated independent flips, one dataset, protected scales and code, and only nine test volunteers. (About 45 seconds.)

### Slide 12: Closing

Thank you for watching. The report has every result in detail, and our code is submitted with it. (About 10 seconds.)
