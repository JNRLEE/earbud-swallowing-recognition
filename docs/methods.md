# Methods

The study evaluated recognition of three instructed-task classes from in-ear audio: L (dry and water swallowing), LD (jelly and cookie consumption, containing both mastication and swallowing), and NoM (No Movement). The reference labels describe tasks rather than an instrumental assessment of swallowing physiology.

## Audio and windows

Recordings were sampled at 32 kHz with 16-bit resolution. The analyzed audio had been peak-normalized. Some recordings also underwent manual removal of noise segments; this preview takes prepared audio as input and does not reconstruct those manual edits.

NoM recordings were standardized to a 15-s analysis window by center-cropping longer recordings or symmetrically zero-padding shorter recordings. Active-task recordings retained their prepared length. Inputs shorter than 4 s were repeated in the waveform domain and truncated to 4 s.

The log-mel front end uses a periodic Hann window, a 1,024-point Fourier transform, a 320-sample hop, and 64 triangular filters on the HTK mel scale from 20 Hz to 16 kHz. It returns the natural logarithm of mel power plus 0.000001. Frames are centered with reflection padding. Mel filters have no area normalization.

Entirely silent input has zero-valued spectral descriptors in the handcrafted-feature utility. This is an explicit input convention; it does not add evidence about silent active-task recordings in the study.

Training sampled one random 4-s window from each recording per epoch. Evaluation used 4-s windows with a 1-s hop, followed by an end-aligned window when needed. Window probabilities were averaged per recording. Repetition in short recordings remains a possible cue that the input was originally short.

## Network and validation

The convolutional network has four blocks with 16, 32, 64, and 128 channels. Each block contains a 3 by 3 convolution, batch normalization, a rectified linear activation, and 2 by 2 max pooling. Average and maximum pooling over valid frames produce a 256-dimensional representation, followed by dropout of 0.3 and a three-output linear layer. The model has 98,163 trainable parameters.

The study kept all recordings from one participant in the same outer fold. Five outer folds estimated performance; four inner grouped folds selected training duration. The inner splitter used a base seed of 42 plus the outer-fold index. Each inner fit ran for at most 60 epochs. The final epoch count was the median of the four best validation epochs, rounded up. Model probabilities were averaged across training seeds 0, 1, and 2.

Training used AdamW with learning rate 0.001, weight decay 0.0001, batch size 32, class-weighted cross-entropy, random gain of up to 6 dB, and time and frequency masking. Standardization statistics came only from the training partition of each fit.

Confidence intervals used 2,000 participant-clustered bootstrap samples with seed 2042. Paired model comparisons reused participant resamples. Duration-controlled L-versus-LD analysis restricted evaluation to recordings between 13.13 and 26.27 s and excluded NoM.

## Analysis provenance

The front end, architecture, primary training settings, and model selection were specified before network training. The bootstrap seed was changed from 42 to 2042 after training; this changed intervals but not predictions. The inner splitter used the outer-fold-specific seed described above. Mixed precision was used for training.

Additional representation comparisons and acoustic perturbation analyses followed separately written protocols after the primary analysis. Error patterns, per-participant results, confidence thresholds, and calibration were exploratory analyses of saved out-of-fold predictions.

The original primary-model checkpoints are unavailable. Later perturbation experiments used models retrained with the recorded epochs and seeds. These agreed with the original class predictions on 99.46% of recordings, but their macro F1 was 0.909 rather than 0.912. A retrained checkpoint should therefore be identified separately from the original model predictions. No checkpoints are included in this preview.

An exploratory whole-recording network changed its batching method after an aborted run in which one outer-test result had been seen. Its results were reported separately from the primary fixed-window analysis.

## Scope of this preview

The software currently provides reusable signal-processing, network-definition, validation, and evaluation components. It does not yet run the complete training and supplementary analyses from the manuscript. The study settings in the configuration are supplied to document the intended analysis, not to imply that those workflows have been migrated.

The study recordings were supervised and acquired in a quiet room. Continuous home recordings, speech and coughing confounds, and clinical decision making were not validated. Unknown additive noise substantially reduced recognition performance. The code should not be used to diagnose swallowing disorders or infer exercise adherence from an unvalidated setting.
