# PIMRC 2018 LSTM — replication contract

Trinh, Giupponi, Dini, *Mobile Traffic Prediction from Raw Data Using LSTM Networks*, IEEE PIMRC 2018.
Source read: `docs/Mobile_Traffic_Prediction_from_Raw_Data_Using_LSTM_Networks.pdf` (pdftotext), esp.
Sec. II-B (S(T), eq. 1), Sec. III + Fig. 4 (architecture), Sec. IV-A (evaluation, eq. 2 NRMSE),
Table I. Goal: for every choice in our LSTM baseline, record where it comes from and with what evidence.

**Status legend:** `DOCUMENTED` (stated in the paper) · `AMBIGUOUS` (stated but self-inconsistent or
under-defined) · `NOT SPECIFIED` (paper silent) · `INFERRED` (deduced from figures/results) ·
`CURRENT ARBITRARY CHOICE` (our pick, no paper basis).

Our current code: `src/liquid_traffic/models/lstm.py` (LSTMConfig defaults + `_StackedLSTM`) and the
benchmark scripts (`run_tti_lstm_*`, `run_tti_*optuna`/sanity).

| item | paper evidence | status | current implementation | action |
| --- | --- | --- | --- | --- |
| framework / library | "implementation ... in Python, using Keras and Tensorflow, as backend" (Sec. IV-A) | DOCUMENTED | **PyTorch** | **avoidable divergence — reimplement in Keras/TF** |
| input x_t | "the input x_t is the eNodeB traffic vector S(T)" (Sec. III) | DOCUMENTED (multivariate) | we ran both S(T) 7-feat and DL-only | use S(T) for the replica |
| S(T) components | eq. 1 + text: RB uplink & downlink, number of messages uplink & downlink, sum of transport block sizes, number of attached users (Sec. II-B) | DOCUMENTED but see two sub-ambiguities | rb_dl, rb_ul, n_msg_dl, n_msg_ul, tbs_dl, tbs_ul, n_rnti (7) | keep; resolve TBS & users below |
| — TBS in S(T) | "the sum of the total transport block sizes for a given timeslot T" (singular) | AMBIGUOUS (one total vs per-direction ul/dl) | two values (tbs_dl, tbs_ul) | flag; try total-only vs per-dir |
| — attached users | "number of the attached users ... RNTI refreshed after 10.15 s of inactivity" (Sec. II-A/B) | AMBIGUOUS (persistent-attachment count vs per-timeslot distinct RNTI) | n_rnti = distinct RNTI per bin | flag; not the same as "attached" |
| target dimensionality | Fig. 4 outputs labelled S(T+1)...S(T+P); Fig. 5 shows "the traffic"; abstract "multivariate prediction" | AMBIGUOUS (vector S(T+h) vs scalar traffic) | scalar tbs_dl | flag as candidate axis (see §4) |
| one-step target | "many-to-one ... observe until T, predict traffic in T+1" (Sec. III) | DOCUMENTED | y = value at T+1 | matches |
| multi-step strategy | "we delay the prediction for a chosen number of timesteps" (Sec. III/IV-B) | DOCUMENTED (direct delayed target) but P-per-model vs one multi-output NOT stated | we used direct per-horizon and multi-output at different times | pick one; DOCUMENTED only that target is delayed by P |
| K / window | "fixed number of past values (K = 10)" (Sec. IV-A) | DOCUMENTED (=10; also swept in Fig. 6/7) | K=10 window | matches |
| number of LSTM layers | Table I: LSTM Hidden Layers = 5 | DOCUMENTED | 5 | matches |
| hidden units | Table I: LSTM Hidden States = 64 | DOCUMENTED | 64 | matches |
| return_sequences (intermediate) | stacked LSTM implied ("stacked ... each layer passes features to the next") | INFERRED (True on intermediate, last timestep on final) | nn.LSTM stacked, take out[:,-1,:] | matches the implication |
| feedforward hidden layers | Table I: Feedforward Hidden Layers = 1 | DOCUMENTED (count=1) | 1 (Linear 64->64) | matches count |
| feedforward hidden width | — | NOT SPECIFIED | 64 | CURRENT ARBITRARY CHOICE |
| feedforward activation | "this feedforward layer applies the softmax activation function ... needed during training" (Sec. III) | DOCUMENTED but AMBIGUOUS (softmax is incompatible with scalar MAE regression) | ReLU on hidden, linear output | flag; do NOT silently keep ReLU-as-if-paper |
| output layer width | tied to target dimensionality (scalar vs |S(T)|) | AMBIGUOUS | 1 | resolve with target dim |
| output activation | paper "softmax" (on the feedforward); no separate output activation stated | AMBIGUOUS | linear | flag |
| loss | Table I: MAE | DOCUMENTED | MAE (L1) | matches |
| optimizer | Table I: Adam | DOCUMENTED | Adam | matches |
| learning rate | Table I: 0.001 | DOCUMENTED | 1e-3 | matches |
| epochs | Table I: 100 (text: "we fix the number of epochs to 100") | DOCUMENTED | 100 | matches (paper-protocol) |
| batch size | — | NOT SPECIFIED | 128 | CURRENT ARBITRARY CHOICE |
| shuffle | — | NOT SPECIFIED | shuffle=True (train loader) | CURRENT ARBITRARY CHOICE |
| stateful / stateless | — | NOT SPECIFIED | stateless (state reset per batch) | CURRENT ARBITRARY CHOICE |
| weight initialization | — | NOT SPECIFIED | PyTorch nn.LSTM/Linear defaults | CURRENT ARBITRARY CHOICE (Keras default = Glorot differs) |
| recurrent initialization | — | NOT SPECIFIED | PyTorch default | CURRENT ARBITRARY CHOICE (Keras default = orthogonal) |
| forget-gate bias | — | NOT SPECIFIED | PyTorch default (all-zero biases) | CURRENT ARBITRARY CHOICE (Keras unit_forget_bias=True differs) |
| dropout / recurrent dropout | — | NOT SPECIFIED | 0.0 / 0.0 | CURRENT ARBITRARY CHOICE |
| train/validation split (within 3 weeks) | "Three weeks of data are used to train and to validate ... next results related to the last week" | DOCUMENTED that val ⊂ first 3 weeks, ratio NOT SPECIFIED | our benchmark uses its own 3-fold GroupKFold | replica: pick a within-3-weeks split; ratio unknown |
| scaling / normalization | — (no mention in the paper) | NOT SPECIFIED | MinMax train-only (Paolo recollection; not in paper) | flag; MinMax is a recollection, not documented |
| NRMSE implementation | eq. 2: RMSE / x̄ (divide by the MEAN) | DOCUMENTED (=/mean) | we report RMSE in MinMax space | INFERRED mismatch: our numbers match /max not /mean (see the normalizer-artifact finding); paper WRITES /mean |
| checkpoint / early stopping | "we fix the number of epochs to 100" (no early stopping mentioned) | DOCUMENTED (fixed 100, no ES) | epoch-100 (paper-protocol) and best-val (fair) kept as SEPARATE numbers | replica = epoch 100 only |
| number of seeds / runs | — | NOT SPECIFIED | 1-3 depending on experiment | CURRENT ARBITRARY CHOICE |

## Supporting evidence from later work (NOT confirmed for PIMRC 2018)

`Federated-Time-Series-Forecasting/ml/models/lstm.py` (Pavlidis et al. 2024, same PobleSec dataset,
overlapping authors) — **SUPPORTING EVIDENCE FROM LATER PAPER — NOT CONFIRMED FOR PIMRC2018**, and it
actually DIVERGES from the 2018 description: PyTorch (not Keras), 2 LSTM layers (not 5), lstm_dropout
0.2, MLP head with ReLU (not softmax) and Xavier-uniform init, MSE loss (not MAE), stateless (zero
h0/c0 per forward). So it cannot be transferred to the 2018 replica; it only shows the group later used
PyTorch/ReLU/Xavier/MSE. No 2019 paper is present in the repo.

## Refinements (2026-08-22)

### Keras/TF version caveat (corrects the "framework" row)
Moving to Keras/TF removes the *framework* divergence, but it does NOT follow that today's Keras/TF
defaults equal the 2018 ones. What we can say without guessing:
- PIMRC 2018 (submitted ~2017/early-2018) → plausibly Keras 2.1.x on a TensorFlow 1.x backend. The
  exact version is **NOT SPECIFIED / not determinable** from the paper.
- The `keras.layers.LSTM` initializer defaults — `kernel_initializer='glorot_uniform'`,
  `recurrent_initializer='orthogonal'`, `bias_initializer='zeros'`, `unit_forget_bias=True` — and
  `Dense`'s `glorot_uniform` kernel have been **stable since early Keras 2.0**, so a modern Keras build
  very likely reproduces the 2018-era LSTM/Dense weight-init behaviour: `INFERRED` (high confidence),
  and strictly better than PyTorch defaults (which differ: no unit-forget-bias, non-orthogonal recurrent).
- Version-sensitive numerics we should NOT assume identical: `Adam` epsilon default (1e-8 vs 1e-7 across
  TF versions), fused-RNN vs pure-Keras kernels, float32 reductions. Mark anything depending on these
  `INFERRED/NOT SPECIFIED`. So: Keras gets us the paper's *stated* stack and its stable init defaults,
  not a guaranteed bit-exact 2018 environment.

### Softmax re-analysis (corrects the "feedforward activation" row)
The paper: "the output of the LSTM ... is passed to a fully connected neural network ... this
feedforward layer applies the softmax activation function, which is needed during the training phase".
Table I: `Feedforward Hidden Layers = 1`. Enumerate the technically-sensible readings:
- **Degenerate — REJECTED:** softmax on a scalar OUTPUT. softmax of a length-1 vector ≡ 1, so the model
  could only ever output the constant 1. Not buildable; do NOT create this variant (as instructed).
- **Reading (i) — loose wording for a linear regression output.** MAE loss, continuous traffic targets
  (Fig. 5 shows continuous magnitudes), and eq. 2 NRMSE all imply a real-valued regression, which a
  softmax output cannot produce. Many papers write "softmax" loosely for "the final dense layer". This
  is the most likely intent → head = FF hidden (some activation) then a **linear** output.
- **Reading (ii) — softmax is the activation of the single FEEDFORWARD HIDDEN layer** (the "feedforward
  layer" the sentence names = the 1 hidden FF layer in Table I), followed by a linear output. softmax
  over the 64 hidden units is non-degenerate (a 64-way normalization of the hidden representation) and
  is literally "this feedforward layer applies softmax". Unusual but buildable and text-supported.
- **Reading (iii) — softmax on a multivariate output S(T+h).** Non-degenerate in shape, but S(T+h)'s
  components are heterogeneous magnitudes (RB, msgs, TBS, users), not a simplex; MAE against softmax
  outputs (summing to 1) cannot match arbitrary magnitudes unless targets are renormalized to sum-1,
  which the paper never states. REJECTED as not sensible.
- **Verdict:** `AMBIGUOUS` between (i) linear-output and (ii) softmax-on-FF-hidden. These are exactly
  candidates A and C below. Not resolvable from the text; kept explicit, never silently chosen.

## Corrections (2026-08-22, pre-training)

1. **S(T) = 7 features is INFERRED (strong), not DOCUMENTED.** The paper documents the *multivariate*
   input and lists RB ul/dl, messages ul/dl, aggregated TBS, attached users — but the UL/DL split of
   TBS in that sentence ("the sum of the total transport block sizes") is NOT stated as unequivocally
   as the RB/messages split. rb_dl,rb_ul,msg_dl,msg_ul,tbs_dl,tbs_ul,users (=7) is highly plausible;
   the later authors' work uses TBSdown/TBSup = SUPPORTING EVIDENCE, not proof for 2018. So `input_dim=7`
   is INFERRED (strong), and TBS-per-direction-vs-total stays an open feature ambiguity.
2. **Fig. 4 also creates a multi-step STRATEGY ambiguity, not only an output-dimensionality one.** The
   figure shows observed S(T-K..T) and future predictions S(T+1),S(T+2),...,S(T+P); combined with the
   text "in the multi-step prediction, we delay the prediction for a chosen number of timesteps", the
   implementation is under-specified between: (a) a separate DIRECT model per horizon h; (b) a single
   model emitting a future SEQUENCE; (c) autoregressive ROLLOUT; (d) a single delayed-target model.
   We do NOT decide this now. The FIRST replica is restricted to **one-step (h=1)**, where the paper is
   clear (many-to-one, K observations, predict the next timeslot). Fig. 8-9 multi-step is deferred.
3. **Candidate C (softmax on the FF hidden) is a LITERAL-TEXT DIAGNOSTIC, not a peer of A/B.** A (scalar
   DL, linear head) and B (vector S(T+h), linear head) are the two principal structural reconstructions.
   The paper does say the feedforward "applies the softmax activation function", yet simultaneously
   describes it as a regression stage trained with MAE; C reproduces the literal wording but is a much
   more speculative reading, so it is run only as a diagnostic, never on the same footing as A/B.
