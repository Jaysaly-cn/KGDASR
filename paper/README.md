# KG-DASR in four figures

[Read the nine-page accepted manuscript](KG-DASR-AAAI27.pdf) · [Run the synthetic demo](../README.md#try-a-drier-season)

**KG-DASR: Knowledge-Guided Differentiable Auditable State Rollout for Partially Observed Systems**  
Kaijie Yu, Mengting Bian, Huijia Kang, Hongwei Yao, Jiajun Bu and Xiaoxu Cai · AAAI 2027

## 1. What happens between weather and yield?

![Figure 1. Sequence prediction and KG-DASR](../assets/fig1.png)

Compare the intermediate representations. A sequence predictor can encode
weather in latent features. KG-DASR explicitly updates named states, so you
can ask how much soil water remained on a particular day, even when the
target of interest is the final yield.

**Inspect it:** [Daily states and response channels](../kgdasr/rollout.py).

## 2. Where does the correction enter?

![Figure 2. Rollout, supervision, endpoint formation and frozen-feature correction](../assets/fig2.png)

Trace the path from the daily inputs to the structured prediction. The
readout sees a frozen trajectory and adds a residual at the endpoint. A
change in that residual cannot rewrite an earlier canopy or soil state.

**Inspect it:** [Readout architectures](../kgdasr/readout.py) and
[the frozen-feature test](../tests/test_reference.py).

## 3. What changes at each solver step?

![Figure 3. Expert responses, state-conditioned coupling, gates and the next step](../assets/fig3.png)

Follow water through the coupling head. The raw response interacts with
temperature, nitrogen and the current state. Bounded gates adjust selected
responses before the update. The new state becomes input to the next step.

**Inspect it:** [Coupling head](../kgdasr/coupling.py). In the
[synthetic example](../kgdasr/demo.py), compare `raw_water` with
`coupled_water` at the same time point.

## 4. When do drivers matter?

![Figure 4. Corn above soybean, daily responses on the left and phase-weighted contributions on the right](../assets/fig4.png)

Read across each row. The dashed and solid blue lines on the left show the
raw and coupled water responses. The panels on the right show when drivers
contribute within the shaded developmental windows. Compare the timing of
the orange heat peaks with the later light-blue radiation peaks. The right
panels have different vertical scales.

**Inspect it:** [Window sensitivities and pooling](../kgdasr/windows.py).
These are trajectories from the paper, not outputs of the untrained demo.

---

Source: Yu et al., KG-DASR, AAAI-27, Figures 1–4. Copyright © 2027,
Association for the Advancement of Artificial Intelligence. The PDF is the
authors' accepted manuscript, not the version of record. The manuscript
and figures are outside the Python source license.

