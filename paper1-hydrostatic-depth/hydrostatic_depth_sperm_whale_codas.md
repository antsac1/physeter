# Hydrostatic depth accounts for coda-type and vessel-noise shifts in sperm whale formant patterns

Antoni Sacewicz
Independent researcher
Contact: a.sacewicz@solitontech.io
Date: December 30, 2026
Code: https://github.com/antsac1/physeter (and code/reproduce.py in this Zenodo deposit)

## Abstract

Recent papers describe two vowel-like spectral patterns in Eastern Caribbean sperm whale codas, labeled a and i, and report fewer i-codas in 5R1 codas and during vessel noise. Beguš et al. (2025) previously checked diving depth and reported a linear Pearson correlation of r = 0.59 between depth and spectral peak frequency. Here I align 27 Dominica suction-cup archival tag (DTAG) records (253.1 sensor-hours at 10 Hz) from Jacobs et al. (2024) with 3,933 annotated codas from Assayag et al. (2026) and 1,074 focal vowel-labeled codas from Beguš et al. (2025, 2026) and Diamant et al. (2026). Because gas volume shrinks hyperbolically as 1/(1 + z/10) under Boyle's law, a linear correlation understates the shallow depth drop. The share of focal i-codas falls from 86.3% at 0 to 3 m to 9.6% at 15 to 20 m and 0.6% at 50 to 100 m. In restricted maximum likelihood mixed-effects models, first-formant peak f1pk increases with log(1 + z/10) across all focal codas (alpha = +0.221, z = +24.62, p = 8.71e-134, 19 tags) and inside a-codas alone (n = 677, alpha = +0.126, z = +15.26, p = 1.48e-52), while body pitch is non-significant. In a deployment-clustered logistic model of i-coda probability (n = 1,074, 21 tags), adding log(1 + z/10) (beta = -1.914, z = -3.05, p = 0.0023) moves both 5R1 (p = 0.0031 to 0.658) and vessel noise (p = 0.203 to 0.492) to null. Focal whales emit 5R1 in 0.0% of codas at 0 to 10 m (0/419), 0.0% when level or ascending at 50 m or deeper (0/182), and 56.7% during steep descents at 100 m or deeper (n = 307, within-tag Wilcoxon p = 0.0015). Direct-pulse 2.7 ms crops (n = 5,483 DTAG clicks) rule out surface-echo comb filtering (rho = +0.794). At constant shallow depth (0 to 10 m, depth change below 2 m), whales still switch between a and i after longer pauses (8.89 s versus 4.28 s, cluster-robust z = +4.29, p = 1.75e-5). Hydrostatic depth constrains where i-codas occur without making shallow switching purely passive.

## 1. Introduction

Three recent open-data papers study spectral structure below 10 kHz in sperm whale (*Physeter macrocephalus*) codas recorded off Dominica between 2014 and 2016. Beguš et al. (2025) identified a single-peak a-coda near 5.8 kHz and a two-peak i-coda near 3.8 kHz and 6.6 kHz. Beguš et al. (2026) then reported interactions between coda rhythm type and vowel category, including a strong bias of 5R1 codas toward a. Diamant et al. (2026) reported that ship underwater radiated noise shifts codas from i toward a and shortens coda duration.

Beguš et al. (2025) checked whether movement or diving depth could explain spectral variation. They reported a linear Pearson correlation of r = 0.59 between depth and spectral peak (r = -0.26 for pitch) and noted that ambient pressure compresses air volume in the nasal complex. Spisländer (2025) cited that r = 0.59 value in a preprint to argue that passive Boyle's law compression explains the formant categories. Neither Beguš et al. (2026) nor Diamant et al. (2026) included diving depth as a covariate in their models of 5R1 interactions or vessel noise.

Under Boyle's law, gas volume shrinks hyperbolically as V/V0 = 1/(1 + z/10), where z is depth in meters. Seventy-one percent of the volume drop between 0 and 1,000 m happens in the first 25 m. A linear correlation across 0 to 500 m misses most of that shallow drop. Jacobs et al. (2024) released 10 Hz DTAG depth, pitch, roll, heading, and acceleration records for 27 of these exact Dominica deployments on Mendeley Data. Joining those continuous sensor tracks onto the published coda tables allows direct tests of depth and dive phase.

This note answers five questions using public Dominica datasets:

1. How strongly do i-coda probability and continuous first-formant peak f1pk scale with nonlinear pressure log(1 + z/10) under deployment-clustered and whale-clustered models?
2. Do the 5R1 vowel interaction in Beguš et al. (2026) and the vessel-noise shift in Diamant et al. (2026) remain significant after controlling for log(1 + z/10) and deployment clustering?
3. Can surface-reflection comb filtering or DTAG hydrophone pressure sensitivity explain the depth shift?
4. Do whales switch between a and i when depth stays within 2 m near the ocean surface?
5. What do cluster-robust checks show for 5R1 dive-phase usage, adult body size (IPI) versus 1+1+3 usage, encounter-level rubato (Sharma et al. 2024), and raw click carrier phase?

## 2. Data and methods

All analyses use five public datasets collected from Eastern Caribbean Clan 1 (EC1) sperm whales off Dominica:

- **Jacobs et al. (2024) DTAG and array deposit.** Twenty-seven DTAG PRH .mat files (10 Hz depth, pitch, roll, heading, and triaxial acceleration, 253.1 sensor-hours across 2014 to 2016) and 30 five-channel 288 kHz vertical hydrophone array WAV recordings (80 m aperture) from Mendeley Data (doi:10.17632/msvscjgtfp.2).
- **Assayag et al. (2026) Dominica coda table.** A set of 3,933 annotated codas with tag identifiers, tag-on timestamps, focal flags, whale names, IDN codes, and per-click inter-pulse intervals (IPI1 to IPI40). All 3,933 codas matched 23 of the 27 DTAG PRH files at 0.1 s resolution.
- **Beguš et al. (2025, 2026) and Diamant et al. (2026) vowel and vessel-noise tables.** Public focal metadata (`focal-coarticulation-metadata.csv`) and ship-noise coda tables with f1pk, f2pk, automated and hand-verified a and i categories, coda types, and underwater radiated noise (URN). Joining by coda number matched 1,074 focal a or i codas across 21 deployments (15 named whales) and 1,097 focal codas with non-null f1pk across 19 deployments (13 whales).
- **Dominica Sperm Whale Project raw audio (`orrp/DSWP`).** Three hundred evenly spaced on-body Dominica DTAG coda WAV clips from Hugging Face (5,483 non-echo clicks resampled to 48 kHz).
- **Konrad Photo-ID and Sharma et al. (2024) dialogue archives.** Konrad's 2005 to 2016 Photo-ID catalog (25,001 sightings with IDN and Class age codes) and `sperm-whale-dialogues.csv` (3,840 bursts across multi-whale encounters).

For each coda timestamp in a DTAG deployment, I computed median depth z, median pitch, median absolute pitch, and local vertical velocity dz/dt over a centered 2 s window. Continuous formant models use restricted maximum likelihood linear mixed-effects models (REML MixedLM in statsmodels) with random intercepts grouped by deployment and separately by whale. Binary outcome models use binomial generalized linear models with cluster-robust sandwich standard errors grouped by deployment and by whale. I computed Benjamini-Hochberg false discovery rate q-values across all 16 confirmatory tests (Table 2).

## 3. Results

### 3.1 Hydrostatic pressure and continuous formant scaling

The proportion of focal i-codas drops across the upper 25 m of the water column and follows Boyle's law fractional volume 1/(1 + z/10) (Figure 1A). Observed i-coda rates are 86.3% at 0 to 3 m (median depth 1.8 m, n = 95, Boyle prediction 84.5%), 86.0% at 3 to 6 m (4.1 m, n = 93), 56.1% at 6 to 10 m (7.6 m, n = 98, Boyle 57.0%), 44.8% at 10 to 15 m (12.3 m, n = 96, Boyle 44.9%), 9.6% at 15 to 20 m (17.1 m, n = 104), 4.3% at 20 to 30 m (n = 23), 2.4% at 30 to 50 m (n = 41), and 0.6% at 50 to 100 m (1/173). Below 100 m, i-codas appear in 10.4% of codas at 100 to 200 m (n = 269) and 9.8% at 200 to 600 m (n = 82). All 36 i-codas at 100 m or deeper are hand-confirmed as i. Their formant peaks shift upward relative to shallow i-codas (f1pk median 4,453 Hz versus 3,516 Hz, p = 2.05e-4; f2pk median 7,031 Hz versus 6,328 Hz, p = 4.14e-7).

Continuous first-formant peak frequency f1pk increases monotonically with ambient pressure across all focal codas and inside each vowel category alone (Figure 1B). Because a-codas have a single spectral peak, testing f1pk strictly inside a-codas avoids circularity from the two-peak i definition. I fit REML mixed-effects models of log(f1pk) on log(1 + z/10) and |pitch| across three subsets:

- **All focal codas with f1pk (n = 1,097, 19 tags, 13 whales).** Grouped by deployment, the pressure exponent is alpha = +0.2206 +/- 0.0090 (z = +24.62, p = 8.71e-134, q = 6.97e-133). Grouped by whale, alpha = +0.2226 (z = +24.55, p = 4.01e-133). Body pitch is not significant (p = 0.200). A 1,000-resample whale-clustered bootstrap gives a 95% confidence interval of [+0.520, +0.818] for Spearman rho(z, f1pk).
- **Strictly a-codas (n = 677, 19 tags, 13 whales).** Grouped by deployment, alpha = +0.1255 +/- 0.0082 (z = +15.26, p = 1.48e-52, q = 7.87e-52). Grouped by whale, alpha = +0.1234 (z = +14.75, p = 2.97e-49). Body pitch is not significant (p = 0.351). Median f1pk rises from 5,625 Hz below 10 m to 6,562 Hz at 50 to 100 m and 6,797 Hz at 100 m or deeper.
- **Strictly i-codas (n = 244, 13 tags, 9 whales).** Grouped by deployment, alpha = +0.0506 +/- 0.0140 (z = +3.62, p = 2.91e-4, q = 9.31e-4). Grouped by whale, alpha = +0.0544 (z = +3.90, p = 9.72e-5).

The fitted scaling exponent (alpha = 0.126 inside a-codas) sits well below the 0.83 exponent of a free Minnaert gas bubble and the 0.50 exponent of a rigid-wall Helmholtz resonator. That sub-linear slope fits a tissue-damped, skull-supported pneumatic cavity whose compliant air volume collapses across 0 to 25 m and stiffens at depth (Madsen et al. 2002, 2023; Zimmer et al. 2005). Pitch-matched checks confirm that body angle does not explain the shift. Among strictly flat codas (|pitch| <= 20 degrees), f1pk rises from 3,750 Hz (67.8% i, n = 149) at 0 to 6 m to 5,625 Hz (7.9% i, n = 114) at 14 to 30 m (Mann-Whitney p = 2.75e-23).

![Figure 1: Hydrostatic depth, continuous formant scaling, and cluster-robust logistic models](figures/fig1_hydrostatic_pressure_and_confounds.png)

**Figure 1.** Hydrostatic pressure and Dominica sperm whale coda formants. (A) Observed share of focal i-codas across ten depth bins (n = 1,074, 21 tags, 95% binomial CIs) plotted with Boyle's law fractional volume 1/(1 + z/10). (B) Continuous first-formant peak f1pk against ambient pressure 1 + z/10 separately for a-codas (n = 677) and i-codas (n = 244) with log-log power-law fits. (C) Cluster-robust logistic regression log-odds (beta and 95% CI, clustered by deployment) predicting P(i-coda) before and after adding log(1 + z/10) and |pitch|.

### 3.2 Depth confounding of coda-type and vessel-noise effects

Table 1 reports cluster-robust binomial GLMs predicting P(i-coda) across all 1,074 focal codas with vessel-noise annotations (21 deployments, 15 whales). Without depth in the model, 5R1 has a strong negative association with i-codas (beta = -2.117, z = -2.95, p = 0.0031). This reproduces the pattern reported by Beguš et al. (2026). Vessel noise is negative and already non-significant once standard errors are clustered by deployment (beta = -0.540, z = -1.27, p = 0.203).

Adding log(1 + z/10) and |pitch| absorbs the entire effect (Figure 1C). Hydrostatic pressure stays negative when clustered by deployment (beta = -1.914, z = -3.05, p = 0.0023, q = 0.0053) and by whale (z = -3.02, p = 0.0025). Both 5R1 (beta = -0.434, z = -0.44, p = 0.658; by whale p = 0.665) and vessel noise (beta = -0.269, z = -0.69, p = 0.492; by whale p = 0.556) become indistinguishable from zero.

**Table 1.** Cluster-robust binomial logistic models predicting P(i-coda) (n = 1,074 focal codas, 21 deployments, 15 whales).

| Model specification | Predictor | Log-odds beta | Cluster SE | z | p |
|---|---|---:|---:|---:|---:|
| Without depth (clustered by tag) | 5R1 coda | -2.117 | 0.717 | -2.95 | 0.0031 |
| Without depth (clustered by tag) | Vessel noise (URN = 1) | -0.540 | 0.425 | -1.27 | 0.203 |
| With depth (clustered by tag) | log(1 + z/10) | -1.914 | 0.628 | -3.05 | 0.0023 |
| With depth (clustered by tag) | 5R1 coda | -0.434 | 0.980 | -0.44 | 0.658 |
| With depth (clustered by tag) | Vessel noise (URN = 1) | -0.269 | 0.391 | -0.69 | 0.492 |
| With depth (clustered by tag) | Absolute pitch (degrees) | +0.016 | 0.012 | +1.38 | 0.168 |
| With depth (clustered by whale) | log(1 + z/10) | -1.914 | 0.634 | -3.02 | 0.0025 |
| With depth (clustered by whale) | 5R1 coda | -0.434 | 1.002 | -0.43 | 0.665 |
| With depth (clustered by whale) | Vessel noise (URN = 1) | -0.269 | 0.456 | -0.59 | 0.556 |

Two physical patterns explain why depth confounds both 2026 findings.

First, 5R1 occurs almost exclusively during steep downward dives (Figure 2A). Across all 1,423 focal codas with depth and velocity data, 5R1 accounts for 0.0% of codas at 0 to 10 m (0/419) and 0.0% of codas at 50 m or deeper when whales are level or ascending (0/182, dz/dt <= 0.3 m/s). Non-focal codas recorded at 0 to 10 m also show almost zero 5R1 (0.45%, 3/671). This rules out focal-assignment bias. During steep descents (dz/dt > 0.3 m/s, median pitch -73 degrees), 5R1 rises to 36.5% at 50 to 100 m (n = 167) and 56.7% at 100 m or deeper (n = 307). Within the same tag deployment (18 tags with both deep descending and non-descending codas), 5R1 is higher on descent in 13 of 18 tags and lower in 0 of 18 tags, with 5 ties at 0%. The median within-tag jump is +40.5 percentage points (Wilcoxon p = 0.0015, q = 0.0039). Because 5R1 occurs deep in the Boyle-compressed zone, unstratified comparisons make 5R1 look biased toward a-codas.

Second, during active vessel noise (URN = 1), tagged whales are five times deeper than during quiet periods (median 84.1 m versus 16.7 m, median |pitch| 69.0 degrees versus 19.7 degrees). Restricted to flat shallow codas (0 to 25 m, |pitch| <= 30 degrees), quiet codas (56.7% i) and vessel-noise codas (55.7% i) show no difference (p = 0.878). Inside deep descending codas (z >= 40 m, dz/dt > 0.3 m/s, n = 489, 21 tags), a pooled vessel-noise increase in 5R1 (40.8% to 55.1%) does not survive deployment clustering (beta = +0.535, z = +1.27, p = 0.206) or within-tag pairing (median change +0.6 percentage points across 7 tags, Wilcoxon p = 0.313).

### 3.3 Hardware and surface-reflection controls

Two instrument artifacts could create a depth correlation with formant peaks. First, hydrostatic pressure could alter DTAG hydrophone sensitivity. Tank calibrations of DTAG transducers at the Naval Undersea Warfare Center up to 5.5 MPa (roughly 550 m depth) established that pressure does not shift hydrophone response across this band (Johnson and Tyack 2003; Tyack et al. 2011). In addition, an independent raw-waveform sparse autoencoder trained on the fixed-depth 80 m vertical array from Jacobs et al. (2024) separated clicks with an 8 ms surface bounce from deeper clicks along a 1.6 to 2.4 kHz spectral axis without any on-body tag coupling.

Second, when a whale is at 0 to 10 m, surface-reflected echoes arrive 2.7 to 13.3 ms after the direct pulse p0. Those echoes can enter a 16 ms spectral window and create comb-filter notches. To test this, I extracted spectra from 5,483 non-echo on-body Dominica DTAG clicks (`orrp/DSWP`) using both a full 16 ms window (-2 to +14 ms) and a 2.7 ms direct-pulse crop (-0.5 to +2.2 ms). The 2.7 ms crop physically excludes all surface reflections for whales deeper than 2.0 m (Figure 2B). The low-to-high band energy ratio (2.2 to 4.3 kHz divided by 4.8 to 7.2 kHz) correlates at rho = +0.794 (p < 1e-300) between the 16 ms window and the 2.7 ms direct-pulse crop. Across 10,931 clicks from all 30 recordings on the 80 m vertical array, the same correlation is rho = +0.818. Inside the 2.7 ms direct pulse alone, the top and bottom quartiles separate by +18.98 dB (median peak 2,438 Hz versus 6,656 Hz, p < 1e-300), and 65.5% of clicks retain two-peak structure. The a and i spectral filter originates inside the direct click pulse p0, not from ocean-surface interference.

### 3.4 Voluntary modulation at constant shallow depth

Hydrostatic pressure sets the shallow operating zone for i-codas, yet it does not account for all shallow switching. Across 230 consecutive focal coda pairs at 0 to 10 m where depth changed by less than 2.0 m between codas (13 tags, 17 a-to-i or i-to-a switches), whales still switch vowel categories. Switches follow longer pauses than repeats (median 8.89 s versus 4.28 s). A cluster-robust binomial GLM predicting switches from log(1 + dt) confirms this pattern (beta = +1.609, z = +4.29, p = 1.75e-5, q = 7.01e-5). This result aligns with the shallow-switching examples in Beguš et al. (2025) and argues against claims that sperm whale coda formants are 100% passive depth artifacts (Spisländer 2025).

![Figure 2: 5R1 dive-phase exclusivity, direct-pulse p0 crop, and adult IPI adherence](figures/fig2_5r1_descent_p0_crop_and_controls.png)

**Figure 2.** Dive-phase, direct-pulse, and individual-size controls. (A) 5R1 fraction across shallow focal (n = 419), shallow non-focal (n = 671), deep level or ascending (n = 182), mid-depth descending (n = 167), and deep descending (n = 307) codas. (B) Median peak frequency inside the 2.7 ms direct-pulse p0-only crop (n = 5,483 DTAG clicks), which excludes surface reflections deeper than 2 m. (C) Surface (<= 25 m) focal 1+1+3 coda fraction versus median nose-bounce inter-pulse interval (IPI) across all eight named whales with at least 10 surface codas. All eight are confirmed adults (Class A) in Konrad's 2014 to 2016 Photo-ID records.

### 3.5 Additional methodological checks on the Dominica datasets

Three secondary checks on these public datasets clarify body-size trends, rhythm coupling, and raw waveform phase (Table 2).

1. **Adult body size and surface 1+1+3 usage.** Among the 8 named focal whales with at least 10 shallow codas (z <= 25 m), median click IPI (a physical proxy for head size, Growcott et al. 2011) correlates positively with surface 1+1+3 clan-badge usage (Spearman rho = +0.810, p = 0.0149, q = 0.0298, Figure 2C). Konrad's 2005 to 2016 Photo-ID catalog lists all 8 whales (Soursop, TBB, Sally, Atwood, Laius, Soph, Fork, Pinchy) as adults (Class A) in 2014 to 2016, first sighted between 2005 and 2009. Because n = 8 is small, and restricting to the 5 females never sighted as calves or juveniles gives rho = +0.500 (p = 0.39), this gradient needs testing on larger adult samples.
2. **Encounter-level rubato check (Sharma et al. 2024).** Pooling coda durations across exchanges in `sperm-whale-dialogues.csv` produces strong cross-whale duration prediction (R^2 = +0.741). Shifting non-anchor whales by irrational 7 to 35 s offsets still preserves R^2 = +0.708 because slow bout-level tempo regimes last several minutes. Evaluated strictly within each independent encounter (n = 56 to 58 encounters) against 20 averaged time-shift nulls per recording, within-encounter cross-whale duration matching does not reach significance for raw duration (delta = +0.081, Wilcoxon p = 0.138), rolling-60 s detrended duration (delta = +0.079, p = 0.277), or consecutive duration-change matching (real rho = +0.035 versus null -0.022, p = 0.062, q = 0.110).
3. **Strictly causal raw-waveform phase null.** I tested whether carrier phase inside 48 kHz clicks predicts the next click's timing (log dt) or low-band peak frequency beyond seven scalar predictors (previous interval, current and previous low-band pitch, IPI, spectral tilt, SNR, and centroid). I trained regularized residual 1D convolutional networks leave-clip-out on clicks cropped to -6 to +10 ms with next interval >= 40 ms. This guarantees a 30 ms causal gap before the next click. Across 2,925 on-body DTAG click pairs, 7,667 80 m array click pairs, and 762 80 m array burst pairs, adding raw phase-preserving waveforms gave zero out-of-sample gain over frozen scalar gradient-boosted trees (delta R^2 = -0.0063 to +0.0034). That matches time-reversed and phase-scrambled controls. Uncropped 32 ms windows (+/- 16 ms) with next interval >= 15 ms produced a spurious +0.074 R^2 phase lift because fast next clicks leaked into the right edge of the window.

**Table 2.** Global Benjamini-Hochberg FDR summary across all 16 confirmatory tests (q < 0.05 marks FDR-passing results).

| Confirmatory test | Method and clustering unit | Raw p | BH-FDR q |
|---|---|---:|---:|
| log(f1pk) on log(1 + z/10), all focal a and i (n = 1,097) | REML MixedLM (19 tags) | 8.71e-134 | 6.97e-133 |
| log(f1pk) on log(1 + z/10), strictly a-codas (n = 677) | REML MixedLM (19 tags) | 1.48e-52 | 7.87e-52 |
| Direct-pulse 2.7 ms p0 separation (n = 5,483 DTAG clicks) | Mann-Whitney (i-like vs. a-like) | < 1e-300 | < 1e-300 |
| Constant-depth 0 to 10 m a/i switch pause (n = 230 pairs) | Cluster-GLM (13 tags) | 1.75e-5 | 7.01e-5 |
| log(f1pk) on log(1 + z/10), strictly i-codas (n = 244) | REML MixedLM (13 tags) | 2.91e-4 | 9.31e-4 |
| 5R1 steep-descent vs. surface/ascent exclusivity (18 tags) | Within-tag paired Wilcoxon | 1.47e-3 | 3.92e-3 |
| P(i-coda) on log(1 + z/10) controlling 5R1, ship, pitch | Cluster-GLM (21 tags) | 2.31e-3 | 5.28e-3 |
| Adult surface IPI vs. 1+1+3 fraction (n = 8 adults) | Spearman rank | 1.49e-2 | 2.98e-2 |
| Encounter-level Sharma duration-delta rubato (56 encounters) | Paired Wilcoxon vs. 20x null | 6.18e-2 | 0.110 |
| Encounter-level 3 to 9 whale Kuramoto sync R (28 pods) | Paired Wilcoxon vs. 10x null | 6.98e-2 | 0.112 |
| Encounter-level 3-way O-information synergy (26 pods) | Paired Wilcoxon vs. 10x null | 7.96e-2 | 0.116 |
| Encounter-level 3-whale unison 0/0/0 (26 pods) | Paired Wilcoxon vs. 10x null | 9.41e-2 | 0.125 |
| Deep descending 5R1 vessel-noise effect (n = 489, 21 tags) | Cluster-GLM (21 tags) | 0.206 | 0.253 |
| Encounter-level rolling-60 s detrended rubato (58 encounters) | Paired Wilcoxon vs. 20x null | 0.277 | 0.316 |
| Deep >= 100 m ascent vs. descent i-coda rebound | Cluster-GLM (18 tags) | 0.318 | 0.340 |
| P(i-coda) on vessel noise after depth control (Diamant 2026) | Cluster-GLM (21 tags) | 0.492 | 0.492 |

## 4. Limitations

Four limits apply to these results. First, all tagged whales belong to Eastern Caribbean Clan 1 off Dominica. In the Azores, Oliveira et al. (2016) documented one whale that emitted regular five-click codas during descents and another that emitted them at the surface, so 5R1 descent exclusivity may be clan-specific. Second, a pooled ascent-versus-descent increase in deep i-codas below 100 m (18.1% versus 7.0%, Fisher p = 0.0042) did not survive deployment clustering (p = 0.318) or removal of a single tag (sw15_100a, p = 0.331), so I do not claim ascent hysteresis. Third, the raw-waveform phase null covers one-step prediction of next interval and low-band pitch at <= 24 kHz and next interval >= 40 ms. It leaves ultrasonic bands above 24 kHz and fast terminal buzzes untested. Fourth, testing whether approaching vessels alter shallow vocal behavior before URN = 1 onset will require continuous sub-150 Hz ambient spectra paired with AIS vessel distance.

## 5. Data availability and acknowledgments

I collected no new animal data. This analysis relies on the public datasets released by Jacobs et al. (2024), Assayag et al. (2026), Beguš et al. (2025, 2026), Diamant et al. (2026), Sharma et al. (2024), the Dominica Sperm Whale Project (`orrp/DSWP`), and Konrad et al. (2018, 2019). A standalone reproduction script (`code/reproduce.py`) and archived JSON metrics (`code/reproduced_metrics.json`) accompany this note on Zenodo.

## References

- Assayag, M., Gero, S., Paradise, O., & Diamant, R. (2026). Exploring statistical relations between coda sequences of Dominica sperm whale pairs. *Bioacoustics*, 35(4), 472-500. https://doi.org/10.1080/09524622.2026.2684665
- Beguš, G., Sprouse, R. L., Leban, A., Silva, M., & Gero, S. (2025). Vowel- and diphthong-like spectral patterns in sperm whale codas. *Open Mind*, 9, 1849-1874. https://doi.org/10.1162/OPMI.a.252
- Beguš, G., Dąbkowski, M., Sprouse, R. L., Gruber, D. F., & Gero, S. (2026). The phonology of sperm whale coda vowels. *Proceedings of the Royal Society B*. https://doi.org/10.1098/rspb.2025.2994
- Diamant, R., Gruber, D. F., Gero, S., & Beguš, G. (2026). Evidence for the influence of shipping underwater radiated noise on sperm whale coda structure. *Ecological Informatics*, 97, 103881. https://doi.org/10.1016/j.ecoinf.2026.103881
- Growcott, A., Miller, B., Sirguey, P., Slooten, E., & Dawson, S. (2011). Measuring body length of male sperm whales from their clicks: the relationship between inter-pulse intervals and photogrammetrically measured lengths. *Journal of the Acoustical Society of America*, 130(1), 568-573. https://doi.org/10.1121/1.3578455
- Jacobs, E. R., Gero, S., Malinka, C. E., Tønnesen, P. H., Beedholm, K., DeRuiter, S. L., & Madsen, P. T. (2024). The active space of sperm whale codas: inter-click information for intra-unit communication. *Journal of Experimental Biology*, 227(4), jeb246442. https://doi.org/10.1242/jeb.246442 (Dataset: https://doi.org/10.17632/msvscjgtfp.2)
- Johnson, M. P., & Tyack, P. L. (2003). A digital acoustic recording tag for measuring the response of wild marine mammals to sound. *IEEE Journal of Oceanic Engineering*, 28(1), 3-12. https://doi.org/10.1109/JOE.2002.808212
- Konrad, C. M., Gero, S., Frasier, T., & Whitehead, H. (2018). Kinship influences sperm whale social organization within, but generally not among, social units. *Royal Society Open Science*, 5(8), 180914. https://doi.org/10.1098/rsos.180914 (Dataset: https://doi.org/10.5061/dryad.63464hf)
- Konrad, C. M., Frasier, T., Whitehead, H., & Gero, S. (2019). Kin selection and allocare in sperm whales. *Behavioral Ecology*, 30(1), 194-201. https://doi.org/10.1093/beheco/ary143
- Madsen, P. T., Payne, R., Kristiansen, N. U., Wahlberg, M., Kerr, I., & Møhl, B. (2002). Sperm whale sound production studied with ultrasound time/depth-recording tags. *Journal of Experimental Biology*, 205(13), 1899-1906. https://doi.org/10.1242/jeb.205.13.1899
- Madsen, P. T., Siebert, U., & Elemans, C. P. H. (2023). Toothed whales use distinct vocal registers for echolocation and communication. *Science*, 379(6635), 928-933. https://doi.org/10.1126/science.adc9570
- Oliveira, C., Wahlberg, M., Silva, M. A., Johnson, M., Antunes, R., Wisniewska, D. M., Fais, A., Gonçalves, J., & Madsen, P. T. (2016). Sperm whale codas may encode individuality as well as clan identity. *Journal of the Acoustical Society of America*, 139(5), 2860-2869. https://doi.org/10.1121/1.4949478
- Sharma, P., Gero, S., Payne, R., Gruber, D. F., Rus, D., Torralba, A., & Andreas, J. (2024). Contextual and combinatorial structure in sperm whale vocalisations. *Nature Communications*, 15, 3617. https://doi.org/10.1038/s41467-024-47221-8
- Spisländer, F. C. (2025). The Transient Fallacy: A methodological critique of "Vowel- and diphthong-like spectral patterns in sperm whale codas". ResearchGate preprint.
- Tyack, P. L., Zimmer, W. M. X., Moretti, D., Southall, B. L., Claridge, D. E., Durban, J. W., Clark, C. W., D'Amico, A., DiMarzio, N., Jarvis, S., McCarthy, E., Morrissey, R., Ward, J., & Boyd, I. L. (2011). Beaked whales respond to simulated and actual navy sonar. *PLOS ONE*, 6(3), e17009. https://doi.org/10.1371/journal.pone.0017009
- Zimmer, W. M. X., Tyack, P. L., Johnson, M. P., & Madsen, P. T. (2005). Three-dimensional beam pattern of regular sperm whale clicks confirms bent-horn hypothesis. *Journal of the Acoustical Society of America*, 117(3), 1473-1485. https://doi.org/10.1121/1.1828501
