<div align="center">

<img src="icon.png" alt="DualCam logo" width="120" />

# DualCam — Dual-Channel Imaging Polarimeter

**Real-time detection of polarized laser radiation against an unpolarized background: two cameras behind one polarizing beam-splitter cube, and their balanced difference D = CAM1 − k·CAM2.**

Built with C++17 · Qt 6 · OpenCV 4/5 — runs on Windows 11 desktops and Raspberry Pi 5.

<sub>Developed for the scientific and metrology work of the Institute of Physics, National Academy of Sciences of Ukraine (IF NASU).</sub>

</div>

---

## Table of contents

- [What it does](#what-it-does)
- [Physical principle](#physical-principle)
- [Signal path: every formula and what it means](#signal-path-every-formula-and-what-it-means)
- [Error budget](#error-budget)
- [Not implemented yet](#not-implemented-yet)
- [Screenshots & figures](#screenshots--figures)
- [The interface, panel by panel](#the-interface-panel-by-panel)
- [Saving data: snapshots and EXIF](#saving-data-snapshots-and-exif)
- [Implementation notes](#implementation-notes)
- [Dependencies](#dependencies)
- [Building from source](#building-from-source)
- [Running on a Raspberry Pi 5](#running-on-a-raspberry-pi-5)
- [Hotkeys & presets](#hotkeys--presets)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)
- [License & credits](#license--credits)

---

## What it does

DualCam is the software half of a two-channel imaging polarimeter. One lens forms the image, a polarizing beam-splitter cube (PBS) splits it into two orthogonal linear polarizations, and two sensors record both images at the same moment. Unpolarized light — daylight, lamps, almost everything in a scene — is split equally between the sensors. Linearly polarized light, such as a laser beam, goes mostly into one of them. Once the two images are balanced and subtracted, the scene cancels and the polarized source remains.

The program captures both channels, suppresses noise, registers the images to a fraction of a pixel, equalizes their sharpness and gain, forms the difference and saves every frame with a complete record of how it was obtained. For every step, the sections below give the formula, the reason for its form and its physical meaning.

Symbols used throughout: $\tilde I_1, \tilde I_2$ — the two recorded images in DN (digital numbers, 0…255); $k$ — the channel balance; $D$ — the difference; $B$ — background brightness; $I_L$, $p$, $\psi$ — intensity, degree and azimuth of linear polarization of the source.

---

## Physical principle

### Stokes description of the light

The polarization state of partially polarized light is described by the Stokes vector, whose components are intensities measured behind ideal analyzers:

$$
S_0 = I_0 + I_{90}, \qquad S_1 = I_0 - I_{90}, \qquad S_2 = I_{45} - I_{135}, \qquad S_3 = I_{\circlearrowright} - I_{\circlearrowleft}.
$$

The scene is modelled as an unpolarized background $B(\mathbf r)$ plus a source of intensity $I_L(\mathbf r)$ with degree of linear polarization $p$ and azimuth $\psi$:

$$
S_0 = B + I_L, \qquad S_1 = p\, I_L \cos 2\psi .
$$

The background contributes only to $S_0$; the source contributes to both.

### The cube is a pair of crossed analyzers

The two ports of a PBS act as orthogonal linear analyzers with Mueller matrices

$$
\mathbf M_{\parallel,\perp} = \frac12
\begin{pmatrix}
1 & \pm 1 & 0 & 0\\
\pm 1 & 1 & 0 & 0\\
0 & 0 & 0 & 0\\
0 & 0 & 0 & 0
\end{pmatrix},
$$

so the intensities reaching the two sensors are $I_{1,2} = \tfrac12 (S_0 \pm S_1)$, and

$$
\Sigma = I_1 + I_2 = S_0, \qquad D = I_1 - I_2 = S_1 .
$$

**Meaning.** $\Sigma$ is an ordinary image of the scene (total flux). $D$ is a polarimetric image: the unpolarized background lands in both channels as $B/2$ and cancels exactly, while the source leaves $p\,I_L\cos 2\psi$. Each channel on its own is still a complete image of the scene; nothing is thrown away, unlike a single camera behind a polarizer.

### From light to digital numbers

The sensors do not record $I_{1,2}$ directly. Each channel has its own gain $g_i$ (port transmission or reflection, quantum efficiency, analogue gain, exposure time), point-spread function $h_i$ (focus), dark level $d_i$ (black offset plus dark current) and noise $n_i$, and the second image is geometrically displaced by a transform $W$:

$$
\tilde I_1 = g_1\,(h_1 \ast I_1) + d_1 + n_1, \qquad
\tilde I_2 = \big[g_2\,(h_2 \ast I_2)\big]\circ W + d_2 + n_2 .
$$

DualCam computes

$$
D = \tilde I_1 - k\,\tilde I_2 .
$$

With $k = g_1/g_2$, matched PSFs and registered geometry this becomes

$$
D = g_1\,p\,I_L\cos 2\psi \;+\; (d_1 - k\,d_2) \;+\; (n_1 - k\,n_2):
$$

the polarized signal, a constant dark offset and noise. Every processing step below exists to remove or limit one of the other terms: $W$ (registration), $h_1 \ne h_2$ (sharpness matching), $g_1 \ne g_2$ (channel balance $k$), $n_i$ (accumulation, threshold).

### What a two-channel instrument cannot see

- **Only one Stokes component.** The response is proportional to $\cos 2\psi$ and vanishes for a source polarized at $\psi = 45^\circ$ to the cube axes, however strongly polarized it is: then both sensors get equal halves, exactly like unpolarized light. For a random azimuth the response is below half its maximum in one case out of three, and below one tenth in about 6 % of cases. Remedy: rotate the instrument about its optical axis, or add a third channel at 45° or a phase plate.
- **Polarized background does not cancel.** Skylight is polarized by Rayleigh scattering (strongest at 90° from the sun, typically up to 70–80 % in a clear sky), and specular reflections from water, glass or wet asphalt near Brewster's angle are strongly polarized. They stay in $D$. They are usually extended and weak, whereas a laser spot is compact and bright, so the spatial structure tells them apart.
- **Finite extinction of the cube does not spoil cancellation.** The unpolarized part still enters both channels with fixed weights, and $k$ absorbs those weights. Extinction only scales the useful signal by a polarimetric efficiency $\eta$ slightly below 1.
- **Field of view.** A PBS extinguishes worse for oblique rays, and a wide-angle lens adds peripheral aberrations; the central part of the field is the most reliable.

---

## Signal path: every formula and what it means

Order of processing, as implemented: capture (Mono RAW or Color) → flat-field correction (both in one thread per camera) → mirror flip of CAM2 → motion detection → temporal accumulation → bilateral filter → sharpness metric (on the processing thread) — then, on the main thread: registration → sharpness matching → difference with $k$ → clipping → noise floor → display.

### 1. Capture: Mono RAW and Color

$$
\tilde I(x, y) = 255\,g_{p(x,y)}\,\frac{r(x, y) - b}{w - b}
$$

**What it is.** *Mono RAW*, the measuring mode, bypasses the camera's ISP. Each camera delivers its raw Bayer frame, and every photosite becomes one monochrome pixel at the full 1456 × 1088: the black level $b = 60$ DN is subtracted from the 10-bit value $r$, the result is multiplied by the gain $g_p$ of the photosite's filter position $p$ (one of the four places in the 2 × 2 R, G, G, B cell) and scaled linearly to 0…255, with $w = 1023$ the white level. *Color* is the ISP's processed colour image, for looking at the scene. Cameras without a raw stream (USB, Windows) give the luma $0.299R + 0.587G + 0.114B$ in Mono. All values are in DN, 0…255. EXIF: `colorMode` = `MONO_RAW`, `MONO_LUMA` or `RGB`, and `bayerGains`.

**Why this form.** The detector model above and the difference $D$ assume a response linear in light, with gains that stay fixed. The ISP output is neither: it is gamma-encoded and passes through white-balance gains, a colour matrix, lens-shading correction and spatial and temporal denoising, and the white balance and lens shading adapt on each camera separately (only gain and shutter are locked). With a gamma curve the same polarized source would leave a smaller $D$ on a bright background than on a dark one. The raw value is linear and passes through nothing that adapts. A Bayer sensor has no sub-pixels: each photosite is one pixel under one colour filter, and the ISP's full-size colour image interpolates the two missing colours of every pixel from its neighbours. Using the photosites directly keeps the full resolution without that interpolation.

**Pixels: Sharp, Smooth or Photosites.** Every photosite of a colour sensor sits under one R, G or B filter, so a raw photosite is not a monochrome value: wherever the scene's colour or the light's spectrum differs from the Balance target, the four positions read differently and the image carries a 2 × 2 grid. Flipping and registering CAM2 then makes $D$ compare different filters at the same place. *Sharp* and *Smooth* (the choice next to the mode) turn every photosite into the luminance at that photosite, at the full 1456 × 1088, before anything else (flat field, flip, registration, $D$):

$$
L = m + (g \otimes g) \ast m - (w \otimes w) \ast m ,
$$

with $m$ the black-subtracted, gained signal, $g$ the binomial kernel of length $2r+1$ and $w$ its even taps doubled (a low-pass over the photosites of one colour). Each photosite loses the local offset of its own colour — the local mean of its colour minus the local mean of all colours — and keeps its own detail. The response is exactly zero at the three spatial frequencies of the 2 × 2 pattern, so a uniform area of any colour and spectrum leaves no pattern, with or without Balance. *Smooth* ($r = 1$) is $[1\,2\,1]\otimes[1\,2\,1]/16$: no negative weights and no overshoot, 0.5 of the contrast at half the Nyquist frequency (0.25 diagonally); no filter without negative weights can do better there. *Sharp* ($r = 2$, 5 × 5) keeps 0.75 (0.81 diagonally) and overshoots an edge by 6 %. Both are centred, linear and identical in the two cameras, so registration, $k$ and the model above are unaffected; the noise becomes spatially correlated, so measure $\sigma_D$ for the noise floor in the mode you use. The sum is formed before clamping at black, so read noise below black no longer lifts dark areas, and a pixel whose window holds a saturated photosite reads 255. *Photosites* is the previous behaviour, one photosite per pixel, exact only for light of the Balance spectrum (a laser line). Flat and dark frames record the choice and are not applied to frames formed another way; $k$ warns when switching between Photosites and Sharp/Smooth. EXIF: `pixels`.

**Filter balance.** The four filter positions pass different fractions of the light: under room light one of them read half of the other three. Without correction the image carries the Bayer checkerboard, and the sharpness metric and registration respond to it. **Measure** (next to the mode) averages 30 frames of an evenly lit, unpolarized target per filter position and sets

$$
g_p = \frac{\bar m^{\,*}}{m_p}, \qquad \sum_p g_p\, m_p = \sum_p m_p ,
$$

i.e. $g_p \propto 1/m_p$, scaled so that the camera's mean level under the light it was measured with stays the same: switching the balance on or off then leaves $k$ valid for that light. Some gains are below 1, so a photosite at sensor saturation is set to 255 whatever its gain, and clipping stays visible. Only 2 × 2 cells in which none of the four photosites is clipped (0 or 250 and up) are averaged, so all four positions are measured over the same places. Testing photosites one by one would drop the weak, amplified filter first wherever the light is strong, and the gains would then depend on how much of the frame is saturated and on the gains already set: with a spot at 1.5 × full well a simulation gave 1.68, 1.85 and 1.98 on three successive presses for a true 2.33, against 2.33 every time with whole cells. A camera with fewer than 5 % usable cells, or whose darkest position averages below 10 DN, is left unchanged. The **Balance** checkbox switches the gains off and on. Off, every photosite is stored as measured: under room light the four positions of CAM1 differed by −9, −5, −4 and +17 %, which a saved frame shows as a fine grid of dots (the screen hides it, see the display note in [Implementation notes](#implementation-notes)). $k$ remembers the balance it was calibrated with and warns when it changes. The flat and dark frames remember the gains they were taken with and are rescaled per filter position to the gains in use, so measuring again or switching the balance off does not make the flat-field correction itself leave a pattern. The ratio depends on the spectrum of the light: for a laser line it is exact everywhere, for broadband light coloured objects keep a residual pattern, which the flat field (taken under the same light) removes pixel by pixel. Balance again, then retake the flat field and $k$, when the light changes. A flat must be of an evenly lit target: a "flat" of the scene itself would divide the scene out of every frame and leave a featureless plateau, so a flat with more than 2 % of its pixels below a tenth of its mean, or more than 2 % clipped, is not applied, and a dark frame above 20 DN (taken with light on it) is not used.

**Physical meaning and limits.** Processing is 8-bit. Uniform quantization with step $q$ adds variance $q^2/12$ per sample, so a difference of two independently quantized samples carries $q^2(1+k^2)/12 \approx q^2/6$. The IMX296 sensor digitizes 10 bits; going to 8 bits makes the step four times larger, which is 12 dB more quantization noise. Linear values are lower than gamma-encoded ones for the same exposure (a dim background at about 90 DN in the ISP image reads about 30 DN raw), and dark scenes lose more to quantization than with a gamma curve, which spends more codes on the shadows: raise the exposure, keeping the background below saturation. Saturation is set by the background: it fills the pixel's full well whether or not it is later subtracted, so the exposure must be chosen by the background brightness. Only the nominal black level is subtracted; the remaining dark offset (a few DN, depending on exposure and temperature) stays. There is no defective-pixel correction. Registration, the flat field and $k$ belong to one mode; calibrate again after switching.

### 1a. Flat-field correction (optional)

$$
C(\mathbf x) = \big(R(\mathbf x) - D(\mathbf x)\big)\,\frac{m}{F(\mathbf x) - D(\mathbf x)}, \qquad m = \big\langle F - D \big\rangle_{\text{frame}},
$$

for each camera separately: $R$ is the frame, $D$ the dark frame, $F$ the flat frame, both averaged over $N$ frames, all in DN.

**What it is.** Every pixel has its own gain. The lens and the cube vignette the field (tens of per cent towards the corners), and pixels differ in sensitivity by $\gamma \approx 0.3$–1 % (pixel-response non-uniformity, PRNU). A flat frame, the image of a uniform target, records exactly this gain map; dividing by it makes the response equal everywhere, and the factor $m$ keeps the mean level in DN. The correction runs right after capture, in each camera's own thread, before the mirror flip and everything else, so the maps are in sensor orientation and do not depend on the flip setting.

**Why it matters here.** Without it the channel ratio $g_1(\mathbf x)/g_2(\mathbf x)$ varies across the field: the two sensors vignette differently behind the two ports of the cube, so one $k$ is a compromise and the residual $\delta k(\mathbf x)\,B$ grows towards the edges, and the PRNU term $0.7\,\gamma B$ of the [error budget](#error-budget) stays as a fixed pattern that no accumulation removes. After the correction $C_i = \langle g_i\rangle\,I_i$, so $k = \langle g_1\rangle/\langle g_2\rangle$ is one number for the whole field. **Recalibrate $k$ after switching the correction on or off or taking a new flat**; the line under $k$ warns when the state differs from the one recorded with $k$.

**Measuring.** *Dark frame* (optional): both lenses capped, exposure as for the measurement. The libcamera ISP already subtracts the sensor black level, so without a dark frame $D = 0$; with one, the offset $d_1 - k\,d_2$ of step 9 is removed too. *Flat frame*: a uniform, unpolarized target that fills the view — an opal diffuser over the lens, or a matte white sheet slightly out of focus — at 50–80 % of full scale. It must be unpolarized: the flat is divided out of every later frame, so a polarized flat (sky, glossy paint, glass) would subtract its own polarization from all measurements.

**Accuracy.** The averaged flat keeps its own noise $\sigma_F/\sqrt N$, and in every corrected frame it becomes a fixed pattern. It must stay well below the $\gamma$ it removes: at about 1 % single-frame noise, $N = 64$ leaves 0.13 %. The default is 64 frames (8–256); the median of this noise is shown per camera and recorded. The result is rounded back to 8 bits, which adds the quantization variance $q^2/12$ once more. Pixels with $F - D \le 0.1\,m$ count as dead and pass through as $R - D$.

**Saturation.** A pixel at or above the clip level in the raw frame is set to 255 after the correction, so step 11 still sees it as clipped — dividing would otherwise move it below the clip level. Corner pixels raised by the correction can reach 255 before the raw pixel clips; they then count as clipped too. Pixels clipped in the flat itself cannot be corrected, and their share is reported.

**Linearity.** Like $k$, the correction assumes that DN is proportional to light and that the processing does not change in time. By default the libcamera ISP applies a tone (gamma) curve and adaptive lens shading; with a non-linear curve the correction is exact only near the flat's own level. For an exact correction fix both in the camera tuning file (linear curve, fixed shading).

**Cost.** One multiply–subtract per pixel with the precomputed maps $G = m/(F-D)$ and $D\,G$: about 1 ms per 1456 × 1088 grey frame on one desktop core (3 ms in colour). A Raspberry Pi 5 core is slower, but each camera corrects its frames on its own core; the per-camera FPS in the top bar shows whether the cameras still deliver the requested rate. The maps take 8 bytes per pixel and channel, 13 MB per camera in grey.

**Storage.** The dark and flat maps are saved next to the settings file (`flatfield/flat_cam1.png`, `dark_cam2.png`, …: 16-bit PNG, DN × 256) and restored on the next start, together with the per-pixel temporal noise $\sigma_{ij}$ of the frames averaged (`dark_sigma_cam1.png`, `flat_sigma_cam2.png`, …; frames taken before this was recorded have none). They are tied to the frame size and colour mode; on a mismatch the correction is skipped and the panel says so. EXIF: `flatField` — `enabled`, `applied`, `formula`, `flatAt`, `flatFrames`, `flatExposure`, `flatSize`, `meanLevelDN`, `gainMin`, `gainMax`, `flatNoisePercent`, `deadPixels`, `darkAt`, `darkFrames`, `darkExposure`, `darkLevelDN`.

### 2. Mirror flip of CAM2

$$
x' = W_{\mathrm{img}} - 1 - x \quad\text{and/or}\quad y' = H_{\mathrm{img}} - 1 - y
$$

**Why.** The reflected port of the cube sees a mirror image (a single reflection reverses handedness). A homography could represent a mirror, but feature descriptors used for registration are not mirror-invariant, so the handedness is fixed first. EXIF: `flipHorizontal2`, `flipVertical2`.

### 3. Motion detection

$$
m = \frac{N_{\mathrm{moving}}}{N}, \qquad \text{motion} \iff m > m_{\mathrm{thr}}
$$

**What it is.** A Gaussian-mixture background model (OpenCV MOG2) keeps, for every pixel, a few Gaussians describing its recent values. A pixel counts as moving if it lies more than $4\sigma$ (squared Mahalanobis distance > 16) from every background component. The model learns at a rate of 0.01 per frame, so it remembers about 100 frames. It runs on CAM2, downscaled to at most 320 px.

**Why.** Temporal accumulation (step 4) assumes a static scene. When the rig or the source moves, the accumulator smears the image into a trail with a time constant of about $N$ frames. When motion is flagged the accumulator is reset and restarts from the current frame.

**Setting.** Motion threshold 1–50 % of the pixels, default 5 % (EXIF `motionThreshold`).

### 4. Temporal accumulation (T-buffer)

$$
y_n = \alpha\,x_n + (1-\alpha)\,y_{n-1}, \qquad \alpha = \frac1N, \qquad H(z) = \frac{\alpha}{1-(1-\alpha)\,z^{-1}} .
$$

**Why this form.** A recursive (exponential) average needs one stored frame and constant work for any depth $N$; a moving average of $N$ frames needs $N$ stored frames.

**Physical meaning.** $H(1) = 1$: a stationary signal passes unattenuated. For white noise of variance $\sigma^2$ the steady-state variance is

$$
\sigma_y^2 = \sigma^2\,\frac{\alpha}{2-\alpha} = \frac{\sigma^2}{2N-1},
$$

so the signal-to-noise ratio improves by $\sqrt{2N-1}$: a factor of 3.9 for the default $N = 8$. The price is lag: after $n$ frames a step change has reached $1-(1-1/N)^n$ of its final value, i.e. the time constant is about $N$ frames (≈ 0.27 s for $N = 8$ at 30 fps).

**What it does not remove.** Only the random terms (shot and read noise) are averaged away. Gain mismatch, misregistration, defocus and pixel-sensitivity non-uniformity repeat identically in every frame and pass through unchanged. Increasing $N$ helps only until the noise falls below those deterministic terms (see [Error budget](#error-budget)). The accumulator is a 16-bit fixed-point number in units of 1/256 DN; it stays within 0.03 DN of a floating-point accumulator for $N \le 30$. The output is rounded to 8 bits each frame.

**Setting.** `timeBuffer` 1–30, default 8 (1 = off).

### 5. Bilateral filter (optional)

$$
I'(\mathbf x) = \frac{1}{W(\mathbf x)} \sum_{\mathbf y \in \Omega}
\exp\!\left(-\frac{\lVert\mathbf x-\mathbf y\rVert^2}{2\sigma_s^2}\right)
\exp\!\left(-\frac{\big(I(\mathbf x)-I(\mathbf y)\big)^2}{2\sigma_r^2}\right) I(\mathbf y)
$$

**What it is.** A smoothing whose weights fall off both with distance and with brightness difference. With strength $s$ (1–20) the window diameter is $s$ (rounded up to odd) and $\sigma_s = \sigma_r = 10\,s$. Because $\sigma_s$ is much larger than the window, spatially it is almost a flat $s \times s$ window, and the range term decides: neighbours that differ by much less than $\sigma_r$ are averaged, much larger differences are left out.

**Physical meaning.** $\sigma_r$ is a contrast threshold in DN. At the default $s = 5$ ($\sigma_r = 50$ DN) any structure with a contrast below about 50 DN — including a weak laser spot — is smoothed like a 5 × 5 mean, while strong edges are preserved. The filter is non-linear and acts on each channel separately before subtraction, so wherever the channels differ (the laser is in one of them) it acts differently and leaves its own residual in $D$. For quantitative measurements keep it off or weak. In Mono RAW it also takes whatever is left of the Bayer pattern for structure and smooths it differently in the two cameras. It also runs before the sharpness metric and changes $F$.

**Setting.** `bilateralFilter`, `bilateralStrength`, default 5.

### 6. Sharpness metric

$$
F_i = \operatorname{Var}\!\big[\nabla^2 \tilde I_i\big], \qquad
\nabla^2 \approx \begin{pmatrix} 0 & 1 & 0\\ 1 & -4 & 1\\ 0 & 1 & 0 \end{pmatrix}
$$

computed over the whole frame of each camera. In Mono RAW the four neighbours are taken two pixels away, under the same colour filter: with the adjacent ones, whatever is left of the Bayer pattern would count as fine detail. A 3 % filter residual raises the adjacent-neighbour $F$ by 85 % and a 15 % residual 22-fold, against 4 % and 9 % for the same-filter form; a 1 px defocus still lowers it 6-fold. Step 8 compares the two cameras' $F$, so a pattern-driven $F$ would blur the camera with the larger residual for nothing.

**Why this form.** In Fourier space the Laplacian multiplies by $-\lvert\boldsymbol\omega\rvert^2$, so

$$
F = \sum_{\boldsymbol\omega \ne 0} \lvert\boldsymbol\omega\rvert^4\, \big\lvert \tilde I(\boldsymbol\omega)\big\rvert^2
$$

is the energy of the finest detail. A Gaussian PSF of width $\sigma$ multiplies the power spectrum by $e^{-\sigma^2\lvert\boldsymbol\omega\rvert^2}$, so for a fixed scene $F$ falls monotonically as a channel defocuses: equal $F$ means equal blur.

**Properties that matter.**

- The dark level does not enter: the Laplacian of a constant is zero.
- $F$ scales with the square of the gain, $F(g\,I) = g^2 F(I)$. To compare sharpness rather than brightness, DualCam compares $F_1$ with $k^2 F_2$.
- Noise sets a floor. White noise $\sigma_n$ alone gives $\operatorname{Var}[\nabla^2 n] = 20\,\sigma_n^2$ (20 is the sum of the squared kernel weights), so in a dark or noisy frame $F$ measures noise, not focus. Accumulation lowers this floor.

**Use.** The Focus panel shows $F_1$ and $F_2$ live. Move the sensor until $F_1 \approx k^2 F_2$: that is mechanical sharpness matching, which is always better than the computational one in step 8. EXIF: `focus.cam1`, `focus.cam2`.

### 7. Geometric registration

$$
\mathbf x_1 \sim \mathbf H\,\mathbf x_2, \qquad \mathbf H \in \mathbb R^{3\times 3}\ \text{(8 degrees of freedom)}
$$

**Why a homography.** Both sensors look through the same lens: every image point is formed by the same bundle of rays leaving the exit pupil, and the two sensors differ only by their position and tilt in image space (plus the mirror of the cube). Two planes cutting the same bundle of rays from one centre are related by a projective transformation, whatever the depth of the scene. A homography is therefore the exact model; what it cannot express (slightly different distortion of the two optical paths) is what remains.

**Why sub-pixel accuracy is required.** A registration error $\delta\mathbf r$ leaves a residual proportional to the brightness gradient:

$$
\delta_{\mathrm{geo}} \approx \nabla B \cdot \delta\mathbf r .
$$

For an edge of contrast $\Delta B$ spread over two pixels, $\lvert\nabla B\rvert \approx \Delta B/2$, so an error of 0.1–0.5 px leaves 5–25 % of the edge contrast in $D$ — comparable to, or larger than, a weak laser. The method does not work without sub-pixel registration.

**Automatic registration** (Calibrate alignment, done once for a mechanical configuration):

1. *Registration signal.* $s = \big\lvert \nabla \big(G_{\sigma=1} \ast \mathrm{CLAHE}(\tilde I)\big)\big\rvert$, normalized to [0, 1]. Gradients, not intensities: the two channels are *supposed* to differ in brightness — that difference is the gain mismatch and the polarimetric signal itself — but the positions of edges are common to both. A brightness-matching optimizer would distort the geometry to explain the photometric difference away. Local histogram equalization (CLAHE, clip 2, 8 × 8 tiles) lets dim and bright regions contribute equally.
2. *Global search.* SIFT features (fallbacks ORB and, with OpenCV 4, AKAZE), Lowe's ratio test 0.75 with a mutual cross-check, and $\mathbf H$ by RANSAC with a 3 px reprojection tolerance. This stage works from any initial offset.
3. *Sub-pixel refinement.* Each inlier is re-located by normalized cross-correlation of a 21 × 21 patch within ±4 px. The correlation peak is refined by a parabola through the three samples around the maximum, $\Delta x = \dfrac{c_{-1} - c_{+1}}{2\,(c_{-1} - 2c_0 + c_{+1})}$, and $\mathbf H$ is re-fitted (RANSAC, 2 px). A keypoint detector alone localizes to about half a pixel, which in $D$ shows up as false edges.
4. *ECC polish* (optional). Maximizes the enhanced correlation coefficient $\rho = \dfrac{\langle \hat s_1,\ \hat s_2\circ W\rangle}{\lVert\hat s_1\rVert\,\lVert\hat s_2\circ W\rVert}$ (zero-mean signals) over all pixels on a three-level pyramid, starting from step 3. Every pixel votes, so the residual drops to a fraction of a pixel. The result is accepted only if the homography stays geometrically sane and the image corners move by less than 25 px.

Each stage is rejected if it fails its check, so the solution degrades to plain SIFT + RANSAC rather than to garbage. A homography is valid only at the resolution at which it was solved; it is discarded when the frame size changes. EXIF: `alignment.warp`, `alignment.warpModel`, `alignment.warpSize`.

**Manual 6-DOF adjustment.**

$$
\mathbf H_{\mathrm{man}} = \mathbf T(t_x, t_y)\;\mathbf S_c(s)\;\mathbf K\,\mathbf R\,\mathbf K^{-1}, \qquad
\mathbf K = \begin{pmatrix} f & 0 & c_x\\ 0 & f & c_y\\ 0 & 0 & 1 \end{pmatrix}, \quad
f = \max(W_{\mathrm{img}}, H_{\mathrm{img}}), \quad \mathbf R = \mathbf R_z \mathbf R_y \mathbf R_x .
$$

$\mathbf K\mathbf R\mathbf K^{-1}$ is the image of a camera rotated about its projection centre: the angles $r_x, r_y$ describe sensor tilt (keystone), $r_z$ rotation about the optical axis. $\mathbf S_c$ scales about the image centre — a difference in magnification from a different sensor distance. $\mathbf T$ is a lateral sensor shift in pixels. $f = \max(W, H)$ corresponds to a field of view of about 53° across the long side; it only sets how strongly a tilt angle turns into keystone. EXIF: `alignment.manualCam1`, `alignment.manualCam2`.

**Overlap mask.** After warping, a pixel is kept only if its whole bilinear footprint came from inside the source frame: an all-255 mask is warped with bilinear interpolation and only exact 255 survives. Interpolating against the black border outside the frame would create a false edge in $D$. Outside the overlap $D = 0$, and the share of such pixels is reported (`diff.noOverlap`).

### 8. Sharpness (PSF) matching

**The residual it removes.** Approximate the two PSFs by Gaussians of widths $\sigma_1, \sigma_2$. A Gaussian satisfies the heat equation, $\partial G/\partial(\sigma^2/2) = \nabla^2 G$, so the difference of two close Gaussians is a scaled Laplacian of Gaussian:

$$
\delta_{\mathrm{df}} \approx \tfrac12\,\Delta\sigma^2\,\nabla^2 B, \qquad \Delta\sigma^2 = \sigma_1^2 - \sigma_2^2 .
$$

A defocus difference therefore draws the outline of every bright object in $D$. This residual carries no polarization information. It vanishes only for $\sigma_1 = \sigma_2$: what matters is equal sharpness of the two channels, not the absolute focus.

**Assembly tolerance.** A longitudinal sensor offset $\delta z$ at f-number $N_f$ enlarges the blur circle radius by about $\delta z/(2N_f)$. With 3.45 µm pixels and $N_f \ge 2.8$, keeping the difference below one pixel requires $\delta z \lesssim 20$ µm — hard to hold with two independently mounted sensors, so some sharpness mismatch is present in any real assembly.

**The correction.** Gaussian blurs add in variance, so blurring the sharper channel with

$$
\sigma_c^2 = \lvert \sigma_1^2 - \sigma_2^2 \rvert
$$

equalizes the PSFs. $\sigma_i$ are unknown, but the ratio of the sharpness metrics measures them. With $r = \max(F_1, k^2F_2)/\min(F_1, k^2F_2)$ and the spectral form of $F$ (step 6), to first order in $\Delta\sigma^2$

$$
r \approx 1 + \Delta\sigma^2\,\langle \lvert\boldsymbol\omega\rvert^2 \rangle_F
\quad\Longrightarrow\quad
\sigma_c \approx \frac{\sqrt{r-1}}{\omega_F},
$$

where $\omega_F^2 = \langle\lvert\boldsymbol\omega\rvert^2\rangle_F$ is the mean square spatial frequency weighted by the scene's Laplacian energy spectrum. DualCam uses

$$
\sigma_c = \min\!\big(6\ \mathrm{px},\ 0.6\sqrt{r-1}\big), \qquad \text{applied only if } r > 1.15 .
$$

The constant 0.6 px corresponds to $\omega_F \approx 1.7$ rad/px; it is empirical and reflects that the Laplacian energy of typical scenes lies close to the Nyquist frequency (π rad/px). The 1.15 threshold is a dead band: $F$ fluctuates with noise from frame to frame, and channels that are already matched should not be smoothed. The 6 px cap protects against a runaway blur when one channel is dark or noise-dominated. The Gaussian kernel is about $3\sigma_c$ wide (odd, 3–31 px), i.e. truncated at about $\pm1.5\sigma_c$, so the effective blur is somewhat narrower than $\sigma_c$.

**The price.** Blurring also spreads a compact source in the sharper channel: its peak in $D$ drops, and with it the signal-to-noise ratio for point sources. Computational matching only compensates a residual mismatch; it does not replace mechanical focusing. The smaller $\lvert\Delta\sigma^2\rvert$ is optically, the less blur is needed.

The Diff readout shows the ratio and the action, e.g. `sharpness F1/(k²F2) 1.32 → CAM1 blurred, σ 0.34 px`. EXIF: `diff.sharpnessMatch` (`blurredCamera`, `sigmaPx`).

### 9. The difference

$$
D(\mathbf x) = \operatorname{round}\!\big(\tilde I_1(\mathbf x) - k\,\tilde I_2(\mathbf x)\big) \quad [\mathrm{DN}]
$$

computed on the grey, registered, sharpness-matched channels and kept as a signed 16-bit value.

**Physical meaning.** With a correct $k$ the background cancels and

$$
D = g_1\,\eta\,p\,I_L\cos 2\psi + (d_1 - k\,d_2) + (n_1 - k\,n_2).
$$

The **sign** tells the orientation: $D > 0$ — the component analysed by CAM1's port dominates, $D < 0$ — the orthogonal one analysed by CAM2's port. The display shows $\lvert D\rvert$; the sign is currently not saved (see [Not implemented yet](#not-implemented-yet)). The dark levels leave a constant offset $d_1 - k\,d_2$ of a few DN; a dark frame in the flat-field correction (step 1a) removes it, and otherwise it normally lies below the noise floor.

**Noise of the difference.** $\sigma_D^2 = \sigma_1^2 + k^2\sigma_2^2$. Background photons are Poisson-distributed; each channel collects about $B/2$, so the shot noise of $D$ is $\sigma_{\mathrm{sh}} \approx \sqrt B$ (in electrons). Subtraction removes the mean of the background, not its fluctuations. Read noise adds $\sigma_{\mathrm{rd}}\sqrt{1+k^2}$ and matters only in low light or with very short exposures.

**Why the difference wins.** In one channel a faint spot must stand out against the structure of the scene, which is of the order of $B$ itself. In $D$ the structure is gone and only the background noise $\sqrt B$ remains. The contrast gain is

$$
G \sim \frac{B}{\sqrt B} = \sqrt B,
$$

about two orders of magnitude for a typical well filling of $B \sim 10^4$ electrons.

### 10. Channel balance k

**What k is.** For unpolarized light $I_1 = I_2 = S_0/2$, so

$$
\frac{\tilde I_1}{\tilde I_2} = \frac{g_1 S_0/2 + d_1}{g_2 S_0/2 + d_2} \;\longrightarrow\; \frac{g_1}{g_2} = k \qquad (d_i \ll \text{signal}).
$$

One number collects every radiometric difference between the channels: port transmission and reflection $\tau_i$, quantum efficiency $\eta_i$, analogue gain $G_i$, exposure time $t_i$, vignetting:

$$
k = \frac{\tau_1\,\eta_1\,G_1\,t_1}{\tau_2\,\eta_2\,G_2\,t_2} .
$$

Vignetting differs between the two ports and varies over the field, so without the flat-field correction (step 1a) this ratio is not one number: the median takes a compromise, and the pixel spread $s$ below shows how much it varies.

Changing the gain or the shutter of either camera changes $k$ in proportion, so $k$ must be calibrated with the exposure that will be used and the exposure locked afterwards. With automatic exposure each camera adapts on its own and $k$ becomes a random variable. DualCam warns when the exposure differs from the one at calibration.

**How it is measured** (Calibrate k). For each frame pair $j$:

$$
k_j = \operatorname*{median}_{\mathbf x \in P_j} \frac{\tilde I_1(\mathbf x)}{\tilde I_2(\mathbf x)}, \qquad
P_j = \lbrace \mathbf x:\ \text{every 2nd row and column, inside the overlap},\ 24 \le \tilde I_{1,2}(\mathbf x) \le \mathrm{clip}-1 \rbrace,\ \ \lvert P_j\rvert \ge 1000,
$$

then, over 20 consecutive frames,

$$
k = \operatorname*{median}_{j} k_j, \qquad \sigma_k = \operatorname{std}_j k_j, \qquad s = \frac{Q_{75} - Q_{25}}{2k},
$$

where $Q_{25}, Q_{75}$ are the quartiles of the per-pixel ratios (the median of the per-frame values is reported).

**Why each choice.**

- *A ratio*, because the model is multiplicative: $k$ is a gain ratio.
- *The median*, because its breakdown point is 50 %: edges with residual misregistration, polarized specular highlights, sky, hot pixels or a laser left on can occupy up to half the pixels without moving $k$. A least-squares slope $\sum \tilde I_1\tilde I_2 / \sum \tilde I_2^2$ would be dominated by the brightest pixels and pulled by every outlier.
- *At least 24 DN in both channels*, because a ratio of small numbers is noisy (its relative error grows as $\sigma/\tilde I$) and biased by the dark levels $d_i$. *Below the clip level*, because a clipped pixel's ratio is wrong.
- *At least 1000 pixels*: the standard error of a median is $\approx 1.25\,s_r/\sqrt n$ ($s_r$ — per-pixel spread), so 1000 pixels give about 4 % of the per-pixel spread. A 640 × 480 frame gives about 77 000 sample pixels, 1456 × 1088 about 400 000.
- *20 frames.* One frame pair is enough to obtain a value. Mains-powered lamps flicker at 100 Hz and the two cameras are not synchronized, so in a single pair the two exposures can integrate different parts of the flicker cycle and the whole frame is biased. The median over 20 frames (≈ 0.7 s at 30 fps) removes such pairs, and $\sigma_k$ is the uncertainty to quote as $k \pm \sigma_k$. In sunlight there is no flicker and $\sigma_k$ is small.
- *Pixel spread $s$* is how much the ratio varies across the field (pixel-response non-uniformity, different vignetting, residual polarization in the scene). On a uniform unpolarized scene it is the remaining pixel-by-pixel residual, about $s\,\tilde I$. Above 5 % DualCam warns that the target is probably uneven or polarized.

**How accurate k must be.** An error $\delta k$ leaves a residual $\delta k\,\tilde I_2$, proportional to the background — larger in daylight. It must stay below the useful signal:

$$
\lvert\delta k\rvert \lesssim \frac{\eta\,p\,I_L}{B} .
$$

For example, a background of 150 DN with $\sigma_k = 0.001$ leaves 0.15 DN, far below a 15 DN noise floor.

**Calibration target.** A matte, diffuse white surface filling the frame (paper, a ceramic tile): diffuse scattering depolarizes. Laser off. Avoid sky, water, glass and glossy paint. Exposure as for the measurement, background at roughly 50–80 % of full scale.

**Storage.** $k$ is written to the settings file the moment it is measured, restored on the next start and not changed by presets; the mouse wheel changes it only when the field has focus. The line under the field shows the record, and every snapshot carries it in EXIF as `channelBalance`: `k`, `source` (calibrated / manual), `at`, `frames`, `perFrame` (all 20 values), `sigma`, `pixelSpread`, `pixelsPerFrame`, `exposureAtCalibration`, `exposureNow`, `flatFieldAtCalibration`, `flatFieldNow`, `frameSize`, `method`.

### 11. Saturation (clip level)

A clipped pixel reads the maximum of the ADC however much light arrived: the true value is at least the reading.

- **Clipped in both channels:** $D = 0$ by definition. There is no information about the difference, and two saturated images must subtract to zero. The share is reported (`diff.clippedBoth`).
- **Clipped in one channel:** $D$ is computed and shown, but biased. If $\tilde I_1$ is clipped the true $D$ is larger than shown; if $\tilde I_2$ is clipped the true $D$ is smaller (more negative). Either way $\lvert D\rvert$ is a lower bound when the clipped channel is the one carrying the signal. The share is reported (`diff.clippedOne`). If the amplitude of the spot matters, reduce the exposure until its bright channel no longer clips.

**Setting.** Clip level 128–255 DN, default 254 (EXIF `clipLevel`).

### 12. Noise floor (detection threshold)

$$
D(\mathbf x) \leftarrow 0 \quad \text{where} \quad \lvert D(\mathbf x)\rvert \le T
$$

**Physical meaning.** This is the detection decision: a pixel belongs to a source when the difference exceeds $T$. For Gaussian noise of standard deviation $\sigma_D$ and $T = \kappa\,\sigma_D$ the false-alarm probability per pixel is $\operatorname{erfc}(\kappa/\sqrt2)$:

| κ | false alarms per pixel | in a 1.6 Mpx frame |
|---|---|---|
| 3 | 2.7 × 10⁻³ | ≈ 4 000 px |
| 4 | 6.3 × 10⁻⁵ | ≈ 100 px |
| 5 | 5.7 × 10⁻⁷ | ≈ 1 px |

Choose $T \approx 4\text{–}5\,\sigma_D$, with $\sigma_D$ measured on an unpolarized scene (after accumulation $\sigma_D$ is already $\sqrt{2N-1}$ times smaller).

**Limitation.** $T$ is one value for the whole frame, while shot noise grows as the square root of brightness: a fixed threshold gives false alarms in bright areas and loses sensitivity in dark ones. The physically consistent threshold would follow the sum channel, $T(\mathbf r) = \kappa\sqrt{\Sigma(\mathbf r)}$ (not implemented yet).

**Setting.** 0–50 DN, default 15 (EXIF `noiseFloor`, `diff.noiseFloorDN`).

### 13. Display: stretch and colour scale

$$
c = \min\!\big(255,\ \operatorname{round}(\lvert D\rvert \cdot G)\big), \qquad
G = \begin{cases} 255/\max\lvert D\rvert & \text{stretch on}\\ 1 & \text{stretch off}\end{cases}, \qquad
\text{colour} = \mathrm{JET}(c).
$$

**Meaning.** Purely for viewing: linear, and $D = 0$ stays 0. The top of the colour scale is $255/G$ DN; the factor $G$ and the top of the scale are shown next to the Stretch switch and on the image. Stretch changes the picture, not the physics, and is not comparable between sessions. EXIF: `diff.displayGain`, `diff.fullScaleDN`, `diff.maxAbsDiffDN`; the colour index of a saved diff image converts back to DN as $\lvert D\rvert \approx c/G$.

### 14. Peak tracking

$$
\mathbf p = \operatorname*{arg\,max}_{\mathbf x}\ \big(\mathrm{box}_{31\times31} \ast \tilde I\big)(\mathbf x), \qquad \text{Peak} = \max_{\mathbf x} \tilde I(\mathbf x)
$$

The 31 × 31 mean locates the centre of the brightest compact spot and ignores single hot pixels. The reported value is the brightest raw pixel of each channel; 255 means that channel is saturated.

### 15. Fusion (sum channel)

$$
F_{\mathrm{fus}} = \tfrac12\big(\tilde I_1 + k\,\tilde I_2 \circ \mathbf H\big)
$$

**Why k is needed here too.** With equal weights the two gains do not cancel and the polarization leaks into the "total flux" image:

$$
\tilde I_1 + \tilde I_2 = \frac{g_1+g_2}{2}\,S_0 + \frac{g_1-g_2}{2}\,S_1 ,
$$

so a polarized source would look brighter or dimmer in the sum depending on its azimuth. With the same $k = g_1/g_2$ as in the difference the $S_1$ term vanishes exactly:

$$
\tilde I_1 + k\,\tilde I_2 = g_1\,S_0 + (d_1 + k\,d_2).
$$

**Meaning.** $F_{\mathrm{fus}}$ is $\Sigma/2$, the ordinary image of the total flux $S_0$ with the polarization removed, expressed in CAM1 units: for an unpolarized scene it equals CAM1. The sum and the difference use one $k$, so $\Sigma$ and $D$ are a consistent pair ($S_0$ and $S_1$). Values above 255 DN (e.g. a source polarized into CAM2 with $k > 1$) clip. The view is labelled with the formula and $k$; EXIF: `fusion`, `fusionFormula`.

### 16. Profile and surface tools

The profile samples the image every ≈ 1 px along the drawn line with bilinear interpolation (luma for colour images); the 3-D surface averages the selected region down to at most 96 px on its long side and plots the grey level as height.

> **Caveat.** A diff snapshot stores the colour map, not $\lvert D\rvert$. The luma of the JET colours is not monotonic in $\lvert D\rvert$ — dark red, the largest $\lvert D\rvert$, is darker than cyan or yellow — so a profile or surface of a diff snapshot does not show $\lvert D\rvert$. Use these tools on camera snapshots.

### 17. Exposure

The recorded signal is proportional to analogue gain × exposure time × scene radiance. Manual gain (1–20×) and shutter (50–40 000 µs), shared or per camera, are applied to libcamera (CSI) cameras; USB cameras keep their own automatic exposure. A frame cannot be shorter than its exposure: when the longest shutter plus 0.5 ms of readout exceeds the frame period of the chosen mode, the frame rate is lowered when the cameras start (40 000 µs → 24 fps) and the status bar says so; otherwise libcamera would shorten the exposure to fit the frame and the recorded shutter would be wrong. Exposure must be locked for $k$ to remain valid (step 10). EXIF: `exposure`.

---

## Error budget

Collecting the terms above, the residual of an unpolarized area in $D$ has variance

$$
\sigma_{\mathrm{res}}^2 = (\delta k\,B)^2 + (\nabla B\cdot\delta\mathbf r)^2 + \tfrac14\big(\Delta\sigma^2\,\nabla^2 B\big)^2 + (0.7\,\gamma B)^2 + \frac{B}{2N-1},
$$

and the signal-to-noise ratio of a source is $\mathrm{SNR}_D = \eta\,p\,I_L\cos 2\psi \,/\, \sigma_{\mathrm{res}}$.

| Term | Origin | Where it shows in D | Handled by | What remains |
|---|---|---|---|---|
| $\delta k\,B$ | gain mismatch | everywhere, ∝ brightness | Calibrate k (step 10) | $\sigma_k B$ |
| $\nabla B\cdot\delta\mathbf r$ | misregistration | at edges | homography, sub-pixel, ECC (step 7) | ≈ 0.1 px × gradient |
| $\tfrac12\Delta\sigma^2\nabla^2 B$ | different focus | outlines of bright objects | Focus panel, PSF matching (steps 6, 8) | lower resolution for point sources |
| $0.7\,\gamma B$ | pixel response non-uniformity, $\gamma \approx 0.3$–1 % | fixed pattern ∝ brightness | flat-field correction (step 1a) | noise of the flat, $\approx 0.7\,B\,\sigma_F/(F\sqrt N)$ |
| $B/(2N-1)$ | shot noise | random | accumulation (step 4), noise floor (step 12) | decreases with $N$ |
| $\sigma_{\mathrm{rd}}\sqrt{1+k^2}$ | read noise | random | accumulation | matters in low light only |
| $d_1 - k\,d_2$ | dark level | constant offset | noise floor | a few DN |
| $q^2(1+k^2)/12$ | 8-bit quantization | random | — | fixed by bit depth |

The pixel-response term comes from independent sensitivity patterns $1+\gamma_j$ of the two sensors: $\gamma\sqrt{1+k^2}\,B/2 \approx 0.7\,\gamma B$. It is of the same order as shot noise ($B = 10^4$ electrons: shot noise 100 e⁻, non-uniformity at $\gamma = 1$ % ≈ 70 e⁻), but it does not average away: after $N = 8$ frames shot noise falls to 26 e⁻ and the fixed pattern dominates by almost a factor of three. Beyond that point a deeper accumulation brings nothing unless the flat-field correction (step 1a) removes the pattern. The table also dictates the order of work: lock the exposure, take the flat field, register, match focus mechanically, calibrate $k$ — then accumulate.

---

## Not implemented yet

Parts of the physical model that the program does not apply yet:

- **Frame-by-frame dark tracking.** The dark level $d_i$ is subtracted only as a fixed map inside the flat-field correction (step 1a). The IMX296 has optically masked rows that could track it frame by frame.
- **Normalized degree of polarization** $\Pi = \dfrac{\tilde I_1 - k\tilde I_2}{\tilde I_1 + k\tilde I_2} = \eta\,\dfrac{S_1}{S_0}$, independent of illumination, vignetting and exposure, so comparable between sessions. It needs dark-level subtraction first; otherwise $d_1 + d_2$ in the denominator biases it low in dark areas.
- **Spatially varying threshold** $T(\mathbf r) = \kappa\sqrt{\Sigma(\mathbf r)}$ with a constant false-alarm rate.
- **Saving the signed difference** $D$ as data (e.g. 16-bit), not only the colour map of $\lvert D\rvert$.
- **10-bit processing** (12 dB less quantization noise).

---

## Screenshots & figures

> 📸 **This is where your own images go.** The application is highly visual, so a few good screenshots make the README far more convincing. Drop the files into [`docs/img/`](docs/img/) using the names below and they will appear automatically. Suggested captures, roughly in order of usefulness:
>
> | File to add | What it should show | Why it helps |
> |---|---|---|
> | `docs/img/hero.png` | The full main window with the side navigation visible and cameras off (clean placeholder views) | The single most important image — a calm, idle UI reads more clearly than a busy live scene; put it right under the title |
> | `docs/img/dual-mode.png` | Both cameras running side by side (the standard dual-view layout) | Shows the core two-camera workflow |
> | `docs/img/diff-mode.png` | Diff mode active, with the Jet heat map in the result view | Demonstrates the headline feature |
> | `docs/img/visualization-settings.png` | The visualization-settings dialog (noise floor, intensity stretch, colormap controls) | Documents how the difference view is tuned |
>
> If you later add **measurement results** (focus-vs-time curves, before/after denoise comparisons, a difference map next to the raw frames), those are exactly the kind of figures that belong in a "Results" or "Example session" section — tell me and I'll add one.

<!--
Once you add the files, uncomment this block:

<div align="center">
  <img src="docs/img/hero.png" alt="DualCam main window" width="80%" />
</div>
-->

---

## The interface, panel by panel

**Main viewports.** Two camera views (Cam 1 / Cam 2) show the raw or processed streams; a Result view shows the composed output — overlay, alignment, or difference map.

**Side navigation.** A collapsible rail switches between the functional sections: Capture, Pipeline, Diff, Focus, Snapshot, Presets and Gallery.

**Capture.** Source selection (camera index or GStreamer pipeline), independent Start/Stop, the flip checkboxes, exposure controls, and the flat field (step 1a): **Dark frame**, **Flat frame**, the number of frames averaged, **Apply**, **Clear**, and the record of both maps (date, frames, mean level, gain range and noise per camera) with warnings.

**Pipeline.** The T-buffer (step 4) and bilateral strength (step 5), the motion threshold (step 3), and the alignment controls (step 7) — the automatic calibration and the manual 6-DOF dialog.

**Diff.** Channel balance `k` with **Calibrate k** and its record (step 10), clip level (step 11), noise floor (step 12), stretch (step 13) and peak tracking (step 14), plus a readout of every transform applied to the intensities: k, noise floor, stretch factor and resulting scale, clipped and no-overlap fractions, sharpness matching.

**Focus.** The large per-camera sharpness values $F_1$, $F_2$ (step 6) and their chart over time, with an adjustable history window.

**Snapshot.** Naming, the choice of which parameters to fold into the filename, and a recent-captures preview.

**Metrics.** Opened from the side rail above **Gallery** and, like it, shown in place of the camera views and the panels; pressing it again returns to the last panel. It holds physical quantities only, CAM1 and CAM2 side by side, refreshed once a second while it is open: the error budget of the difference, PRNU $\gamma$, photon transfer, dark frame, channel balance $k$, the difference, registration, accumulation, exposure and pixels. The line on top gives $\gamma$, $\sigma_\text{res}$ with its largest term, and $k$. **Dark frame** and **Flat frame** are the same captures as in the Capture panel. **Theory** switches the view from the table to pages that derive every metric and show its current value, starting with a diagram of the signal path (◀ ▶ to turn the pages); press it again for the table. **Copy** puts the table on the clipboard as tab-separated text. **Export CSV…** writes a folder `metrics_<date>_<time>` with `summary.csv` (the table) and the per-pixel maps of both cameras, one image row per line: `dark_mean_camN.csv` (dark level $D_{ij}$, DN), `dark_noise_camN.csv` (temporal dark noise $\sigma_{ij}$, DN) and `gamma_camN.csv` ($\gamma_{ij}$ as a fraction, `nan` where left out). Colour frames give one file per channel (`_b`, `_g`, `_r`).

The error budget evaluates eq. (8) and (22) on the live, registered pair (PSF-matched in the Diff view). The three mismatch terms are measured by a least-squares fit over every unclipped pixel,

$$
D = c_0 + \delta k\,\tilde I_2 - \delta\mathbf r\cdot\nabla B + \tfrac12\Delta\sigma^2\,\nabla^2 B + e, \qquad B = (\tilde I_1 + k\,\tilde I_2)/2,
$$

after both frames are low-passed by the same Gaussian ($\sigma = 1$ px): a convolution commutes with every term, so the coefficients are unchanged, while pixel noise no longer sits in the regressors and shrinks their coefficients. `test_physics_metrics` checks that known $\delta k$, $\delta\mathbf r$ and $\Delta\sigma^2$ are recovered. The non-uniformity term is $\tfrac{B}{2}\sqrt{\gamma_1^2 + k^2\gamma_2^2}$ in DN ($\approx 0.7\gamma B$), with $\gamma$ replaced by the residual $\varepsilon$ when the flat-field correction is applied. The noise term uses the photon transfer gain $g_i = (\langle\sigma_F^2\rangle - \langle\sigma_D^2\rangle)/\bar S$ from the flat and dark frames: $\sigma^2 = (g_1\tilde I_1 + k^2 g_2\tilde I_2 + \sigma_{D1}^2 + k^2\sigma_{D2}^2)/(2N-1) + (1+k^2)/12$, the last part being the 8-bit output of the running mean. The measured rms of $e$ can be compared with the predicted $\sqrt{\text{PRNU}^2 + \text{noise}^2}$. On a polarized part of the scene the fit takes the polarization for a mismatch, as the calibration of $k$ would.

The dark noise of a pixel is the standard deviation of its value over the $n$ dark frames,

$$
\sigma_{ij} = \sqrt{\frac{1}{n-1}\sum_{t=1}^{n}\big(D_{ij,t} - D_{ij}\big)^2},
$$

and the table gives its RMS over the frame, $\sqrt{\langle \sigma_{ij}^2\rangle}$, its median, the mean dark level $\bar D$ and the spatial spread of $D_{ij}$ (dark non-uniformity). The pixel response non-uniformity follows from the flat frame $F_{ij}$ with the dark frame subtracted when it is usable:

$$
S_{ij} = F_{ij} - D_{ij}, \qquad \bar S = \frac{1}{N}\sum_{ij} S_{ij}, \qquad S_{ij} = \bar S\,(1 + \gamma_{ij}), \qquad \gamma = \sqrt{\frac{1}{N}\sum_{ij}\gamma_{ij}^2}.
$$

Pixels below a tenth of the mean or at the clip level are left out of $N$ (in colour, $\bar S$ is taken per channel). $\gamma$ is shown on top of the Metrics view, in the flat-field panel and in the error budget. It contains everything that makes $S_{ij}$ differ from $\bar S$: vignetting of the lens and the cube as well as the pixel-to-pixel sensitivity. The averaged frames keep a residual noise $\sigma_{ij}/\sqrt n$, which adds $\varepsilon^2 = \big\langle(\sigma_{F,ij}^2/n_F + \sigma_{D,ij}^2/n_D)/\bar S^2\big\rangle$ to $\gamma^2$; the table also gives $\varepsilon$ and $\sqrt{\gamma^2 - \varepsilon^2}$. With Mono RAW pixels set to luma (3×3 or 5×5) the maps are of filtered pixels, and the filter lowers the pixel-to-pixel part; per-photosite values need **Photosites**.

**Presets.** Save, load and delete named configuration profiles. The channel balance `k` is not part of a preset: it belongs to the rig.

**Floating controls.** Quick-access buttons (stream toggle, snapshot, mode toggle, focus toggle) plus status pills showing the alignment state and the frame rate. The FPS pill reads `C1 30 FPS · C2 30 FPS · P 30 FPS`: the frames each camera delivers per second and the frame pairs the pipeline processes per second; a value turns amber when its camera falls below 90 % of the requested rate or loses frames, or when the pipeline falls behind the slower camera. Clicking it opens the frame-rate panel for the last 30 s: per line a small chart (requested rate dashed, red dots where frames were lost), min / avg / max, frames lost by each camera and, for the pipeline, the camera frames it did not use and the pairs the display skipped. Each camera view shows its own FPS as well. **HK's** opens the Actions & Keybinds menu, **?** the help.

---

## Saving data: snapshots and EXIF

A snapshot is never just a picture — it's a picture plus a record of how it was made.

**Image formats.** You can save the two cameras *combined* into one image, *separately* as two files (`_cam1` / `_cam2`, the **Separate files** option in the Snapshot panel), or save the *difference* map. File names carry a one-second timestamp; a second shot within the same second gets a `_2`, `_3`, … suffix rather than overwriting the first.

**Embedded parameter record.** Every snapshot carries, inside its EXIF `ImageDescription` tag, a JSON record of the full state: capture mode and timestamp, an optional user-supplied name, color mode, flip flags, time-buffer size, motion threshold, fusion state, bilateral filter settings, noise floor, intensity-stretch and peak-tracking flags, the channel balance `k` with its calibration record (`channelBalance`, see step 10), the flat-field record (`flatField`, step 1a) and the clip level (for diff snapshots also the display factor, the DN value at the top of the colour scale, the maximum |D|, the clipped / no-overlap fractions and the sharpness matching), the solved warp matrix and the manual 6-DOF adjustments, per-camera exposure (gain and shutter, and whether they were actually applied), the live sharpness values, the motion-active flag, diff-mode state and the frame count. In short: enough to reproduce the measurement. The record lives in the image file itself, so it cannot be separated from it; the preview window's METADATA panel reads it back, and so do standard tools (`exiftool`, file properties). Non-ASCII text (a Cyrillic snapshot name, say) is stored as JSON `\uXXXX` escapes, since the EXIF text field is ASCII.

**Embedded EXIF.** The EXIF block is written by a small hand-rolled writer (`exif_writer.cpp`): image description (the record above), make/model, software tag, and exposure time and ISO when manual exposure was applied through libcamera.

---

## Implementation notes

- **Threads.** Each camera has its own capture thread: it reads frames, converts them to the working format (Mono RAW or Color), applies the flat field (steps 1, 1a) and counts the frames it receives — the per-camera FPS. `CameraWorker`, a dedicated `QThread`, takes the newest frame of each camera once both have a new one and runs steps 2–6; its rate is the pipeline FPS and cannot exceed the slower camera. The per-pixel work of steps 4 and 6 is split into row bands over all cores, both cameras in one pass; the result is identical to the single-threaded computation. A camera frame counts as lost when its arrival leaves a gap of $n$ frame periods at the requested rate ($n - 1$ frames lost); a long interval followed by one shorter than half a period is a late read of a buffered frame, not a loss. Camera frames replaced in the hand-over slot before the pipeline took them count as unused. The main thread does registration, the difference and display. At most one frame pair is in flight: if the interface is still busy, the newest pair is dropped rather than queued, so latency never builds up. A dropped pair still feeds the motion model and the T-buffer but skips the bilateral filter and the sharpness metric, which only serve a pair that is shown.
- **Capture on the Pi.** Frames are read with GStreamer directly (`libcamerasrc ! … ! appsink`, in `gst_capture.cpp`), not through OpenCV's `VideoCapture`, because the appsink has to declare `GstVideoMeta` support. Without it `libcamerasrc` repacks every ISP buffer into a new one (the ISP pads its rows). Camera buffers are not CPU-cached and read at 0.6–1.1 GB/s per thread, so that repack alone took a full core for two 1456 × 1088 BGR streams. Mono RAW reads each 16-bit Bayer row once into a cached row and converts it there with NEON (1 ms per frame); the 3.2 MB read itself costs 3 ms per frame on an idle system and up to about 9 ms under load, which is most of the capture threads' CPU. Lost frames are counted from the sensor timestamps. A software `videoconvert` is never used: it took a full core per camera. Motion detection runs on a ≤ 320 px proxy made with a whole-number box filter (full-resolution MOG2 took ~40 ms per frame, a fractional `INTER_AREA` resize 6.6 ms).
- **Memory bandwidth is the limit at 1456 × 1088.** The Pi 5 sustains about 5 GB/s of CPU copying, and the camera front end and the ISP work in the same memory. When the processor takes most of it, in bursts as image processing does, the ISP falls behind and frames are lost before they reach the program. With a bare capture loop and paced background copying, 1 GB/s already cost 0.7 frames per second per camera and 3 GB/s about 4; the raw stream kept all 60 under 3 GB/s. The worker therefore moves as few bytes as it can: one pass of the running mean over a 16-bit accumulator (6 bytes per pixel instead of 14 for OpenCV's two passes over a float buffer), the sharpness metric without a Laplacian image, and the display resize: whole-number halvings, then a [1 2 1]/4 low-pass and `INTER_LINEAR`. `INTER_LINEAR` alone samples single photosites and turns whatever Bayer pattern is left in a Mono RAW frame into a visible grid of dots; the [1 2 1] kernel is zero at that frequency, and the pair costs half of a fractional `INTER_AREA`. Measured with $N = 8$, two 1456 × 1088 streams at 60 fps, a 1280 × 800 window, three runs each: before these changes (ISP grey) the cameras arrived at 33 fps with 27 frames lost per camera per second and 21 pairs/s were processed, at 92 % CPU. Mono RAW now receives 59.9 and 59.4 fps with 0.4 lost and processes 57 pairs/s (56–58) at 82 % CPU; with the window maximized 52 pairs/s. Color stays at 21 pairs/s: BGR is 4.8 MB per frame and three bytes per pixel in every step, and the ISP and its temporal denoise (which cannot be switched off from `libcamerasrc` in libcamera 0.5) need bandwidth of their own. For comparison, summing each 2 × 2 cell into one pixel (728 × 544) ran at 60.0 pairs/s with nothing lost at 39 % CPU.
- **Registration runs on its own thread**, so a slow solve never stalls capture. The solved matrix is stored in the settings file and restored on the next launch (the **Remember** checkbox).
- **Rendering.** Each frame is halved by 2 × 2 averaging while it stays at least twice the view size, area-resampled to the view size and drawn 1:1 by a raster `ImageView`; there is deliberately no `QOpenGLWidget`, which forced GL composition of the whole window on every frame.
- **Resource monitor.** A CPU/temperature pill in the top bar (amber at 70 °C, high load or a frequency cap; red at 80 °C, throttling or under-voltage). Click it for per-core load, app / GUI / pipeline-thread CPU, ARM clock, fan speed, Raspberry Pi throttle flags, RAM and the FPS of each camera, of the pipeline and of the display.

---

## Dependencies

| Component | Requirement |
|---|---|
| Compiler | C++17 (MSVC 2022, or GCC 10+) |
| Build system | CMake 3.16 or newer |
| Qt 6 | `Core`, `Gui`, `Widgets`, `Charts`, `OpenGL`, `OpenGLWidgets` (and `DataVisualization` for the integrated surface viewer) |
| OpenCV 4.x or 5.x | `core`, `imgproc`, `video` (background segmentation), `videoio`, `features2d`/`calib3d` (alignment) |
| Raspberry Pi only | `libcamera`, `gstreamer1.0`, and the GStreamer development files (`libgstreamer1.0-dev`, `libgstreamer-plugins-base1.0-dev`) for the direct capture path; without them CMake falls back to OpenCV `VideoCapture`, which is slower and has no raw mode |

> On Windows the bundled `CMakeLists.txt` defaults `Qt6_DIR` and `OpenCV_DIR` to local install paths: `D:/Qt/6.11.1/msvc2022_64` + `D:/opencv/build` for MSVC, `D:/Qt/6.11.1/mingw_64` + `D:/opencv/build_mingw/install` for MinGW. Adjust these to your machine, or pass them on the command line as shown below.

---

## Building from source

### Windows 11 (MSVC + Ninja)

1. Install Qt 6 (via the Qt Maintenance Tool) and OpenCV (prebuilt or self-compiled).
2. Open the **Developer Command Prompt for VS 2022**.
3. Configure and build:

```cmd
mkdir build && cd build
cmake -G "Ninja" ^
  -DQt6_DIR="C:/Qt/6.11.1/msvc2022_64/lib/cmake/Qt6" ^
  -DOpenCV_DIR="C:/opencv/build" ^
  -DCMAKE_BUILD_TYPE=Release ..
cmake --build . --config Release
```

On Windows the build automatically runs `windeployqt` and copies the required OpenCV DLLs (and, with MinGW, the compiler runtime) next to the executable, so the build output is ready to run and can be zipped as is for another computer.

### Windows 11 (MinGW, no Visual Studio)

The Qt installer ships MinGW (`D:\Qt\Tools\mingw1310_64`), CMake and Ninja. The OpenCV prebuilt is an MSVC build and cannot be linked with MinGW, so OpenCV is built once from `D:\opencv\sources` into `D:\opencv\build_mingw\install` with the same MinGW (CMake, `-G Ninja`, `BUILD_opencv_world=OFF`, `CPU_BASELINE=SSE3`, `CMAKE_INSTALL_PREFIX` set to that folder). Keep the SSE3 baseline: with a higher one (AVX2) OpenCV fails to load on processors without that instruction set and the app stops at start with error 0xc0000142; faster code paths are still chosen at run time. Then:

```cmd
cmake --preset mingw-release
cmake --build out\build\mingw-release
```

### Linux desktop

```bash
mkdir build && cd build
cmake -G "Ninja" -DCMAKE_BUILD_TYPE=Release ..
cmake --build .
```

> **Build targets.** Besides the main `DualCam` executable, the project defines `test_exif` (a tiny EXIF round-trip check, run with `ctest`) and a standalone `DualCamViewer`. With `-DDUALCAM_SEPARATE_VIEWER=ON` the main app opens the profile and 3-D surface viewers in that separate process instead of in-process.

---

## Running on a Raspberry Pi 5

**Quick install** on Raspberry Pi OS (Bookworm or Trixie, desktop):

```bash
git clone https://github.com/overl00ker/DualCam.git ~/DualCam
cd ~/DualCam
bash setup-pi.sh
```

[`setup-pi.sh`](setup-pi.sh) installs the packages, builds a Release version into `build/` and adds **DualCam** to the applications menu. Start it from the menu or with `~/DualCam/build/DualCam`. The first build takes a few minutes. To update to the latest version from GitHub later:

```bash
cd ~/DualCam
bash setup-pi.sh --update
```

**What the script installs.** `build-essential cmake ninja-build`, `qt6-base-dev qt6-charts-dev`, Qt Data Visualization — `qt6-datavisualization-dev` on Bookworm (Debian 12), `qt6-datavis3d-dev` on Trixie (Debian 13); the script picks whichever exists — `libopencv-dev`, the GStreamer base and good plugins and their development files, and `gstreamer1.0-libcamera` (the `libcamerasrc` element) and `rpicam-apps` if they are missing. To do it by hand, install the same packages and build as for Linux above.

**After installing.** Settings live in `~/.config`, separately from any other computer: calibrate the alignment and `k` on the Pi itself, with its own cameras and the exposure you will measure with.

On the Pi the capture path uses a GStreamer `libcamerasrc` pipeline and expects two `libcamera`-visible cameras; if fewer than two are found the app warns and attempts a fallback.

At startup the app reads the sensor modes from `rpicam-hello --list-cameras` and only offers resolutions the sensors can deliver — the ISP scales down, never up. For the IMX296 global-shutter cameras that means at most 1456×1088 @ 60 fps (offered as the "native" entries); a saved or custom mode above that is shrunk to fit, keeping its aspect ratio.

---

## Hotkeys & presets

Every action in the app — starting cameras, taking a snapshot, toggling diff or focus mode, opening dialogs — is a named command that you can bind to any key combination. Open **Actions & Keybinds** from the **?** button to see and remap them.

Your keybindings, pipeline parameters, the alignment matrix and the channel balance `k` are persisted to the OS configuration location (`AppConfigLocation`) automatically, and named **presets** let you keep several processing configurations and switch between them instantly. Presets do not touch `k`.

---

## Project layout

```
DualCam/
├── main.cpp              # Application entry point
├── mainwindow.h/.cpp     # UI, rendering, analysis, presets, hotkeys,
│                         #   plus the CameraWorker capture/processing thread
├── bayer_mono.h/.cpp     # Mono RAW: Bayer frame to grey (Sharp / Smooth / Photosites)
├── gst_capture.h/.cpp    # Direct GStreamer (libcamerasrc) capture, Linux only
├── physics_metrics.h/.cpp # Fit of the error budget (8) to the live difference
├── pipeline_diagram.h/.cpp # Signal-path diagram of the Theory pages
├── exif_writer.h/.cpp    # Minimal JPEG EXIF reader/writer
├── resource_monitor.h/.cpp # CPU / temperature / throttling / FPS sampling
├── viewer_*.cpp/.h        # Auxiliary profile / surface viewers (optional target)
├── test_exif.cpp         # EXIF round-trip test target
├── test_bayer_mono.cpp   # Mono RAW conversion test target
├── test_physics_metrics.cpp # Error-budget fit test target
├── CMakeLists.txt        # Build configuration
├── CMakePresets.json     # CMake preset definitions
├── setup-pi.sh           # One-command install and build on Raspberry Pi OS
├── resources.qrc         # Qt resources (icon, interface font)
├── fonts/                # IBM Plex Sans and IBM Plex Math (SIL OFL 1.1), built into the binary
├── appicon.rc            # Windows icon resource
└── icon.ico / icon.png   # Application icon
```

The bulk of the application lives in `mainwindow.cpp` — it owns the window, the image views, the charts, the snapshot logic and the `CameraWorker` thread that does the actual capture and per-frame processing.

---

## Troubleshooting

**The app builds but can't find Qt or OpenCV at configure time.** Point `Qt6_DIR` and `OpenCV_DIR` at your own install paths, either by editing `CMakeLists.txt` or by passing `-D...` on the `cmake` command line.

**It runs but a camera view stays blank.** Check the source selection in the Capture panel — on Windows the camera index must match a device DirectShow can see; on the Pi the two cameras must be visible to `libcamera`.

**Automatic alignment fails or looks wrong.** Feature-based registration needs texture to lock onto. On low-contrast or near-identical scenes it can fail the internal sanity check; fall back to the manual 6-DOF dialog and align by eye.

**Low frame rate or a hot Pi.** Click the FPS pill for the frame-rate panel and the CPU pill for the resource monitor. If a camera (`CAM1`, `CAM2`) delivers less than the requested rate, the sensor or its capture thread is the limit (a shutter longer than the frame period lowers the rate on purpose, see step 17). If both cameras keep up but `P` (`pipeline` in the overlay) is lower while `PIPE` thread CPU is near 100 %, the per-frame processing is the limit — the bilateral filter is the most expensive option. `THROT now: throttled` or a temperature above 80 °C means the SoC is being slowed down: improve cooling. `under-voltage` means the power supply is too weak.

**Manual exposure has no effect.** Gain and shutter are passed to the sensors through the libcamera pipeline, so they apply to the Pi's CSI cameras only. USB / DirectShow / V4L2 cameras (the fallback path, e.g. on Windows) keep their own exposure; the status bar says so when you change it.

**The difference of an unpolarized scene is not zero.** Work through the [error budget](#error-budget) in order. Lock the exposure (MAN, same gain and shutter for both cameras), register the channels, then press **Calibrate k** on a matte, evenly lit, unpolarized target. If the line under `k` says *Exposure changed since calibration*, calibrate again. Bright outlines that remain are a focus mismatch (step 8); a fine fixed pattern proportional to brightness, or a residual growing towards the edges, is pixel-response non-uniformity and vignetting: take a flat field (step 1a) and calibrate `k` again. Saturated areas are zero by construction once both cameras clip.

**The difference map is all noise.** Raise the noise floor in the Diff panel (step 12), and make sure the two streams are registered first — an unregistered difference is dominated by registration error, not by the signal you care about.

---

## License & credits

Developed for the scientific and research work of the **Institute of Physics, National Academy of Sciences of Ukraine (IF NASU)**.

Built on the shoulders of the [Qt](https://www.qt.io/) and [OpenCV](https://opencv.org/) projects.
