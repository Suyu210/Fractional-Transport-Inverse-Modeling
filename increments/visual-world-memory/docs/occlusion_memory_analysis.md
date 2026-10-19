# How temporal kernels shape visual memory without observations

The model distributes past information across a finite set of temporal modes and transports it along candidate motion directions. The question is specific: **once images stop arriving, how do the content and evidence in these modes determine the memory, and under what conditions should fractional structure make a difference?**

We analyze the unit-gain write recurrence in [occlusion_models.py](../fvm/occlusion_models.py), with the experiment defined in the [occlusion protocol](occlusion_protocol.md). The derivations fix the state at the start of occlusion and one velocity hypothesis, then follow the propagation of that state. Independently trained networks may have different write rules, initial states and decoders; the experiments compare those differences.

## 1. Fix a velocity hypothesis and follow one transport trajectory

Let time zero be the instant immediately after the last observation has been written. For mode $j$, the feature numerator is $Z_j(0)$, the nonnegative evidence is $E_j(0)$, and the one-step decay factor is $\rho_j$. These are arrays on the spatial grid; the feature numerator may have several channels.

For a fixed candidate velocity $v$, spatial transport at step $s$ is determined by $v-a_s$, where $a_s$ is the camera action. All temporal modes share these transports. Let $P_h$ denote the composition of the first $h$ transport steps. On the periodic grid, it is a pixel permutation that preserves nonnegativity and the maximum norm.

With no new observation, the recurrence immediately gives

```math
Z_j(h)=\rho_j^h P_h Z_j(0),
\qquad
E_j(h)=\rho_j^h P_h E_j(0).
```

The proof is by induction: each step applies the common transport and then multiplies by a scalar decay factor. Scalar multiplication commutes with the pixel permutation.

To identify the same content as it moves over time, evaluate the states along one transport trajectory. Fix an initial pixel $y$, denote its location after $h$ transport steps by $x_h$, and set

```math
z_j=Z_j(0,y),
\qquad
e_j=E_j(0,y).
```

Then $Z_j(h,x_h)=\rho_j^h z_j$ and $E_j(h,x_h)=\rho_j^h e_j$. At a fixed screen pixel, observations at different times may instead correspond to different starting points. The temporal limits and error bounds below are therefore understood along the same transport trajectory defined above.

## 2. Normalized memory is a positive mixture of modal content

Let the readout weights satisfy $c_j\geq0$ and $\sum_j c_j=1$. They remain constant during inference with a fixed checkpoint. For a mode with $e_j\gt0$, define its normalized content at the start of occlusion by

```math
r_j=\frac{z_j}{e_j}.
```

The implementation starts from zero states and writes bounded features with nonnegative assignment weights. If the absolute value of every input feature channel is at most $F$, then $\lVert z_j\rVert_\infty\leq F e_j$ holds throughout. In particular, zero evidence implies a zero numerator. Both the image channel and the hyperbolic-tangent feature channels in this experiment admit $F=1$.

The aggregate numerator and evidence are

```math
N_h=\sum_j c_j\rho_j^h z_j,
\qquad
D_h=\sum_j c_j\rho_j^h e_j.
```

When $D_h\gt0$, the ideal normalized memory satisfies

```math
R_h=\frac{N_h}{D_h}
=\sum_{j:e_j\gt0}\pi_j(h)r_j,
\qquad
\pi_j(h)=\frac{c_j e_j\rho_j^h}{D_h}.
```

These weights are nonnegative and sum to one. Thus, along a common transport trajectory, **each mode retains its normalized content while no new image arrives; time changes its relative share in the final readout.** The memory stays within the convex hull of the existing modal content and satisfies $\lVert R_h\rVert_\infty\leq F$.

This gives a direct interpretation of finite-state memory: by the start of occlusion, different modes have formed different summaries of the past. Subsequent prediction reweights, transports and decodes those summaries.

## 3. Identical modal content cancels kernel shape in the normalized feature

If all modes with positive contributions share the same content, so that $r_j=r$, then every duration without observations satisfies

```math
R_h=r.
```

Under this condition, changing the temporal weights leaves the ideal normalized feature unchanged for the fixed velocity hypothesis and transport trajectory. The common decay cancels between numerator and denominator.

More generally, hold the current modal states fixed and perturb the logarithm of a positive mixture weight. Then

```math
\frac{\partial R_h}{\partial\log c_j}
=\pi_j(h)\bigl(r_j-R_h\bigr).
```

For a free kernel with softmax parameterization, differentiation with respect to its $j$-th weight parameter gives the same expression. This derivation treats the modal states at the start of occlusion as fixed. Gradients through the full training computation also include the dependence of earlier states and writes on the parameters.

The expression connects the effect of kernel structure to differences in history. Changing a mode's weight appreciably changes the normalized feature only when the mode has both a substantial current share and content that differs from the existing mixture. If all modes record the same stable information, temporal weights naturally have little effect on that part of the representation.

The model also supplies the decoder with evidence confidence

```math
Q_h=\frac{D_h}{1+D_h}.
```

Equal normalized features can still have different evidence strengths. The final prediction also combines evidence and features across several velocity hypotheses. The cancellation property above therefore describes the normalized feature within one fixed velocity hypothesis; it does not imply identical predictions from two complete networks.

## 4. A finite-step error bound for slow-mode dominance

Let $a_j=c_j e_j$ and retain only effective modes with $a_j\gt0$. Denote the largest decay factor among them by $`\rho_*`$ and the corresponding set of slow modes by $S$. Several modes may share this factor. Define

```math
A_* = \sum_{j\in S}a_j,
\qquad
R_* = \frac{\sum_{j\in S}a_j r_j}{A_*}.
```

Here $`A_*\gt0`$. For the remaining modes, set $`q_j=\rho_j/\rho_*`$, so that $0\lt q_j\lt1$. Dividing both numerator and denominator by $`\rho_*^h`$ gives the exact identity

```math
R_h-R_*
=\frac{\sum_{j\notin S}a_j q_j^h(r_j-R_*)}
       {A_*+\sum_{j\notin S}a_j q_j^h}.
```

The triangle inequality yields a finite-step bound that retains the individual differences between modes:

```math
\lVert R_h-R_*\rVert_\infty
\leq
\frac{\sum_{j\notin S}a_j q_j^h
      \lVert r_j-R_*\rVert_\infty}
     {A_*+\sum_{j\notin S}a_j q_j^h}.
```

If at least one faster mode exists, let $A_f=\sum_{j\notin S}a_j$ and $q=\max_{j\notin S}q_j$. Since modal content and its positive mixtures are bounded by $F$, we further obtain

```math
\lVert R_h-R_*\rVert_\infty
\leq
\frac{2F A_f q^h}{A_*+A_f q^h}
\leq
2F\frac{A_f}{A_*}q^h.
```

If no faster mode exists, $`R_h=R_*`$ holds from the first step. For ideal normalization, the share of faster modes decreases as the interval without observations grows, and the slow-mode summary eventually dominates. If there is only one effective slowest mode, $`R_*`$ is its content.

The bound identifies two controls: ratios of decay factors determine how quickly modal shares disappear, while initial evidence and mixture weights determine competition over a finite time interval. Methods with the same decay factors, the same initial state and positive weight on the slowest mode can have the same ideal limit while behaving differently over the finite intervals relevant to the experiment.

### The interval in which the numerical evidence floor is inactive

The implementation uses $\varepsilon=10^{-6}$ and reads

```math
R_h^{(\varepsilon)}
=\frac{N_h}{\max(\varepsilon,D_h)}
=\frac{D_h}{\max(\varepsilon,D_h)}R_h.
```

The preceding equalities and slow-mode bounds therefore apply directly to the implemented normalized feature over the interval where $D_h\geq\varepsilon$. A convenient sufficient condition is

```math
A_*\rho_*^h\geq\varepsilon,
```

because the other modes contribute nonnegative evidence. When $`A_*\geq\varepsilon`$ and $`\rho_*\lt1`$, the following time range satisfies this condition:

```math
0\leq h\leq
\frac{\log(A_*/\varepsilon)}{-\log\rho_*}.
```

All decay factors in this experiment are less than one. If the interval without observations grows indefinitely, evidence eventually falls below the floor and the implemented normalized feature tends to zero. The slow-mode limit of the ideal ratio describes the mathematical expression with that floor removed. Combining the finite-step error bound with the interval of sufficient evidence connects the analysis to the implementation.

## 5. When observations return, the kernel also controls the combination of old and new information

When an image returns at a transported location, the write network assigns a nonnegative weight $b$ and a feature $f$ to the current velocity hypothesis. A unit-gain write adds the same feature contribution $bf$ and evidence $b$ to every mode. Since $\sum_j c_j=1$, the aggregate update is

```math
N_h^+=N_h+bf,
\qquad
D_h^+=D_h+b.
```

If the evidence floor is inactive and $D_h+b\gt0$, the updated normalized feature is

```math
R_h^+
=\frac{D_h}{D_h+b}R_h
+\frac{b}{D_h+b}f.
```

This is again a positive mixture, with explicit shares for historical information and the current observation. Even if two temporal kernels yield the same $R_h$ at the end of occlusion, different values of $D_h$ produce different update magnitudes when a new observation arrives.

The comparison conditions on a fixed current write $b,f$. The actual write network also reads the previous memory, so it can learn updates that depend on history. Recovery predictions follow the order "predict, then receive the image," allowing long-term retention and the incorporation of new information to be examined separately.

## 6. Conditions under which structure can help

These properties focus the next analysis on three cases.

- **Repeated writes form different summaries of the past.** When object appearance, local visibility or assignment to motion hypotheses changes over time, different modes retain different content. A power-law structure prescribes their relative shares and organizes information across several time scales.
- **History contains conflicting information that must be weighed.** Earlier and later observations, motion hypotheses or visual distractions can leave different evidence. Differences in modal content determine what a change in weights can affect. The finite-step bound further explains how the target occlusion duration and modal decay rates jointly determine which differences remain influential.
- **Observations return after a long absence.** The remaining historical evidence controls the combination of old and new information. Comparing the first recovery prediction with errors after successive observations helps separate retention from adaptation during recovery.

These identities make the role of fractional structure concrete: selecting history over a finite horizon, retaining evidence and controlling updates. Full-scene error, known-object error and recovery curves provide corresponding experimental views. These conclusions follow from the recurrence itself and do not assume which kernel achieves the lowest prediction error in the current experiment.

## 7. Next implementation: normalized content and log evidence

The analysis suggests a direct numerical improvement: store normalized content $R_j$ and log evidence $L_j$ in each mode so that historical content remains usable when evidence is small. The aim is to represent very small evidence and its relative weights stably, addressing division of tiny numerators by tiny denominators through the state representation. The following is the next implementation design; **this version has not yet been implemented or trained in the current experiment**.

### State and spatial propagation

At locations with positive evidence, define

```math
R_j=\frac{Z_j}{E_j},
\qquad
L_j=\log E_j.
```

Each location still stores the feature channels and one evidence channel. Temporal decay acts on both the original numerator and denominator, so a step without observation can be written as

```math
R_j^{\mathrm{next}}=P R_j,
\qquad
L_j^{\mathrm{next}}=P L_j+\log\rho_j
=P L_j-\frac{1}{\tau_j}.
```

Here $P$ is the pixel permutation that transports the state under the same velocity hypothesis at that step. Normalized content moves in space while evidence decreases over time in the logarithmic domain, directly realizing the propagation property derived above.

### A stable unit-gain write update

An observation supplies assignment weight $b$ and feature $f$. For a positive write, set $u=\log b$. Update the log evidence through a stable two-term log-sum operation:

```math
L_j^+=\mathrm{logaddexp}(L_j,u)
=\log\bigl(\exp(L_j)+\exp(u)\bigr).
```

A numerically stable log-sum implementation avoids forming the potentially tiny original evidence directly. Then define

```math
w_j^{\mathrm{old}}=\exp(L_j-L_j^+),
\qquad
w_j^{\mathrm{new}}=\exp(u-L_j^+),
\qquad
R_j^+=w_j^{\mathrm{old}}R_j+w_j^{\mathrm{new}}f.
```

The two weights are nonnegative and sum to one, so the update preserves bounded features. Substituting $E_j=\exp(L_j)$ and $b=\exp(u)$ gives

```math
R_j^+
=\frac{E_jR_j+bf}{E_j+b}
=\frac{Z_j+bf}{E_j+b}.
```

This is algebraically equivalent to the ideal normalized ratio after the original unit-gain write, with an explicit balance between old and new information.

### Readout across temporal modes and velocity hypotheses

For each velocity hypothesis, first compute the log mass of each mode and its aggregate:

```math
m_j=\log c_j+L_j,
\qquad
\lambda=\mathrm{LSE}_j(m_j)
=\log\sum_j\exp(m_j).
```

Here $\mathrm{LSE}$ denotes a stable log-sum-exp. Readout across modes uses relative log masses:

```math
\pi_j=\exp(m_j-\lambda),
\qquad
R=\sum_j\pi_j R_j,
\qquad
Q=\sigma(\lambda).
```

The vector $\pi$ is exactly the softmax of $m$, and $\sigma$ is the sigmoid. Since $\lambda=\log D$, confidence still satisfies

```math
Q=\frac{D}{1+D}.
```

Feature aggregation and confidence thus retain their original mathematical meanings: small evidence can reduce confidence while the associated normalized historical content remains stably represented.

Finally, use log weights when combining the first feature channel from different velocity hypotheses into a base image. If the log total evidence for velocity hypothesis $v$ is $\lambda_v$, then

```math
\beta_v
=\exp\bigl(\lambda_v-\mathrm{LSE}_u(\lambda_u)\bigr),
\qquad
I_{\mathrm{base}}=\sum_v\beta_v R_{v,0}.
```

This equals the ideal evidence-weighted base intensity wherever total evidence is positive. The prediction network continues to read the normalized features and confidence for each velocity hypothesis, and the base-intensity clipping and decoder architecture can remain unchanged. Both normalizations involving tiny evidence are then computed through stable relative weights.

### Zero evidence and computational budget

Use the conventions $L_j=-\infty$ and $R_j=0$ for zero evidence. A zero write corresponds to $u=-\infty$. If both old evidence and the new write are zero, retain the zero-evidence state and explicitly skip the subtraction of two negative infinities. If only the new write is positive, set $R_j^+=f$ directly. For a mode with zero weight, use $\log c_j=-\infty$. If a velocity hypothesis or an entire pixel has no support, an explicit branch likewise returns zero features and zero confidence. Apply softmax only at locations with positive support to avoid an undefined all-negative-infinity input.

With the same FP32 storage, each mode and location still uses $C_f+1$ channels, leaving persistent state capacity unchanged. At runtime, log sums and exponentials replace some multiplications and divisions; per-step latency and training GPU memory must be measured after implementation. Finite precision may still discard terms with extremely small relative shares, but this representation can preserve the dominant relative structure when all absolute evidence values decay together.

Along the same write and transport path, at locations with positive evidence, these recurrences are algebraically equivalent to the ideal ratio without an evidence floor. Subsequent experiments can compare kernel shapes within this common stable representation and focus on the predictive value of temporal structure.
