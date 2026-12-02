# Theory

Derivations and stability limits behind the hybrid model of the [README](README.md). Units: $B_0 = n_0 = m_p = e = \mu_0 = 1$, so lengths are in $d_i$, times in $\Omega_{ci}^{-1}$ and velocities in $v_A$.

## Hyper-resistivity

The `nu` term of Ohm's law is $-\nu\nabla^2\vec j$, with $\vec j = \nabla\times\vec B$. In Faraday's law it becomes $-\nu\nabla^4\vec B$, a dissipation rate $\sim\nu k^4$ that removes grid-scale whistlers while barely touching long wavelengths ($\eta$ acts as $\eta k^2$). In 1D, $\nabla^2\vec j = \partial_x^2\vec j$ is the three-point stencil obtained by applying the Yee derivative twice (primal → dual → primal). Two caveats:

- In this Ohm's law, $\eta$ and $\nu$ act on $\vec E$, which the ions also feel, so they do not only dissipate. For cold parallel modes with $\eta' = \eta + \nu k^2$, the dispersion relation (derived in [R and L waves](#r-and-l-waves)) becomes $\omega^2 + a\omega - a = 0$ with $a = k^2(1 + i\eta')$. At $k d_i = 1$ the R mode is damped ($\gamma_R = -1.17\,\eta'$) but the L mode *grows* slowly ($\gamma_L = +0.17\,\eta'$): the energy budget picks up $\eta'\!\int n\,\vec j\cdot\vec u$, which is positive when the ions move faster than the current, as in the L mode. Both rates are reproduced by the `[hyper]` test ([TESTS.md](TESTS.md)).
- The term is explicit, so it does not allow a larger `dt`: it adds its own stability limit (see [Stability](#stability-of-the-time-step)). Its purpose is to clean grid-scale noise, e.g. in `thermal_noise`.

## Stability of the time step

The fastest grid mode, $k = 2/dx$, oscillates as a whistler ($\omega \approx k^2 |B_0|/n$) and decays by resistivity and hyper-resistivity (rate $\gamma = \eta k^2 + \nu k^4$). With 2 corrections the ICN amplification factor is $g(z) = 1 - z + z^2/2 - z^3/4$, $z = dt\,(\gamma + i\omega)$, and $|g| \le 1$ holds up to $|z| = 2$ on the imaginary axis but only $|z| \approx 1.77$ in between. The driver therefore warns when $dt > r/|\gamma + i\omega|$, with $r = 2$ for $\gamma = 0$ (i.e. $dt < n\,dx^2/(2|B_0|)$) and $r = 1.75$ otherwise (`timestepLimit`, at most 12.5% below the exact boundary). With $dx = 2\pi/64$: for $\nu = 0$ the runs blow up between $dt = 0.004$ and $0.005$, as predicted (limit $0.0048$); with $\nu = 0.005$ the limit drops to $0.0018$, and the `alfven_R` setup ($dt = 0.002$) blows up once `nu=0.005` is added. A naive pure-diffusion estimate $dt < dx^4/(8\nu) = 0.0023$ would miss this.

## Why two corrections

Each correction pushes and deposits every particle again, so with many particles per cell the cost of a step is roughly proportional to `iterations`, and a third correction costs about 50% more. The extra cost buys little, because the corrections converge to the Crank–Nicolson solution, which already has an $O(dt^2)$ error. Two corrections reach that order, and more do not raise it. For a pure oscillation of the field equation alone ($z = i y$, $y = \omega\,dt$, as for a grid-scale whistler), the corrections change $|g|^2$ as follows:

| corrections | $\lvert g\rvert^2$ | |
|---|---|---|
| 1 | $1 + y^4/4$ | unstable: every wave grows |
| 2 (default) | $1 - y^4/4 + y^6/16$ | stable for $y \le 2$, damping $\sim y^4$ |
| 3 | $1 - y^6/16 + y^8/64$ | stable for $y \le 2$, damping $\sim y^6$ |
| $\infty$ (CN) | $1$ | no damping, for $y < 2$ |

The limit $y \le 2$ does not move: it is the convergence condition $|z/2| < 1$ of the fixed-point iteration, and beyond it more corrections only make things worse. The only gain is less numerical damping at grid scale, where hyper-resistivity removes the waves anyway; long waves ($y \ll 1$) barely feel either term. To improve long-wave accuracy, reduce $dt$ (error $\propto dt^2$) rather than add corrections. (The rows for 1 and 3 corrections are computed analytically, not measured.)

## R and L waves

The validation waves are not in the course slides; they are the standard parallel electromagnetic waves (R and L waves in F. F. Chen, *Introduction to Plasma Physics and Controlled Fusion*, ch. 4), in the limit of cold ions and massless electrons. Derivation from the hybrid equations above:

1. *Equilibrium*: $n = 1$, $\vec u = 0$, $\vec E = 0$, $\vec B_0 = \hat x$. Nothing moves.
2. *Perturbation*: transverse fields written as complex numbers, $b = B_y + iB_z$, $w = u_y + iu_z$, $e = E_y + iE_z$, all $\propto e^{i(kx - \omega t)}$. The motion is transverse, so the density stays uniform and the pressure term drops out.
3. *Complex identities*: for a transverse vector $\vec v$, $\vec v\times\hat x \leftrightarrow -i\,v$; in 1D, $\nabla\times$ acts as $i\partial_x \to -k$. Hence $j = -k\,b$ (Ampère) and $\partial_t b = k\,e$ (Faraday).
4. *Ohm* (linearized, $\vec v_e = \vec u - \vec j$): $e = -(\vec u - \vec j)\times\hat x \to i(w - j) = i(w + kb)$.
5. *Ion momentum*: $\partial_t w = e - iw = ikb$, so $-i\omega w = ikb$ and
$$w = -\frac{k}{\omega}\,b$$
This is the ion velocity loaded with the wave, so that only one branch is excited.
6. *Faraday*: $-i\omega b = k\,e = i k w + i k^2 b = i k^2 b\left(1 - \tfrac{1}{\omega}\right)$, which gives the dispersion relation
$$\omega^2 + k^2\omega - k^2 = 0 \quad\Rightarrow\quad \omega = \frac{k^2}{2}\left(-1 \pm \sqrt{1 + \frac{4}{k^2}}\right)$$

The $+$ root ($\omega > 0$) is the **L** wave: it rotates with the ions and saturates at the ion cyclotron frequency, $\omega \to \Omega_{ci} = 1$ as $k\to\infty$. The $-$ root ($\omega < 0$) is the **R** wave or whistler: it rotates with the electrons and grows as $\omega \approx -k^2$, because the electron resonance $\Omega_{ce}$ is infinite for massless electrons. For $k d_i \ll 1$ both reduce to the Alfvén wave, $|\omega| = k$. At $k d_i = 1$, $\omega_L = (\sqrt5 - 1)/2 = 0.618$ and $\omega_R = -(\sqrt5 + 1)/2 = -1.618$. Adding a dissipative term $\eta' j$ to Ohm's law (step 4) replaces $k^2$ by $a = k^2(1 + i\eta')$, which gives the hyper-resistive rates of [Hyper-resistivity](#hyper-resistivity).

## Dispersion on the mesh

On the mesh the same derivation gives $\omega^2 + (K^2 - \sigma)\,\omega - K^2 = 0$, with the Yee wavenumber $K = (2/\Delta x)\sin(k\Delta x/2)$ and $\sigma = 4\sin^2(k\Delta x/2)\,(1/6 + 1/(12\,\text{ppc}^2))$, by which the linear shape (gather, then deposit) reduces the ion response (`discreteWaveFrequency`, also `pic.discrete_wave_frequency` in Python). It is the exact linear dispersion of the code's spatial discretization, and the eigenmode tests compare with it; see [TESTS.md](TESTS.md).
