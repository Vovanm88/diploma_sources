# Дистилляция FM-модели через локальные flow maps и «трубку» вокруг траектории

## Короткая версия идеи

Хотим дистиллировать `FM-teacher -> FM-student` не только как регрессию мгновенного поля скоростей, а как обучение **локальной карты перехода** на коротком участке траектории:

\[
F_T^{t \to t+2h}(x_t)
\approx
F_S^{t \to t+2h}(x_t).
\]

Teacher делает два коротких шага, student — один длинный:

```python
x0 = encode(sample(images))
x1 = randn_like(x0)

t = sample(...)
h = sample_step(...)

xt = interpolate(x0, x1, t)

xT1 = solve_step(teacher, xt, t, h)
xT2 = solve_step(teacher, xT1, t + h, h)

xS2 = solve_step(student, xt, t, 2*h)
```

Базовый shortcut-loss:

\[
\Delta_T = x_{T,2} - x_t,\qquad
\Delta_S = x_{S,2} - x_t,
\]

\[
\mathcal L_{\text{pair}} = \|\Delta_S-\Delta_T\|^2.
\]

Хотим добавить **распределенческий** член, похожий на Wasserstein, чтобы student совпадал с teacher не только поточечно, но и по закону локальных переходов.

---

## 1. Что именно дистиллируется

### 1.1. Не поле, а локальная flow map

Обычный FM учит поле скоростей

\[
v_\theta(x,t),
\]

которое определяет ODE-поток. Но для few-step / shortcut sampling интереснее напрямую учить двухвременную карту

\[
F^{s\to t}(x_s),
\]

которая переносит состояние из момента \(s\) в момент \(t\). Это близко по духу к:

- **Shortcut Models** — один длинный шаг должен согласовываться с несколькими короткими шагами;
- **Flow Map Matching** — обучение двухвременной flow map вместо мгновенного velocity field.

Для локальной дистилляции:

\[
F_T^{t\to t+2h}(x)
=
\Phi_T^{t+h\to t+2h}\bigl(
\Phi_T^{t\to t+h}(x)
\bigr),
\]

\[
F_S^{t\to t+2h}(x)
\approx
\Phi_S^{t\to t+2h}(x).
\]

---

## 2. Почему одного paired-loss мало

Paired loss

\[
\|\Delta_S(x_t)-\Delta_T(x_t)\|^2
\]

заставляет student копировать teacher **на самих точках teacher path**.

Но при few-step sampling student уже после первого грубого шага может оказаться не ровно на teacher-induced marginal \(p_t^T\), а на немного сдвинутом распределении \(q_t^S\). Тогда на следующем шаге student видит состояния, которых почти не было в обучении.

Проблема не в том, что \(p_t\) у FM «тонкое» в строгом смысле — при гауссовой компоненте путь full-dimensional. Проблема в том, что student должен быть правильным не только на центральном слое \(p_t\), но и в небольшой окрестности состояний, куда он сам реально может уехать из-за ошибки крупного шага.

Отсюда идея: дистиллировать не только саму траекторию, а **трубку вокруг неё**.

---

## 3. Трубка вокруг промежуточного сечения

Вместо входа \(x_t\) используем зашумлённый вход

\[
\tilde x_t = x_t + \delta(t,h)\,\eta,\qquad
\eta\sim \mathcal N(0,I).
\]

Teacher при этом остаётся **детерминированным**:

\[
\tilde x_t
\mapsto
F_T^{t\to t+2h}(\tilde x_t).
\]

То есть мы не меняем teacher dynamics, а просто расширяем область, на которой требуем от student правильный локальный flow map.

```python
xt = interpolate(x0, x1, t)

delta = tube_width(t, h)
xt_tilde = xt + delta * randn_like(xt)

xT1 = solve_step(teacher, xt_tilde, t, h)
xT2 = solve_step(teacher, xT1, t + h, h)

xS2 = solve_step(student, xt_tilde, t, 2*h)

dT = xT2 - xt_tilde
dS = xS2 - xt_tilde
```

Формально мы обучаем student на распределении

\[
\tilde p_t = p_t * \mathcal N(0,\delta(t,h)^2 I),
\]

а не только на \(p_t\).

### 3.1. Почему это лучше, чем шумить teacher между шагами

Если добавлять шум **между teacher-steps**,

\[
x_{k+1}=x_k+h\,v_T(x_k,t_k)+\sigma_k\xi_k,
\]

то target уже не является flow map teacher-ODE. Это новое стохастическое переходное ядро. Детерминированный student в общем случае не может воспроизвести conditional law такого teacher при фиксированном \(x_t\).

Если же шум добавляется **до** teacher solve, target остаётся детерминированной картой teacher, просто входы берутся из более широкой окрестности.

### 3.2. Локальная интерпретация

Для малого \(\delta\):

\[
F(x+\delta\eta)\approx F(x)+J_F(x)\,\delta\eta.
\]

Поэтому обучение на \(\tilde x_t\) неявно заставляет student совпадать с teacher не только по значениям карты, но и по локальной чувствительности:

\[
J_{F_S}(x)\approx J_{F_T}(x).
\]

То есть это не просто data augmentation, а способ копировать **локальную геометрию flow map**.

---

## 4. Какой Wasserstein-like loss ставить

### 4.1. По endpoint’ам

\[
\mathcal L_W^{\text{end}}
=
W\bigl(
\{x_{S,2}^{(i)}\},
\{x_{T,2}^{(i)}\}
\bigr).
\]

Плюс: напрямую сравнивает распределение концов сегмента.  
Минус: разрешает глобально перемешать соответствия между разными стартовыми точками.

### 4.2. По displacement’ам

\[
\mathcal L_W^{\Delta}
=
W\bigl(
\{\Delta_S^{(i)}\},
\{\Delta_T^{(i)}\}
\bigr).
\]

Плюс: сравнивает закон локальных смещений.  
Минус: не учитывает, **из каких областей** латентного пространства эти смещения происходят.

### 4.3. По переходным мерам — предпочтительный вариант

Сравниваем не только смещение, а пару

\[
z_S=(\tilde x_t,\Delta_S),\qquad
z_T=(\tilde x_t,\Delta_T).
\]

Тогда

\[
\mathcal L_W^{\text{joint}}
=
W\Bigl(
\mathrm{Law}(\tilde x_t,\Delta_S),
\mathrm{Law}(\tilde x_t,\Delta_T)
\Bigr).
\]

Интуитивно это почти conditional Wasserstein: student должен не просто выдавать правильный набор переходов, а выдавать правильные переходы **из правильных областей** пространства.

Практически можно ввести метрику

\[
c\bigl((x,\Delta),(x',\Delta')\bigr)
=
\gamma\|x-x'\|^2+\|\Delta-\Delta'\|^2,
\]

или просто склеить признаки

\[
z = [\sqrt{\gamma}\,x,\ \Delta].
\]

### 4.4. Рекомендуемый состав лосса

Хороший стартовый вариант:

\[
\mathcal L
=
\lambda_{\text{pair}}
\|\Delta_S-\Delta_T\|^2
+
\lambda_{\Delta}
W(\{\Delta_S\},\{\Delta_T\})
+
\lambda_{\text{joint}}
W(\{(\tilde x_t,\Delta_S)\},\{(\tilde x_t,\Delta_T)\}).
\]

Если нужен только один Wasserstein-like член, самый содержательный кандидат:

\[
\boxed{
\mathcal L_W^{\text{joint}}
=
W\bigl(
\mathrm{Law}(\tilde x_t,\Delta_S),
\mathrm{Law}(\tilde x_t,\Delta_T)
\bigr)
}
\]

---

## 5. Как аппроксимировать Wasserstein

### 5.1. Sliced Wasserstein — лучший первый baseline

Для батчей \(z_S, z_T\) берём случайные направления \(u_k\), проектируем в 1D и считаем точный 1D Wasserstein сортировкой:

\[
SW_2^2(P,Q)
\approx
\frac1K\sum_{k=1}^K
\frac1B\sum_i
\left(
\operatorname{sort}\langle u_k,z_S\rangle_i
-
\operatorname{sort}\langle u_k,z_T\rangle_i
\right)^2.
\]

Плюсы:

- дешёвый;
- легко дифференцируется;
- не требует \(B^2\) cost matrix;
- годится для больших латентов.

Минусы:

- видит распределение только через проекции;
- может потребовать много направлений или learned projections.

### 5.2. Sinkhorn divergence — ближе к OT

Для \(z_S,z_T\) можно считать entropic OT и дебайсить:

\[
S_\varepsilon(P,Q)
=
OT_\varepsilon(P,Q)
-\frac12 OT_\varepsilon(P,P)
-\frac12 OT_\varepsilon(Q,Q).
\]

Плюсы:

- ближе к обычному Wasserstein;
- дифференцируемый геометрический divergence.

Минусы:

- \(O(B^2)\) память/время;
- выбор \(\varepsilon\) влияет на поведение;
- на старте, скорее всего, менее удобен, чем SWD.

---

## 6. Важное правило для батча

Для OT / SWD внутри батча лучше **не смешивать разные \(t,h\)**:

```python
t = one_scalar_for_whole_batch
h = one_scalar_for_whole_batch
```

Иначе транспортер сможет матчить student-переход одного сегмента с teacher-переходом другого сегмента.

Если разные \(t,h\) всё-таки нужны внутри одного батча, их надо добавлять в joint representation:

\[
z=[\alpha t,\beta h,\sqrt{\gamma}\,x,\Delta],
\]

но это уже более грязная постановка.

---

## 7. Если путь нелинейный или с timestep shift

Пусть путь имеет общий вид

\[
x_t=\alpha(t)x_0+\sigma(t)\epsilon.
\]

Если есть timestep shift, как в flow-matching scheduler’ах Diffusers, то часто геометрически путь задаётся не сырым \(t\), а некоторой эффективной координатой

\[
s=s(t).
\]

Для shifted linear path:

\[
x_t=(1-s(t))x_0+s(t)\epsilon.
\]

Тогда:

- ширину трубки нельзя привязывать к голому \(t\);
- размер локального сегмента тоже лучше измерять в эффективной path-coordinate \(s\), если именно она определяет реальное положение на пути.

### 7.1. Варианты ширины трубки

#### A. Доля текущего noise scale

\[
\delta_{\text{tube}}(t)=\rho\,\sigma(t).
\]

Для shifted linear path:

\[
\delta_{\text{tube}}(t)=\rho\,s(t).
\]

Смысл: слегка расширить текущее сечение относительно его естественного масштаба.

#### B. Доля длины shortcut-прыжка

\[
\delta_{\text{jump}}(t,h)
=
\rho\,
\sqrt{
(\alpha(t+2h)-\alpha(t))^2
+
(\sigma(t+2h)-\sigma(t))^2
}.
\]

Для shifted linear path:

\[
\delta_{\text{jump}}(t,h)
\propto
|s(t+2h)-s(t)|.
\]

Смысл: ширина трубки растёт с агрессивностью того перехода, который student должен схлопнуть в один шаг.

#### C. Комбинация

\[
\delta(t,h)=
\rho_1\,\sigma(t)
+
\rho_2\,
\sqrt{
(\Delta\alpha)^2+(\Delta\sigma)^2
}.
\]

### 7.2. Что попробовать первым

Для задачи shortcut-distillation наиболее содержательный baseline:

\[
\boxed{
\delta(t,h)=\rho\,|s(t+2h)-s(t)|
}
\]

или его общий вариант через \((\alpha,\sigma)\).

Он напрямую связан с тем, насколько длинный переход student пытается заменить одним шагом.

---

## 8. Возможные схемы обучения

### 8.1. Базовая

1. Семплируем \(t,h\).
2. Строим \(x_t\).
3. Добавляем маленький noise до teacher solve:
   \[
   \tilde x_t=x_t+\delta(t,h)\eta.
   \]
4. Teacher делает 2 шага по \(h\), student — 1 шаг по \(2h\).
5. Считаем:
   - paired loss по \(\Delta\);
   - optional SWD/Sinkhorn по \(\Delta\);
   - optional joint SWD/Sinkhorn по \((\tilde x_t,\Delta)\).

### 8.2. Mixture с чистой траекторией

Чтобы не потерять точность на центральном path:

\[
\tilde x_t=
\begin{cases}
x_t,& \text{с вероятностью }1-p,\\
x_t+\delta\eta,& \text{с вероятностью }p.
\end{cases}
\]

Это полезно, если teacher плохо ведёт себя далеко от training marginal.

### 8.3. Curriculum по ширине трубки

Можно начинать с малого \(\delta\) и увеличивать его по мере стабилизации student.

---

## 9. Что проверять в абляциях

### 9.1. По лоссу

- только paired;
- paired + SWD по \(\Delta\);
- paired + joint SWD по \((x,\Delta)\);
- paired + Sinkhorn divergence;
- без paired, только Wasserstein-like loss.

### 9.2. По ширине трубки

- \(\delta=0\);
- \(\delta=\rho\,\sigma(t)\);
- \(\delta=\rho\,|s(t+2h)-s(t)|\);
- комбинированный вариант.

### 9.3. По координате шага

- семплирование \(h\) в сыром \(t\);
- семплирование сегментов в эффективной path-coordinate \(s\).

### 9.4. По типу распределенческого лосса

- endpoint;
- displacement;
- joint transition measure.

### 9.5. По устойчивости few-step sampling

Смотреть не только качество одного shortcut-step, а:

- accumulation error после нескольких длинных шагов;
- FID / perceptual quality при малом NFE;
- отклонение траектории student от teacher;
- качество при небольшом off-path perturbation на промежуточных слоях.

---

## 10. Наиболее чистая итоговая формулировка

Мы хотим не просто обучить student воспроизводить teacher map на teacher marginal,

\[
F_S \approx F_T\quad \text{на }p_t,
\]

а обучить его локально совпадать с teacher в небольшой окрестности траектории,

\[
F_S \approx F_T\quad \text{на }
p_t * \mathcal N(0,\delta(t,h)^2I).
\]

Распределенческий член лосса сравнивает не только отдельные target’ы, а **закон локальных переходов** student и teacher:

\[
\boxed{
W\Bigl(
\mathrm{Law}(\tilde x_t,\Delta_S),
\mathrm{Law}(\tilde x_t,\Delta_T)
\Bigr)
}
\]

Это даёт способ одновременно:

- схлопывать несколько teacher-step’ов в один student-step;
- контролировать траекторию;
- повышать устойчивость student к собственному off-path drift;
- использовать Wasserstein-like geometry без явного вычисления плотностей.

---

## 11. Минимальный рабочий рецепт

Если нужен один первый эксперимент без лишней философии:

```python
# one t, h for the whole batch
x0 = encode(sample(images))
x1 = randn_like(x0)

s = shift(t)  # if shifted path is used
xt = (1 - s) * x0 + s * x1

delta = rho * abs(shift(t + 2*h) - shift(t))
xt_tilde = xt + delta * randn_like(xt)

xT1 = solve_step(teacher, xt_tilde, t, h)
xT2 = solve_step(teacher, xT1, t + h, h)

xS2 = solve_step(student, xt_tilde, t, 2*h)

dT = xT2 - xt_tilde
dS = xS2 - xt_tilde

loss = mse(dS, dT) + lambda_w * sliced_wasserstein(
    concat(sqrt(gamma) * xt_tilde, dS),
    concat(sqrt(gamma) * xt_tilde, dT),
)
```

---

## 12. Опорные источники

- Lipman et al., **Flow Matching for Generative Modeling** — FM как обучение CNF через fixed conditional probability paths.
- Frans et al., **One Step Diffusion via Shortcut Models** — shortcut-consistency между длинным и несколькими короткими шагами.
- Albergo et al., **Stochastic Interpolants** — единая рамка для deterministic и stochastic flows; полезна, чтобы аккуратно отличать шум на входе от изменения самой динамики.
- Boffi et al., **Flow Map Matching** — обучение двухвременной карты и связь flow-map losses с Wasserstein-контролем pushforward-распределений.
- Esser et al., **Scaling Rectified Flow Transformers for High-Resolution Image Synthesis** + `diffusers.FlowMatchEulerDiscreteScheduler` — практическая мотивация timestep shifting в flow-моделях.
- Cuturi / Feydy et al. / Wu et al. — Sinkhorn и sliced Wasserstein как практические аппроксимации Wasserstein-distance.
