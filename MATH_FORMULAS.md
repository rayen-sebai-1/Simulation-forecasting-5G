# Mathematical Formulas and Methods - 5G Enrichment

This document summarizes the core equations used by `enrich_5g.py`.

## 1) Daily Load Component

For minute index `t`:

```text
daily_curve(t) = A * sin(2*pi*t/1440 - pi/2 + phi)
```

- `A`: amplitude
- `phi`: per-instance phase shift
- 1440: minutes in one day

## 2) Hourly Seasonality Prior from Source `Time`

For each slice type, raw row counts per hour `h in [0,23]` are computed.

```text
count_h = number of rows at hour h
baseline_h = count_h / mean(count_h)
weight_h = clip(1 + 1.8*(baseline_h - 1), 0.70, 1.35)
```

Minute-level multiplier:

```text
hour_index(t) = floor(t/60) mod 24
hourly_factor(t) = weight_{hour_index(t)}
```

## 3) Burst Process

At each minute `t`:

```text
if U(0,1) < p: current += U(0.5*S, S)
signal_t = current
current = current * d
```

- `p`: burst probability
- `S`: burst scale
- `d`: decay factor

## 4) Noise Model

```text
epsilon_t ~ N(0, sigma^2)
```

Gaussian noise is added independently to each signal.

## 5) Synthetic Signal Chain

### Active users

```text
active_users(t) = user_base*hourly_factor(t)
                + daily_curve_user(t)
                + burst_user(t)
                + noise_user(t)
```

### Bandwidth utilization

```text
user_norm(t) = (users(t)-min(users)) / (max(users)-min(users)+eps)
bw(t) = bw_base + 20*user_norm(t) + 14*(hourly_factor(t)-1)
      + burst_bw(t) + noise_bw(t)
```

### CPU utilization

```text
bw_norm(t) = (bw(t)-min(bw)) / (max(bw)-min(bw)+eps)
cpu(t) = cpu_base + 18*bw_norm(t) + 10*(hourly_factor(t)-1)
       + burst_cpu(t) + noise_cpu(t)
```

### Memory utilization

```text
mem(t) = mem_base + 8*(hourly_factor(t)-1)
       + daily_curve_mem(t) + noise_mem(t)
```

### Queue length

```text
cpu_excess(t) = max(cpu(t)-75, 0)
queue(t) = 0.8*cpu_excess(t) + burst_queue(t) + noise_queue(t)
```

## 6) Congestion Label

```text
congestion_flag(t) = 1 if
    cpu(t) > 85 OR bw(t) > 90 OR queue(t) > 20
else 0
```

## 7) Clipping and Rounding

Signals are clipped to realistic ranges and exported with practical precision.
