import numpy as np

results = {
    'Eng_Eth': dict(r1=0.3429, r2=0.1885, rl=0.3025, ratio=0.9093, ref_mean=24.5, ref_med=24.0),
    'Eng_Gha': dict(r1=0.3827, r2=0.1591, rl=0.2536, ratio=1.1710, ref_mean=76.5, ref_med=71.0),
    'Eng_Ken': dict(r1=0.3048, r2=0.0850, rl=0.1785, ratio=1.1693, ref_mean=76.3, ref_med=62.0),
    'Eng_Uga': dict(r1=0.3004, r2=0.0954, rl=0.1714, ratio=1.2942, ref_mean=99.0, ref_med=75.0),
}
baseline = dict(Eng_Eth=0.3051, Eng_Gha=0.2686, Eng_Ken=0.1889, Eng_Uga=0.1892)

print("=" * 60)
print("REGIME GAIN: English-only + decoding  vs  EXP-1b all-language")
print("=" * 60)
for s, r in results.items():
    d = r['r1'] - baseline[s]
    pct = d / baseline[s] * 100
    bar = "+" * int(pct / 5)
    print(f"  {s:12s}: {baseline[s]:.4f} -> {r['r1']:.4f}  delta={d:+.4f}  ({pct:+.1f}%)  {bar}")

print()
print("=" * 60)
print("PRECISION / RECALL DECOMPOSITION")
print("  P = F1*(1 + 1/ratio)/2    R = F1*(1 + ratio)/2")
print("=" * 60)
hdr = f"  {'sub':12s} {'F1':>6} {'P':>6} {'R':>6} {'P-R':>7} {'R2/R1':>6} {'RL/R1':>6} {'gen_w':>7} {'ref_w':>7}"
print(hdr)
print("  " + "-" * (len(hdr) - 2))
for s, r in results.items():
    f1 = r['r1']
    rt = r['ratio']
    P = f1 * (1 + 1/rt) / 2
    R = f1 * (1 + rt) / 2
    gw = rt * r['ref_mean']
    print(f"  {s:12s} {f1:.4f} {P:.4f} {R:.4f} {P-R:+.4f}  {r['r2']/r['r1']:.3f}  {r['rl']/r['r1']:.3f} {gw:7.1f} {r['ref_mean']:7.1f}")

print()
print("=" * 60)
print("OVER-GENERATION DIAGNOSIS")
print("=" * 60)
for s, r in results.items():
    gw  = r['ratio'] * r['ref_mean']
    ex  = gw - r['ref_mean']
    pct = ex / r['ref_mean'] * 100
    flag = "** OVER" if r['ratio'] > 1.05 else ("ok" if r['ratio'] > 0.90 else "undergen")
    print(f"  {s:12s}: gen={gw:.1f}w  ref={r['ref_mean']}w  excess={ex:+.1f}w ({pct:+.1f}%)  {flag}")

print()
print("=" * 60)
print("PARAMETER TUNING: what to change to get gen/ref -> 1.0")
print("  target_min_new_tokens = ref_median * 1.33 * 0.85")
print("=" * 60)
current_params = {
    'Eng_Eth': dict(lp=1.0, mn=0,  es=True),
    'Eng_Gha': dict(lp=1.5, mn=75, es=False),
    'Eng_Ken': dict(lp=1.5, mn=65, es=False),
    'Eng_Uga': dict(lp=1.8, mn=80, es=False),
}
for s, r in results.items():
    f1 = r['r1']
    rt = r['ratio']
    # recall estimate (stays roughly constant when we reduce output)
    R_est = f1 * (1 + rt) / 2
    # at gen/ref=1.0, P~=R~=R_est -> F1_opt ~ R_est
    F1_opt = R_est
    gain = F1_opt - f1

    # target tokens: 85% of ref_median (leaves small margin)
    target_tok = int(r['ref_med'] * 1.33 * 0.85)
    # recommended length_penalty reduction
    if rt > 1.2:
        rec_lp = 1.3
    elif rt > 1.1:
        rec_lp = 1.2
    else:
        rec_lp = current_params[s]['lp']

    cp = current_params[s]
    print(f"  {s:12s}: ratio={rt:.3f}  F1_now={f1:.4f}  F1_opt~{F1_opt:.4f}  gain~{gain:+.4f}")
    print(f"    current: length_penalty={cp['lp']}  min_new_tokens={cp['mn']}  early_stopping={cp['es']}")
    print(f"    suggest: length_penalty={rec_lp}  min_new_tokens={target_tok}  early_stopping=False")
    print()

print("=" * 60)
print("NGRAM QUALITY AUDIT  (R2/R1: bigram match rate per unigram match)")
print("  >0.50 = model copies reference phrases closely")
print("  <0.30 = model paraphrases heavily (semantically ok but low ROUGE)")
print("=" * 60)
for s, r in results.items():
    q = r['r2'] / r['r1']
    note = "good phrase match" if q > 0.45 else ("moderate" if q > 0.30 else "heavy paraphrase -- consider RAG")
    print(f"  {s:12s}: R2/R1={q:.3f}  {note}")
