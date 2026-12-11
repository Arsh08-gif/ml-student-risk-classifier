from stacking import *


def make_stream(n_rows, base_size=40, batch_size=25, seed=0):
    """Shuffle students, then split into a starting 'base' set and a list of batches that arrive over time."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_rows)
    base = order[:base_size]
    rest = order[base_size:]
    batches = [rest[i:i + batch_size] for i in range(0, len(rest), batch_size)]
    return base, batches


def simulate(df, y, base, batches, fit_fn):
    """Stream batches in order. Static model: trained once on base. Online model: retrained on everything seen so far.
    Each batch is predicted BEFORE its labels are added to the seen data."""
    pre_static = FoldPreprocessor().fit(df.iloc[base])
    static_model = fit_fn(pre_static.transform(df.iloc[base]), y[base])

    seen = list(base)
    static_probs, online_probs, truth = [], [], []
    for batch in batches:
        pre_online = FoldPreprocessor().fit(df.iloc[seen])
        online_model = fit_fn(pre_online.transform(df.iloc[seen]), y[seen])

        static_probs += list(static_model.predict_proba(pre_static.transform(df.iloc[batch]))[:, 1])
        online_probs += list(online_model.predict_proba(pre_online.transform(df.iloc[batch]))[:, 1])
        truth += list(y[batch])

        seen += list(batch)
    return np.array(static_probs), np.array(online_probs), np.array(truth)


def stream_scores(probs, truth):
    """F1 (cutoff 0.5) and ROC-AUC over every prediction made during the stream."""
    preds = (probs >= 0.5).astype(int)
    return f1_score(truth, preds, zero_division=0), roc_auc_score(truth, probs)

def simulate_weighted_majority(df, y, base, batches, experts, beta=0.8):
    """Online weighted majority: each expert starts with weight 1; after each student's true answer
    is revealed, every expert's weight is multiplied by beta ** (how wrong it was)."""
    weights = np.ones(len(experts))
    seen = list(base)
    wm_probs, avg_probs, truth = [], [], []
    for batch in batches:
        pre = FoldPreprocessor().fit(df.iloc[seen])
        X_seen = pre.transform(df.iloc[seen])
        models = [fit_fn(X_seen, y[seen]) for fit_fn in experts.values()]
        X_batch = pre.transform(df.iloc[batch])
        expert_probs = np.array([m.predict_proba(X_batch)[:, 1] for m in models])

        for i, student in enumerate(batch):
            p = expert_probs[:, i]
            wm_probs.append((weights * p).sum() / weights.sum())
            avg_probs.append(p.mean())
            truth.append(y[student])
            loss = np.abs(p - y[student])
            weights = weights * beta ** loss

        seen += list(batch)
    final_weights = dict(zip(experts, (weights / weights.sum()).round(2).tolist()))
    return np.array(wm_probs), np.array(avg_probs), np.array(truth), final_weights

def cumulative_auc(probs, truth, batch_sizes):
    """AUC over all predictions made up to the end of each batch, to show how performance develops over time."""
    ends = np.cumsum(batch_sizes)
    out = []
    for end in ends:
        if len(set(truth[:end])) < 2:
            out.append(np.nan)
        else:
            out.append(roc_auc_score(truth[:end], probs[:end]))
    return np.array(out)

def plot_over_time(curves, x, path):
    """Line chart of mean cumulative AUC over the stream, one line per model, saved as a PNG for the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Static stacking": "#f47230", "Online stacking": "#257de0"}
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for name, c in curves.items():
        mean = np.nanmean(c, axis=0)
        ax.plot(x, mean, color=colors[name], linewidth=2, marker="o", markersize=4)
        ax.annotate(name, (x[-1], mean[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color="#333333", fontsize=9)
    ax.set_xlabel("Students predicted so far")
    ax.set_ylabel("ROC-AUC (cumulative, mean of 10 runs)")
    ax.set_title("Online updating vs a model trained once on 40 students", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.set_xlim(x[0] - 10, x[-1] + 85)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    df = load_full_data()
    y = (df["G3"] < 10).astype(int).values
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)

    rows, static_curves, online_curves = [], [], []
    for seed in range(10):
        base, batches = make_stream(len(df), seed=seed)
        sizes = [len(b) for b in batches]
        static_p, online_p, truth = simulate(df, y, base, batches, train_stack)
        wm_p, avg_p, _, final_w = simulate_weighted_majority(df, y, base, batches, BASE_MODELS)
        row = {"seed": seed}
        for name, p in [("static", static_p), ("online", online_p), ("wm", wm_p), ("avg", avg_p)]:
            row[f"{name}_F1"], row[f"{name}_AUC"] = stream_scores(p, truth)
        row.update({f"w_{k}": v for k, v in final_w.items()})
        rows.append(row)
        static_curves.append(cumulative_auc(static_p, truth, sizes))
        online_curves.append(cumulative_auc(online_p, truth, sizes))
        print(f"seed {seed}: static AUC {row['static_AUC']:.3f}  online AUC {row['online_AUC']:.3f}", flush=True)

    results = pd.DataFrame(rows).round(3)
    results.to_csv(out_dir / "online_learning.csv", index=False)

    print("\nMean over 10 runs:")
    print(results.drop(columns="seed").mean().round(3).to_string())
    for a, b in [("online", "static"), ("wm", "avg")]:
        print(f"{a} beat {b}:  AUC {(results[a + '_AUC'] > results[b + '_AUC']).sum()}/10   "
              f"F1 {(results[a + '_F1'] > results[b + '_F1']).sum()}/10")

    x = np.cumsum(sizes)
    plot_over_time({"Static stacking": np.array(static_curves), "Online stacking": np.array(online_curves)},
                   x, out_dir / "online_vs_static.png")
    print("Saved results/online_learning.csv and results/online_vs_static.png")