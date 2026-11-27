"""
Plotting functions common to many analyses
@peterdoohan
"""

# %% Imports
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate

from pingouin import mixed_anova, multicomp, ttest

# %% Global Variables


# %% Functions


def plot_group_by_stim(df, y, ax=None, stim_color="#0077FF", print_stats=False, allow_neg=False, legend=True):
    """ """
    # set up fig
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(2, 3))
    conditions = ["control", "opto"]
    x_pos = {cond: i for i, cond in enumerate(conditions)}
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks([x_pos[c] for c in conditions])
    ax.set_xticklabels(conditions)
    ax.set_xlim(-0.4, len(conditions) - 0.6)
    ax.set_ylim(df[y].min() * 0.8, df[y].max() * 1.1)
    condition2color = {"control": "black", "opto": stim_color}

    # plot subject-level paired points
    for cond in conditions:
        cond_df = df[df["condition"] == cond]
        cond_df = cond_df.set_index(["subject_ID", "stim_trial"])[y].unstack()
        x_off = x_pos[cond] - 0.30
        x_on = x_pos[cond] + 0.30
        for subj, row in cond_df.iterrows():
            y_off = row[False]
            y_on = row[True]
            ax.plot([x_off, x_on], [y_off, y_on], "-", color="lightgrey", lw=1.5, alpha=0.8)

    # plot cross subject mean ± SEM
    sns.pointplot(
        data=df,
        x="condition",
        order=conditions,
        y=y,
        hue="stim_trial",
        dodge=0.3,
        linestyle="none",
        errorbar="se",
        palette=[condition2color[c] for c in conditions],
        ax=ax,
    )
    if legend:
        sns.move_legend(
            ax,
            "lower center",
            ncol=2,
            title="light on",
            frameon=True,
            fontsize="x-small",
        )
    else:
        ax.get_legend().remove()
    ax.set_xlabel("group")
    ax.set_ylabel(y)
    if not allow_neg:
        ax.set_ylim(bottom=0)
    else:
        ax.set_ylim(df[y].min() * 1.1, df[y].max() * 1.1)

    if print_stats:
        stats_df = mixed_anova(
            dv=y,
            within="stim_trial",
            between="condition",
            subject="subject_ID",
            data=df,
        )
        # extract and display relevant stats
        cond = stats_df.loc[stats_df["Source"] == "condition"].iloc[0]
        stim = stats_df.loc[stats_df["Source"] == "stim_trial"].iloc[0]
        inter = stats_df.loc[stats_df["Source"] == "Interaction"].iloc[0]
        textstr = (
            f"Group: p={cond['p-unc']:.3f}\n" f"Stim  : p={stim['p-unc']:.3f}\n" f"Int     : p={inter['p-unc']:.3f}\n"
        )
        ax.text(
            0.05,
            0.80,
            textstr,
            transform=ax.transAxes,
            fontsize=8,
        )
        print(f"Mixed ANOVA: {y}")
        print(tabulate(stats_df, headers="keys", tablefmt="psql", showindex=False))
        if inter["p-unc"] < 0.05:
            print_simple_effects(df, y)


def print_simple_effects(df, y):
    """
    Post-hoc simple effects for a group x stim interaction: light on vs off within each group (paired t-tests) and
    opto vs control on light-off and light-on trials (Welch t-tests), Holm-corrected across the four tests.
    diff is light on - off or opto - control, and CI95% is the 95% CI of that difference.
    """
    piv = df.pivot_table(index=["condition", "subject_ID"], columns="stim_trial", values=y)
    rows = []
    for cond in ["control", "opto"]:
        _piv = piv.loc[cond].dropna()
        on, off = _piv[True], _piv[False]
        test = ttest(on, off, paired=True).iloc[0]
        rows.append({"comparison": f"{cond}: light on vs off", "diff": (on - off).mean(), **test})
    for stim_trial, light in [(False, "light off"), (True, "light on")]:
        opto, control = piv.loc["opto"][stim_trial].dropna(), piv.loc["control"][stim_trial].dropna()
        test = ttest(opto, control, correction=True).iloc[0]
        rows.append({"comparison": f"{light}: opto vs control", "diff": opto.mean() - control.mean(), **test})
    res_df = pd.DataFrame(rows)
    res_df["p-holm"] = multicomp(res_df["p-val"].to_numpy(), method="holm")[1]
    res_df = res_df[["comparison", "diff", "CI95%", "T", "dof", "p-val", "p-holm", "cohen-d", "BF10"]]
    print(f"Post-hoc simple effects: {y} (Holm-corrected across 4 tests)")
    print(tabulate(res_df, headers="keys", tablefmt="psql", showindex=False, floatfmt=".3g"))
