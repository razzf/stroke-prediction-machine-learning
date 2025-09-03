import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

def box_hist_plot(df, feature_name, ylim_min, ylim_max, xticks=None):
    """
    Creates a box plot and a histogram side by side for a specified feature in the DataFrame.

    Parameters:
    ----------
    df : pandas.DataFrame
        The DataFrame containing the data.
    feature_name : str
        The name of the feature (column) in the DataFrame to plot.
    ylim_min : float
        The minimum value for the y-axis limits.
    ylim_max : float
        The maximum value for the y-axis limits.
    xticks : list or None, optional, default None
        A list of xticks for the histogram. If None, the default xticks will be used.

    Returns:
    -------
    None
        Displays the box plot and histogram side by side.

    Notes:
    -----
    - The box plot shows the distribution of the feature with its quartiles and potential outliers.
    - The histogram displays the distribution of the feature with kernel density estimation (KDE) overlaid.
    - Both plots share the same y-axis to facilitate comparison of the distribution.
    """
    f, (ax_box, ax_hist) = plt.subplots(
        1, 2, sharey=True, gridspec_kw={"width_ratios": (0.50, 0.25)}, figsize=(5, 5)
    )

    sns.boxplot(df[feature_name], ax=ax_box)
    sns.histplot(data=df, y=feature_name, ax=ax_hist, bins=20, kde=True)

    ax_box.set(xticks=[], xlabel="")
    ax_box.set_ylabel(feature_name, labelpad=10)
    ax_box.set_title(f"Box plot of $\\it{{{feature_name}}}$ (incl. histogram)", pad=35)
    plt.ylim(ylim_min, ylim_max)
    plt.ylim(ylim_min, ylim_max)
    if xticks is not None:
        ax_hist.set(xticks=xticks, xlabel="Respondents")
    else:
        ax_hist.set(xlabel="Respondents")
    sns.despine(ax=ax_box)
    sns.despine(ax=ax_hist, right=True, top=True)
    plt.tight_layout()
    plt.show()


def plot_features(df, feature_types, figsize=(8, 6), fixed_feature2=None):
    """
    Plots various types of feature comparisons based on their types (continuous, binary, categorical, ordinal).
    
    Parameters:
    ----------
    df : pandas.DataFrame
        The DataFrame containing the data.
    feature_types : dict
        A dictionary where keys are feature names and values are their corresponding types ("continuous", "binary", "categorical", "ordinal").
    figsize : tuple, optional, default (8, 6)
        The size of the plot.
    fixed_feature2 : str or None, optional, default None
        A specific feature to compare with all other features. If None, comparisons will be made between all pairs of features.

    Returns:
    -------
    None
        Displays the plots for each feature comparison.

    Notes:
    -----
    The function creates different types of plots depending on the types of features being compared. These include:
    - Scatter plot with regression for two continuous features
    - Stacked bar plot for two binary or categorical features
    - Violin plot for comparisons involving continuous and binary, ordinal, or categorical features.
    """
    plotted_pairs = set()
    feature2_list = [fixed_feature2] if fixed_feature2 else df.columns

    for feature1 in df.columns:
        for feature2 in feature2_list:
            if feature1 == feature2 or (pair := tuple(sorted([feature1, feature2]))) in plotted_pairs:
                continue
            plotted_pairs.add(pair)
            
            type1, type2 = feature_types[feature1], feature_types[feature2]
            fig, ax = plt.subplots(figsize=figsize)

            if type1 == "continuous" and type2 == "continuous":
                sns.scatterplot(data=df, x=feature1, y=feature2, ax=ax)
                sns.regplot(data=df, x=feature1, y=feature2, ax=ax, scatter=False, color="red", line_kws={'linewidth': 2})
                title = f"Scatter with Regression: {feature1} vs {feature2}"
            elif type1 == type2 == "binary":
                pd.crosstab(df[feature1], df[feature2]).apply(lambda x: x / x.sum(), axis=1).plot(
                    kind="bar", stacked=True, ax=ax, colormap="coolwarm", legend=False)
                title = f"Stacked Bar: {feature1} vs {feature2}"
            elif "continuous" in (type1, type2) and "binary" in (type1, type2):
                sns.violinplot(data=df, x=feature1 if type1 == "binary" else feature2, 
                               y=feature2 if type1 == "binary" else feature1, ax=ax)
                title = f"Violin: {feature1} vs {feature2}"
            elif "continuous" in (type1, type2) and "ordinal" in (type1, type2):
                sns.violinplot(data=df, x=feature1 if type1 != "continuous" else feature2, 
                               y=feature2 if type1 != "continuous" else feature1, ax=ax)
                title = f"Violin: {feature1} vs {feature2}"
            elif "categorical" in (type1, type2) and "continuous" in (type1, type2):
                sns.violinplot(data=df, x=feature1 if type1 == "categorical" else feature2, 
                               y=feature2 if type1 == "categorical" else feature1, ax=ax)
                title = f"Violin: {feature1} vs {feature2}"
            elif "categorical" in (type1, type2) or "ordinal" in (type1, type2):
                pd.crosstab(df[feature1], df[feature2]).apply(lambda x: x / x.sum(), axis=1).plot(
                    kind="bar", stacked=True, ax=ax, colormap="viridis")
                title = f"Stacked Bar: {feature1} vs {feature2}"

            ax.set_title(title, fontsize=10)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=10)

            if ax.get_legend():
                ax.get_legend().set_title(feature2)
                ax.get_legend().set_bbox_to_anchor((1.02, 0.5))
                ax.get_legend().set_frame_on(False)
                for text in ax.get_legend().get_texts():
                    text.set_fontsize(9)

            plt.tight_layout()
            plt.show()
