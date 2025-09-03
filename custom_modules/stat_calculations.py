 
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, chi2_contingency, f_oneway
import scipy.stats as stats

def t_test_difference(df, feature, group_column, group_value_1, group_value_2):
    """
    Performs an independent t-test to compare the means of a specified feature between two groups.
    
    Parameters:
    ----------
    df : pandas.DataFrame
        The DataFrame containing the data.
    feature : str
        The name of the column (feature) for which the t-test is conducted.
    group_column : str
        The column name containing the group labels.
    group_value_1 : str or numeric
        The value in the `group_column` that represents the first group for comparison.
    group_value_2 : str or numeric
        The value in the `group_column` that represents the second group for comparison.

    Returns:
    -------
    None
        Prints the t-statistic, p-value, difference in means, and the 95% confidence interval
        for the difference in means between the two groups.
    
    Notes:
    -----
    The function performs an independent two-sample t-test assuming unequal variances. 
    It also calculates the 95% confidence interval for the difference in means.
    """
    group_1 = df[df[group_column] == group_value_1][feature]
    group_2 = df[df[group_column] == group_value_2][feature]

    t_stat, p_value = stats.ttest_ind(group_1, group_2, nan_policy='omit')

    mean_group_1 = group_1.mean()
    mean_group_2 = group_2.mean()

    std_group_1 = group_1.std(ddof=1)
    std_group_2 = group_2.std(ddof=1)

    n_group_1 = len(group_1)
    n_group_2 = len(group_2)

    se_diff = np.sqrt((std_group_1**2 / n_group_1) + (std_group_2**2 / n_group_2))

    z = 1.96
    lower_bound = (mean_group_1 - mean_group_2) - z * se_diff
    upper_bound = (mean_group_1 - mean_group_2) + z * se_diff

    difference_in_means = mean_group_1 - mean_group_2

    print(f"T-statistic: {t_stat:.3f}")
    print(f"P-value: {p_value:.3f}")
    print(f"Difference in means: {difference_in_means:.3f}")
    print(f"95% Confidence Interval for the difference in means: ({lower_bound:.3f}, {upper_bound:.3f})")


def custom_correlation_with_pvalues(df, feature_types):
    """
    Computes pairwise correlation coefficients and their corresponding p-values between all columns in a given DataFrame.
    The method used for calculating correlation depends on the data types of the two variables being compared.

    Args:
    df (pd.DataFrame): A DataFrame containing the data for which the correlations are calculated. The columns in this DataFrame 
                       should correspond to variables that are categorized by type (continuous, binary, categorical, ordinal).
    feature_types (dict): A dictionary where keys are column names and values are the data types of those columns. 
                           The types should be one of: "continuous", "binary", "categorical", "ordinal".

    Returns:
    tuple: A tuple containing two DataFrames:
           - corr_matrix (pd.DataFrame): A matrix of correlation coefficients for each pair of variables.
           - pval_matrix (pd.DataFrame): A matrix of p-values corresponding to the correlation coefficients.
    
    Correlation methods used:
    - Pearson correlation: Used for continuous vs continuous variables and binary vs continuous variables.
    - Cramér's V (chi-square test): Used for binary vs binary or categorical vs categorical variables.
    - Eta-squared (ANOVA): Used for categorical vs continuous variables, calculated as the proportion of variance explained.
    - Spearman rank correlation: Used for ordinal vs ordinal or ordinal vs. continuous variables.

    Notes:
    - Missing values are dropped pairwise for each correlation calculation.
    - Categorical variables are converted to numeric codes for the correlation calculation.
    - The function returns NaN for pairs of variables that don't have enough data or if no appropriate correlation method exists.
    """
    corr_matrix = pd.DataFrame(np.zeros((df.shape[1], df.shape[1])), columns=df.columns, index=df.columns)
    pval_matrix = pd.DataFrame(np.zeros((df.shape[1], df.shape[1])), columns=df.columns, index=df.columns)
    
    df_encoded = df.copy()

    for col, col_type in feature_types.items():
        if col in df_encoded.columns:
            if col_type == "binary":
                unique_vals = df_encoded[col].dropna().unique()
                if len(unique_vals) == 2:
                    mapping = {unique_vals.min(): 0, unique_vals.max(): 1}
                    df_encoded[col] = df_encoded[col].map(mapping)
            elif col_type == "categorical":
                df_encoded[col] = df_encoded[col].astype("category").cat.codes

    for col1 in df_encoded.columns:
        for col2 in df_encoded.columns:
            if col1 == col2:
                corr = np.nan
                p_value = np.nan
            else:
                type1 = feature_types[col1]
                type2 = feature_types[col2]

                if type1 == "continuous" and type2 == "continuous":
                    valid_data = df_encoded[[col1, col2]].dropna()
                    if len(valid_data) < 2:
                        corr, p_value = np.nan, np.nan
                    else:
                        corr, p_value = pearsonr(valid_data[col1], valid_data[col2])

                elif (type1 in ["binary", "categorical"]) and (type2 in ["binary", "categorical"]):
                    contingency_table = pd.crosstab(df_encoded[col1], df_encoded[col2])
                    chi2, p_value, _, _ = chi2_contingency(contingency_table)
                    n = contingency_table.sum().sum()
                    min_dim = min(contingency_table.shape) - 1
                    if min_dim > 0:
                        corr = np.sqrt(chi2 / (n * min_dim))
                    else:
                        corr = np.nan

                elif (type1 == "binary" and type2 == "continuous") or (type1 == "continuous" and type2 == "binary"):
                    binary_col, cont_col = (col1, col2) if type1 == "binary" else (col2, col1)
                    valid_data = df_encoded[[binary_col, cont_col]].dropna()
                    if len(valid_data) < 2:
                        corr, p_value = np.nan, np.nan
                    else:
                        corr, p_value = pearsonr(valid_data[binary_col], valid_data[cont_col])

                elif (type1 == "categorical" and type2 == "continuous") or (type1 == "continuous" and type2 == "categorical"):
                    cat_col, cont_col = (col1, col2) if type1 == "categorical" else (col2, col1)
                    
                    valid_data = df_encoded[[cat_col, cont_col]].dropna()
                    
                    groups = [valid_data[cont_col][valid_data[cat_col] == cat_val] for cat_val in valid_data[cat_col].unique()]
                    
                    groups = [g for g in groups if len(g) > 0]
                    
                    if len(groups) < 2 or valid_data[cont_col].var() == 0:
                        corr, p_value = np.nan, np.nan
                    else:
                        f_stat, p_value = f_oneway(*groups)
                        ss_between = sum(len(g) * (g.mean() - valid_data[cont_col].mean())**2 for g in groups)
                        ss_total = sum((valid_data[cont_col] - valid_data[cont_col].mean())**2)
                        corr = ss_between / ss_total if ss_total > 0 else np.nan
                elif (type1 == "ordinal" or type2 == "ordinal") or (type1 == "ordinal" and type2 == "continuous") or (type1 == "continuous" and type2 == "ordinal"):
                    valid_data = df_encoded[[col1, col2]].dropna()
                    if len(valid_data) < 2:
                        corr, p_value = np.nan, np.nan
                    else:
                        corr, p_value = spearmanr(valid_data[col1], valid_data[col2])

            corr_matrix.loc[col1, col2] = corr
            pval_matrix.loc[col1, col2] = p_value

    return corr_matrix, pval_matrix 