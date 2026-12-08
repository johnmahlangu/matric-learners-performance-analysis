# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
import os
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf 
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, spec_white
from scipy.stats import shapiro
import statsmodels.stats.outliers_influence as smoi
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
import matplotlib.pyplot as plt
import statsmodels.api as sm
import seaborn as sns
from scipy.stats import norm
import statsmodels.genmod.families.links as lnk
import statsmodels.genmod.families as fam
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import ranksums

import scikit_posthocs as sp
from scipy.stats import kruskal


#--------------------------------------------------------------------------------------------
##Split_Data_Python
#--------------------------------------------------------------------------------------------
df = pd.read_excel("//143.160.81.140/CTX_Redirected_Data$/38631679/Documents/matric-learners-performance-analysis/data/Cleaned_Matric_Data_Fully_Complete.xlsx")

# 2. Split 80% training dataset / 20% testing dataset with a fixed seed so everyone gets the same split
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    shuffle=True
)

# 3. Sanity checks
print(f"Full dataset: {df.shape}")
print(f"Train set:    {train_df.shape}  ({len(train_df)/len(df):.1%})")
print(f"Test set:     {test_df.shape}  ({len(test_df)/len(df):.1%})")

# 4. Save both files to share with the group
train_df.to_excel("train_set.xlsx", index=False)
test_df.to_excel("test_set.xlsx", index=False)


print("Saved train_set.xlsx and test_set.xlsx")


#--------------------------------------------------------------------------------------------
#Exploratory_Data_Analysis
#--------------------------------------------------------------------------------------------

train=pd.read_excel("//143.160.81.140/CTX_Redirected_Data$/38631679/Documents/matric-learners-performance-analysis/data/train_set.xlsx")
test = pd.read_excel("//143.160.81.140/CTX_Redirected_Data$/38631679/Documents/matric-learners-performance-analysis/data/test_set.xlsx")


numeric_cols = ['avg_mark', 'study_hours', 'income', 'attend',
                'commute', 'num_learners', 'sleep']

categorical_cols = ['school', 'mother_ed', 'father_ed', 'Area']

#2.Summary statistics
print(train[numeric_cols].describe())
print("\nMissing values:\n", train.isnull().sum())

#3.Distributions of each numeric variable
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

for i, col in enumerate(numeric_cols):
    sns.histplot(train[col], kde=True, ax=axes[i])
    axes[i].set_title(col)
plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=150)
plt.show()

#4.Correlation matrix (numeric variables only)
corr = train[numeric_cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix (training set)")
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png", dpi=150)
plt.show()
print("\nCorrelation with target (avg_mark):\n",
      corr['avg_mark'].sort_values(ascending=False))

# 5. Categorical breakdowns vs target
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, col in enumerate(categorical_cols[:3]):
    # school, mother_ed, father_ed
    sns.boxplot(data=train, x=col, y='avg_mark', ax=axes[i])
    axes[i].set_title(f"avg_mark by {col}")
    axes[i].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig("eda_categorical_boxplots.png", dpi=150)
plt.show()

sns.boxplot(data=train, x='Area', y='avg_mark')
plt.title("avg_mark by Area")
plt.savefig("eda_area_boxplot.png", dpi=150)
plt.show()

# Category counts (useful to flag small/imbalanced groups)
for col in categorical_cols:
    print(f"\n{col} value counts:\n", train[col].value_counts())

# 6. Multicollinearity check (VIF) among numeric predictors
X = train[['study_hours', 'income', 'attend', 'commute', 'num_learners', 'sleep']].copy()
X = X.dropna()
X_const = pd.DataFrame({'const': 1, **{c: X[c] for c in X.columns}})
vif_data = pd.DataFrame()
vif_data["variable"] = X_const.columns
vif_data["VIF"] = [variance_inflation_factor(X_const.values, i) for i in range(X_const.shape[1])]
print("\nVariance Inflation Factors:\n", vif_data)


# Skewness / kurtosis to describe distribution shapes
shape_table = pd.DataFrame({
    'skewness': train[numeric_cols].skew(),
    #Kurtosis measures the heaviness of the tails of a distribution rather than the peak of the data. 
    'kurtosis': train[numeric_cols].kurt()
}).round(2)
print("\nDistribution shape:\n", shape_table)

# Performance gaps by category (means, medians, spread)
edu_order = ['No-school', 'Basic education(NQF levels 1 to 4)',
             'TVET(NQF levels 2-6)', 'Higher education(NQF levels 1 to 5)']
for col in categorical_cols:
    print(f"\navg_mark by {col}:\n",
          train.groupby(col)['avg_mark'].agg(['count', 'mean', 'median', 'std']).round(1))

# Cleaner parent-education plots with short labels, in logical order
short = {'No-school': 'None',
         'Basic education(NQF levels 1 to 4)': 'Basic',
         'TVET(NQF levels 2-6)': 'TVET',
         'Higher education(NQF levels 1 to 5)': 'Higher'}

plot_df = train.copy()
plot_df['mother_ed'] = plot_df['mother_ed'].map(short)
plot_df['father_ed'] = plot_df['father_ed'].map(short)
order = ['None', 'Basic', 'TVET', 'Higher']

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
sns.violinplot(data=plot_df, x='mother_ed', y='avg_mark', order=order, ax=axes[0])
sns.violinplot(data=plot_df, x='father_ed', y='avg_mark', order=order, ax=axes[1])
sns.violinplot(data=plot_df, x='school', y='avg_mark', ax=axes[2])
sns.violinplot(data=plot_df, x='Area', y='avg_mark',
               order=['rural', 'urban', 'suburban'], ax=axes[3])
for ax, t in zip(axes, ['Mother education', 'Father education', 'School type', 'Area']):
    ax.set_title(f"avg_mark by {t}")
plt.tight_layout()
plt.savefig("eda_violins.png", dpi=150)
plt.show()

# Strongest relationships
pairs = (corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
             .stack().sort_values())
print("\nStrongest negative pairs:\n", pairs.head(4).round(2))
print("\nStrongest positive pairs:\n", pairs.tail(4).round(2))

# Do mother_ed and father_ed overlap?
# (Relevant to multicollinearity)
print("\nMother vs father education:\n",
      pd.crosstab(train['mother_ed'], train_df['father_ed']))

# Scatterplots to judge whether trends are logical.
predictors = ['study_hours', 'income', 'attend', 'commute', 'num_learners', 'sleep']
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.flatten(), predictors):
    sns.regplot(data=train, x=col, y='avg_mark', scatter_kws={'alpha': 0.5}, ax=ax)
    ax.set_title(f"avg_mark vs {col}")

plt.tight_layout()
plt.savefig("eda_scatterplots.png", dpi=150)
plt.show()

#--------------------------------------------------------------------------------------------
## Hypothesis Tests
#--------------------------------------------------------------------------------------------


"""
We used alpha = 0.05

1. Does mean avg_mark differ between school(private and public)?

Reason for testing this: Private schools generally have smaller classes and more resources, 
so we expect this may be reflected in average learner marks.

H0: mean avg_mark is the same for private and public
HA: mean avg_mark differs between private and public
"""
private_avg_mark = train.loc[train["school"] == "private", "avg_mark"]
public_avg_mark = train.loc[train["school"] == "public", "avg_mark"]

round(private_avg_mark.mean(), 4)
#Mean mark of private school students is 62.157

round(public_avg_mark.mean(), 4)
#Mean mark of private school students is 54.4609

p_norm_private_avg_mark = shapiro(private_avg_mark)
round(p_norm_private_avg_mark.statistic, 4)
#Test statistic: 0.9881
round(p_norm_private_avg_mark.pvalue, 4)
#p-value: 0.0077, therefore data is not normal


p_norm_public_avg_mark = shapiro(public_avg_mark)
round(p_norm_public_avg_mark.statistic, 4)
#Test statistic: 0.9915
round(p_norm_public_avg_mark.pvalue, 4)
#p-value: 0.0093, therefore data is not normal

#At least one group is not normal, so we use non-parametric test
ans = ranksums(private_avg_mark, public_avg_mark, alternative="two-sided")
round(ans.statistic, 4)
#Test statistic: 11.6391
round(ans.pvalue, 4)
#p-value: 0.0, reject HO - there is significant evidence that mean avg_mark differs between 
#private and public (private is higher).

################################################################################################################################
"""
2. Does mean avg_mark differ between Area(urban, suburban and rural)?

Reason for testing this: Urban learners may have more access to study resources (internet, libraries, tutors) 
than rural learners, which could affect average marks.

HO: mean avg_mark is the same for urban, suburban and rural
HA: at least 1 of the area's mean avg_mark differs from the others
"""
suburban_avg_mark = train.loc[train["Area"] == "suburban", "avg_mark"]
urban_avg_mark = train.loc[train["Area"] == "urban", "avg_mark"]
rural_avg_mark = train.loc[train["Area"] == "rural", "avg_mark"]

round(suburban_avg_mark.mean(), 4)
#Mean mark of students located in suburban areas: 59.9175

round(urban_avg_mark.mean(), 4)
#Mean mark of students located in urban areas: 58.3811

round(rural_avg_mark.mean(), 4)
#Mean mark of students located in rural areas: 55.0685

p_norm_suburban_avg_mark = shapiro(suburban_avg_mark)
round(p_norm_suburban_avg_mark.pvalue, 4)
#p-value: 0.0011, therefore data is not normal

p_norm_urban_avg_mark = shapiro(urban_avg_mark)

round(p_norm_urban_avg_mark.statistic, 4)
#Test statistic: 0.9939
round(p_norm_urban_avg_mark.pvalue, 4)
#p-value: 0.1885, therefore data is normal

p_norm_rural_avg_mark = shapiro(rural_avg_mark)
round(p_norm_rural_avg_mark.statistic, 4)
#Test statistic: 0.9968
round(p_norm_rural_avg_mark.pvalue, 4)
#p-value: 0.8789, therefore data is normal

#At least one group is not normal, so we use the non-parametric test


ans = kruskal(suburban_avg_mark, urban_avg_mark, rural_avg_mark)
round(ans.statistic, 4)
#Test statistic: 33.708
round(ans.pvalue, 4)
#p-value: 0.0, reject HO - there is significant evidence that avg_mark differs between the different areas(suburban, rural and urban) 

#Post hoc test


# Build a long-format dataframe
df = pd.DataFrame({
    "avg_mark": pd.concat([suburban_avg_mark, urban_avg_mark, rural_avg_mark], ignore_index=True),
    "Area": ["suburban"] * len(suburban_avg_mark)
          + ["urban"]    * len(urban_avg_mark)
          + ["rural"]    * len(rural_avg_mark)
})

dunn = sp.posthoc_dunn(df, val_col="avg_mark", group_col="Area", p_adjust="bonferroni")
print(dunn)
"""
output:
                 rural      suburban     urban
rural     1.000000e+00  6.341857e-08  0.000128
suburban  6.341857e-08  1.000000e+00  0.093787
urban     1.275804e-04  9.378693e-02  1.000000

interpretation: Rural vs suburban: p = 6.341857e-08.  Suburban students score significantly higher than rural students (means: 59.92 vs 55.07).
Rural vs urban: p = 0.000128. Urban students score significantly higher than rural students (means: 58.38 vs 55.07).
Suburban vs urban: 0.093787. There is no significant evidence that mean avg_mark differs between suburban and urban area (means: 59.92 vs 58.38).
"""
################################################################################################################################
"""
3. Does mean income differ between school(private and public)?

Reason for testing this: Private school fees are usually higher, so we expect households sending children to private schools to have higher 
income on average.

H0: mean income is the same for private and public
HA: mean income differs between private and public
"""
private_income = train.loc[train["school"] == "private", "income"]
public_income = train.loc[train["school"] == "public", "income"]

print(round(private_income.mean(), 4))
#Mean household income of students who attend private schools: 45739.9544

print(round(public_income.mean(), 4))
#Mean household income of students who attend public schools: 34005.0614

p_norm_private_income = shapiro(private_income)
round(p_norm_private_income.statistic)
#Test statistic: 1
round(p_norm_private_income.pvalue, 4)
#p-value: 0.4181, therefore data is normal

p_norm_public_income = shapiro(public_income)
round(p_norm_public_income.statistic, 4)
#Test statistic: 0.9962
round(p_norm_public_income.pvalue, 4)
#p-value: 0.3276, therefore data is normal

#Both data is normal - we use t-test

from scipy.stats import levene

ans = levene(private_income, public_income)
round(ans.statistic, 4)
#Test statistic: 0.6755
round(ans.pvalue, 4)
#p-value: 0.4114 - equal variances.

from scipy.stats import ttest_ind

ans = ttest_ind(private_income, public_income, equal_var=True, alternative="two-sided")

round(ans.statistic, 4)
#Test statistic: 12.8954
round(ans.pvalue, 4)
#p-value: 0.0, reject HO, there is significant evidence that mean income differs between private and public (private is higher).
################################################################################################################################
"""
4. Does mean study_hours differ between school = private and public?

Reason for testing this: Private schools and parents's whose learners attend private schools may place more emphasis on study time, so study hours
may differ by school type.

H0: mean study_hours is the same for private and public
HA: mean study_hours differs between private and public
"""
private_study_hours = train.loc[train["school"] == "private", "study_hours"]
public_study_hours = train.loc[train["school"] == "public", "study_hours"]

print(round(private_study_hours.mean(), 4))
#Mean study hours of learner's attending private schools: 17.7284

print(round(public_study_hours.mean(), 4))
#Mean study hours of learner's attending public schools: 16.5258

p_norm_private_study_hours = shapiro(private_study_hours)
round(p_norm_private_study_hours.statistic, 4)
#Test statistic: 0.9891
round(p_norm_private_study_hours.pvalue, 4)
#p-value: 0.0135, data is not normal

p_norm_public_study_hours = shapiro(public_study_hours)
round(p_norm_public_study_hours.statistic, 4)
#Test statistic: 0.9907
round(p_norm_public_study_hours.pvalue, 4)
#p-value: 0.0048, data is not normal

#Since at least one of the data is not normal, we use non-parametric test

ans = ranksums(private_study_hours, public_study_hours, alternative="two-sided")
round(ans.statistic, 4)
#Test statistic: 3.9911
round(ans.pvalue, 4)
#p-value: 0.0001, reject HO - there is significant evidence that mean study hours of learners differs between private and public schools(private is higher).
################################################################################################################################




#--------------------------------------------------------------------------------------------
#multiple linear regression model
#--------------------------------------------------------------------------------------------

mod=smf.ols(formula="avg_mark~study_hours+income+attend+commute+num_learners+sleep+C(school)+C(mother_ed)+C(father_ed)+C(Area)", data=train).fit()

print(mod.summary())

"Refine the model"

"Ho:beta_study_hours = beta_INCOME = ... = beta_Area = 0"
"Ha: not all beta_i  equal to zero"
"Decision: p=1.03e-207<0.05, reject Ho"
"not all beta are equal to zero"
#Since not all beta are equal to zero we need to check gor every single coefficients

#"Test for each coefficients"
"For study_hours"

"Ho:beta_study_hours=0"
"Ha: not Equal to zero"
"Decisions: p=0.000<0.05, reject Ho"
"meaning study_hours is a significant predictor"

"For INCOME"

"Ho:beta_INCOME=0"
"Ha: not Equal to zero"
"Decisions: p=0.057>0.05,do not reject Ho"
"meaning INCOME is not a significant predictor"

"For attend"

"Ho:beta_attend=0"
"Ha: not Equal to zero"
"Decisions: p=0.00<0.05, reject Ho"
"meaning attend is a significant predictor"

"For commute"

"Ho:beta_commute=0"
"Ha: not Equal to zero"
"Decisions: p=0.670>0.05,do not reject Ho"
"meaning commute is not a significant predictor"

"For num_learners"

"Ho:beta_num_learners=0"
"Ha: not Equal to zero"
"Decisions: p=0.000<0.05, reject Ho"
"meaning num_learners is a significant predictor"

"For sleep"

"Ho:beta_sleep=0"
"Ha: not Equal to zero"
"Decisions: p=0.000<0.05, reject Ho"
"meaning sleep is a significant predictor"

"For school"

"Ho:beta_school=0"
"Ha: not Equal to zero"
"Decisions: p=7.635e-04<0.05, reject Ho"
"meaning school is a significant predictor"

#
# i asked Ai help me understand how to check for significancy in a variable that has multiple coefficient 

print(anova_lm(mod, typ=2))

"For mother_ed"

"Ho:beta_mother_eds=0"
"Ha: not Equal to zero"
"Decisions: p=1.187e-09<0.05, reject Ho"
"meaning mother_ed is a significant predictor"

"For father_ed"

"Ho:beta_father_ed=0"
"Ha: not Equal to zero"
"Decisions: p=7.21e-13<0.05, reject Ho"
"meaning father_ed is a significant predictor"

"For Area"

"Ho:beta_Area=0"
"Ha: not Equal to zero"
"Decisions: p=0.8369>0.05, do not reject Ho"
"meaning Area is not a significant predictor"


"Final model"
Final_mod=smf.ols(formula="avg_mark~study_hours+attend+num_learners+sleep+C(school)+C(mother_ed)+C(father_ed)", data=train).fit()
print(Final_mod.summary())
print(anova_lm(Final_mod, mod))

"Ho: beta_income = beta_commute = beta_Area = 0"
"Ha: at least one of these is not equal to zero"
"Decision:p = 0.405 > 0.05, do not reject Ho"
"The three variables are not significant, so Final_mod (without them) is justified"

"Testing assumptions of normality and homoscedasticity"
#homoscedasticity

res=Final_mod.resid

anss=het_breuschpagan(res, Final_mod.model.exog)[1]
print(f"Breusch-Pagan test for homoskedasticity: p-value={anss}")
ans=spec_white(res, Final_mod.model.exog)[1]
print(f"White's Specification test for homoskedasticity: p-value={ans}")

"Ho:homoskedastic errors"
"Ha:heteroskedastic errors"
"Breusch-Pagan: p = 0.0697 > 0.05, do not reject H0"
"White:         p = 0.795 > 0.05, do not reject H0"
"we can conclude that theres no evidence of heteroscedasticity"


#Test for normality

ans=shapiro(res).pvalue
print(f"shapiro p value={ans}")

"Ho:Normal errors"
"Ha:Non−normal errors"
"Decision: p=3.805e-22<0.05, reject Ho"
"There error is not normal"

#QQ-PLOT (checking for normality)
sm.qqplot(res, line="s")
plt.xlabel("Theoretical Quantiles")
plt.ylabel("Sample Quantiles (Residuals)")
plt.title("Normal Q-Q plot of residuals (Final_mod)")
plt.show()

"Most points follow the reference line, but two points lie far below it, therefore the residuals are not normal"

#Histogram (checking for normality)
sns.displot(res, kind="kde", label="kernel density")
(mu_hat, sigma_hat) = norm.fit(res)
(x_min, x_max) = plt.xlim()
xgrid = np.linspace(x_min, x_max, 1000)
pdfx = norm.pdf(xgrid, mu_hat, sigma_hat)
plt.plot(xgrid, pdfx, 'orange', linewidth=3, label="Normal density")
plt.hist(res, density=True, edgecolor="black", alpha=0.5)
plt.xlabel("Residual")
plt.ylabel("Density")
plt.title("Histogram and density of residuals (Final_mod)")
plt.legend()
plt.show()
"the graph shows the kernel density is higher and narrower than the normal density and there outliers"
"therefore the residuals  are not normal"

"Checking for Multicollinearity"
print(train.corr())

noYdat=mod.model.exog
vif=[smoi.variance_inflation_factor(noYdat, i) for i in [1,2,3,4, 5,6,7,8,9,10,11,12,13,14,15]]
print("VIF:", vif)
"All VIFs lie between 1.01 and 6.8"
"Theres no Vif that exceeds 10 so theres no Multicollinearity problem"


#Finding influential values
sns.boxplot(x=res)
plt.xlabel("Residual")
plt.title("Boxplot of residuals (Final_mod)")
plt.show()
"The boxplot shows two residuals far below the whiskers (rows 510 and 548), confirming they are outliers."


n=int(Final_mod.nobs)
p=int(Final_mod.df_model)+1
infl=Final_mod.get_influence()
h=infl.hat_matrix_diag
rs=infl.resid_studentized_external
cooks = infl.cooks_distance[0] 


outliers = np.where(np.abs(rs) > 3)[0]
high_cook = np.where(cooks > 4/n)[0]

print("Outliers:", len(outliers))
print("Cook's D > 4/n:", len(high_cook))
print(train.iloc[outliers]) 
data2 = train.drop(train.index[outliers]).reset_index(drop=True)
Final_mod2 = smf.ols("avg_mark~study_hours+attend+num_learners+sleep+C(school)+C(mother_ed)+C(father_ed)",data=data2).fit()
print(Final_mod2.summary())

#After removing outliers
sns.boxplot(x=res2)
plt.xlabel("Residual")
plt.title("Boxplot of residuals (Final_mod2)")
plt.show()

"Corrective measure: rows 510 and 548 have studentized residuals of about"
"-7.1 and -11.7 and the largest Cook's distances, which caused the non-normal"
"errors (Shapiro p = 3.8e-22). They were removed (n = 801 -> 799) and the"
"model refitted. Adjusted R2 rose from 0.719 to 0.768 and all assumptions hold"

# Re-check all the assumptions on the final model 2:

res2 = Final_mod2.resid

anss2=het_breuschpagan(res2, Final_mod2.model.exog)[1]
print(f"\nBreusch-Pagan test for homoskedasticity: p-value={anss2}")
ans2=spec_white(res2, Final_mod2.model.exog)[1]
print(f"White's Specification test for homoskedasticity: p-value={ans2}")

"Ho:homoskedastic errors"
"Ha:heteroskedastic errors"
"Breusch-Pagan: p = 0.894 > 0.05, do not reject H0"
"White:         p = 0.545 > 0.05, do not reject H0"
"we can conclude that theres no evidence of heteroscedasticity"

print("Shapiro p-value (updated model):", shapiro(res2).pvalue)

"Ho: errors are normal"
"Ha: errors are not normal"
"Decision: p = 0.933 > 0.05, do not reject Ho"
"Conclusion: after removing the two outliers, the errors are normally distributed."

#QQ-PLOT (checking for normality)
sm.qqplot(res2, line="s")
plt.xlabel("Theoretical Quantiles")
plt.ylabel("Sample Quantiles (Residuals)")
plt.title("Normal Q-Q plot of residuals (Final_mod2, outliers remove)")
plt.show()
"the point roughly adhere to the reference point therefore we can conclude normality "


#Histogram (checking for normality)
sns.displot(res2, kind="kde", label="kernel density")
(mu_hat, sigma_hat) = norm.fit(res2)
(x_min, x_max) = plt.xlim()
xgrid = np.linspace(x_min, x_max, 1000)
pdfx = norm.pdf(xgrid, mu_hat, sigma_hat)
plt.plot(xgrid, pdfx, 'orange', linewidth=3, label="Normal density")
plt.hist(res2, density=True, edgecolor="black", alpha=0.5)
plt.xlabel("Residual")
plt.ylabel("Density")
plt.title("Histogram and density of residuals (Final_mod2, outliers removed)")
plt.legend()
plt.show()
"the graph shows the data is normal since kernel and normal curve are closed to each other"


#Multicollinearity on the optimal model
X2 = Final_mod2.model.exog
vif2 = [smoi.variance_inflation_factor(X2, i) for i in range(1, X2.shape[1])]
print("VIF (updated model):", vif2)
"All VIFs lie between 1.01 and 2.548, far below 10, so there is no"
"multicollinearity problem in the final model."



#What information would a manager need in order to make decisions based on our results

"Interpretation (each effect holds the other variables constant)"
"The model explains about 77% of the variation in learners' average marks, and a typical prediction is within about 4-5 marks."
"- Study hours: each extra hour is associated with +0.96 marks."
"- Attendance: each extra percentage point is associated with +0.94 marks."
"- Sleep: each extra hour is associated with +1.59 marks."
"- Class size: each extra learner in the class is associated with -0.11 marks (10 more learners is about -1.1 marks)."
"- School type: public-school learners score about 2.1 marks lower than private-school learners."
"- Mother's education (vs basic education): higher education +3.96, TVET +1.99, no schooling -1.43."
"- Father's education (vs basic education): higher education +3.64, TVET +1.99, no schooling -2.22."
"- Income, commute and area were not significant once these variables were included."



#--------------------------------------------------------------------------------------------
##Logistic regression model
#--------------------------------------------------------------------------------------------


train["passed"] = (train["avg_mark"] >= 50).astype(int)

model1 = smf.glm(formula="passed ~ study_hours + income + attend + commute + num_learners + sleep +  C(school) + C(mother_ed) + C(father_ed) + C(Area)", family = fam.Binomial(link=lnk.Logit()), data =train).fit()
print(model1.summary())
print(model1.aic)
print(model1.bic_llf)
mcfadden_r2 = 1 - (model1.deviance / model1.null_deviance)
print("McFadden pseudo R2:", mcfadden_r2)



#Removed insignificant variables and refitted the model
#Refine one
model2 = smf.glm(formula="passed ~ study_hours + attend + commute + sleep +  C(school) + C(Area)", family = fam.Binomial(link=lnk.Logit()), data = train).fit()
print(model2.summary())
"""
No. Observations = 801
Df Residuals = 793
Df Model = 7
Log-Likelihood = -211.58
Deviance = 423.16
Pseudo R² (CS) = 0.3628
AIC	439.16
BIC (bic_llf) = 476.65
"""
# Variable              Coef      Std Err   z        p-value   Significant? (alpha = 0.05)
# study_hours            0.4297    0.044     9.694    0.000     Significant
# attend                 0.2735    0.035     7.825    0.000     Significant
# C(school)[T.public]   -2.0515    0.320    -6.414    0.000     Significant
# sleep                  0.5138    0.122     4.214    0.000     Significant
# commute               -0.0390    0.022    -1.811    0.070     Not significant 
# C(Area)[T.urban]      -0.4858    0.598    -0.813    0.416     Not significant 
# C(Area)[T.suburban]   -0.2675    0.641    -0.418    0.676     Not significant 




#Refine optimal model
model3 = smf.glm(formula="passed ~ study_hours + attend + sleep +  C(school) ", family = fam.Binomial(link=lnk.Logit()), data = train).fit()
print(model3.summary())
print(model3.aic)
print(model3.bic_llf)
mcfadden_r2_2 = 1 - (model3.deviance / model3.null_deviance)
print("McFadden pseudo R2:", mcfadden_r2_2)
# No. Observations : 801
# Df Residuals     : 796
# Df Model         : 4
# Log-Likelihood   : -215.75
# Deviance         : 431.50
# Pseudo R2 (CS)   : 0.3561
# McFadden R2      : 0.4497
# AIC              : 441.50
# BIC (bic_llf)    : 464.93

# Variable              Coef      Std Err   z         p-value   Significant? (alpha = 0.05)
# attend                 0.2999    0.030     10.065    0.000     Significant
# study_hours            0.4388    0.044     10.035    0.000     Significant
# C(school)[T.public]   -2.1008    0.315     -6.678    0.000     Significant
# sleep                  0.5196    0.120      4.344    0.000     Significant
#All four predictors remain highly significant p < 0.05


#Multicollinearity: Basic correlation analysis
print(train[["study_hours", "attend", "sleep"]].corr())
#A basic correlation analysis of the continuous predictors showed correlations all |r| < 0.03, suggesting no multicollinearity concern. 




#Multicollinearity: VIF, using the fitted model's own design matrix
import statsmodels.stats.outliers_influence as smoi
noYdat = model3.model.exog
vif = [smoi.variance_inflation_factor(noYdat, i) for i in [1,2,3,4]]
print(vif)
#This was confirmed with VIF, calculated directly from the fitted model's design matrix: 
#all values were close to 1 far below the threshold of 5 typically used to flag a problem.



#Calculating the odds ratios from the optimal model3
odds = np.exp(model3.params.drop("Intercept"))
percent = (odds - 1) * 100
print(percent)
#>A 1-hour increase in study hours is associated with a 55.09% increase in the odds of passing.
#> A 1-point increase in attendance is associated with a 34.98% increase in the odds of passing.
#> A 1-hour increase in sleep is associated with a 68.13% increase in the odds of passing.
#> Being in a public school is associated with an 87.76% decrease in the odds of passing.





#Goodness-of-fit test using residual deviance
#Model fit using deviance test
from scipy.stats import chi2
dfd = model3.df_resid
devstat = model3.deviance
pval = 1-chi2.cdf(devstat, df=dfd) 
print(f"\nDeviance={devstat}, df={dfd}, and p-value={pval}")
#𝐻0: Model fits. 𝑣𝑠. 𝐻𝐴: Model does not fit
#Deviance=431.5006407545125, df=796, and p-value=1.0 
#Dont reject H0 the Model fits





#Getting all the fitted probabilities:
pihat = model3.fittedvalues.values
y = train["passed"].values



#Converting to zeros and ones and build the classification table at cutoff = 0.5.
predy = (pihat >= 0.5).astype(int)
tbl = pd.crosstab(y,predy)
print(tbl)
tbl = (tbl.T/(tbl.apply(sum,1))).T
print(tbl)
#Specificity (TRUE NEGATIVE RATE) is 55.84% (0.558442)
#Sensitivity (TRUE POSITIVE RATE) is 94.9% (0.948995)
#1 - Specificity (FALSE POSITIVE RATE) is 44.16% (0.441558)
#1 - Sensitivity (FALSE NEGATIVE RATE) is 5% (0.051005)




#ROC curve and AUC
from sklearn.metrics import roc_curve, roc_auc_score, auc
import matplotlib.pyplot as plt

roc_auc_train = roc_auc_score(y,pihat)
(fpr, tpr, threshold) = roc_curve(y,pihat)
roc_auc = auc(fpr,tpr)
print(f"\nroc_auc={roc_auc}")
#roc_auc=0.92285071960497

plt.plot(fpr,tpr,color ='blue',label=f"ROC curve(area= {roc_auc.round(3)})")
plt.plot([0,1],[0,1],'r--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title("Receiver Operating Characteristic Curve")
plt.legend(loc='lower right')
plt.show()
#The roc curve is close to the top left, the logistic regression model. is better also it has the AUC = 0.923 the value is close 1 that is the excellent model



#Optimal cut-off using Youden approach:
import numpy as np
sen = tpr
spec = 1 - fpr
youdindx = sen + spec - 1
opt_co = threshold[youdindx == np.max(youdindx)]
print(f"\nopt_co={opt_co}")
#opt_co=[0.77309284]

#building the classification table wiht new Optimal cut-off point 
predy = (pihat >= opt_co[0]).astype(int)
tbl = pd.crosstab(y, predy)
print(tbl)
tbl = (tbl.T / (tbl.apply(sum, 1))).T      
print(tbl)
#Specificity (TRUE NEGATIVE RATE) is 86.36%(0.863636)
#Sensitivity (TRUE POSITIVE RATE) is 86.4% (0.863988)
#1 - Specificity (FALSE POSITIVE RATE) is 13.64%(0.136364)
#1 - Sensitivity (FALSE NEGATIVE RATE) is 13.60%(0.136012)



#--------------------------------------------------------------------------------------------
##models_evaluation
#--------------------------------------------------------------------------------------------

train["passed"] = (train["avg_mark"] >= 50).astype(int)
test["passed"] = (test["avg_mark"] >= 50).astype(int)

#We classify passing in our model the following way: 1(passed), 0(failed)

#Linear Model

#removes the two outliers identified and renumbers rows from 0 after the drop
train_lin = train.drop(index=[510, 548]).reset_index(drop=True)

#refit using the same formula
final_lin = smf.ols(
    "avg_mark ~ study_hours + attend + num_learners + sleep + C(school) + C(mother_ed) + C(father_ed)",
    data=train_lin
).fit()

#Logistic Model

#refit using the same formula
final_log = smf.glm(
    "passed ~ study_hours + attend + sleep +  C(school)",
    family=fam.Binomial(link=lnk.Logit()),
    data=train
).fit()

#Predict on the test data

test["pred_avg_mark"] = final_lin.predict(test)
test["pred_prob_pass"] = final_log.predict(test)
test["pred_passed"] = (test["pred_prob_pass"] >= 0.77).astype(int)

#Linear Model Statistics

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, ConfusionMatrixDisplay

y_true = test["avg_mark"]
y_pred = test["pred_avg_mark"]

mae = mean_absolute_error(y_true, y_pred)
print("mean absolute error: ", round(mae, 4))
#average error in marks: 3.3509
#model's predicted mark is off by about 3.5 marks out of 100.

#root mean squared error
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
print("root mean square error: ", round(rmse, 4))
#root mean square error: 4.1951
#comparing the value of mae(3.6) and rmse(4.1) shows that most predictions are very close.

r2 = r2_score(y_true, y_pred)
print("R2: ", round(r2, 4))
#r2: 0.8151
#82% of variance in the test marks explained by the model

#Logistic Model statistics

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc, confusion_matrix

y_true_cls = test["passed"]
y_pred_cls = test["pred_passed"]
y_prob = test["pred_prob_pass"]

acc = accuracy_score(y_true_cls, y_pred_cls)
print("accuracy score: ", round(acc, 4))
#accuracy score: 0.8392 - model is correctly predicting whether a student passes or fails roughly 84% of the time on the test set.

prec = precision_score(y_true_cls, y_pred_cls)
print("precision: ", round(prec, 4))
#precision: 0.932 - when predicting pass the model is 93% correct.

rec = recall_score(y_true_cls, y_pred_cls)
print("recall score: ", round(rec, 4))
#recall score: 0.8616 - Out of all the students who actually passed, model caught 86% of them.

f1 = f1_score(y_true_cls, y_pred_cls)
print("f1 score: ", round(f1, 4))
#f1 score: 0.8954 - model is catching most passers and rarely mislabelling failer as a passer i.e neither precision nor recall 
#is dragging the other down.

auc_score = roc_auc_score(y_true_cls, y_prob)
print("area under curve: ", round(auc_score, 4))
#area under curve: 0.9181 - if randomly picking a student who failed and the one who passed, there is a 93% that model gave the
#passing student a higher predicted probability of passing than the failing student.

#Linear Model Plots

#Actual vs Predicted

lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]

plt.scatter(y_true, y_pred, alpha=0.5, edgecolors="k", linewidths=0.3)
plt.plot(lims, lims, "r--", label="Perfect prediction")

plt.xlabel("Actual average marks")
plt.ylabel("Predicted average mark")
plt.title("Linear: Actual vs Predicted")
plt.legend()
plt.show()
"""
The vast majority of the blue data points form a clean, compact cloud that runs tightly parallel to the red dashed "Perfect prediction" line. 
This visual pattern proves that your model is making reliable predictions.
"""

#Residual plot

resid = y_true - y_pred

plt.scatter(y_pred, resid, color="red", alpha=0.5)
plt.axhline(0, color="black", linestyle="--")
plt.xlabel("Predicted average mark")
plt.ylabel("Residual")
plt.title("Linear: Residual Plot")
plt.show()
"""
The residual plot for the linear model shows no obvious pattern — residuals are roughly symmetric around zero, 
with no obvious curve. This suggests linearity assumption is reasonable.
"""
#Logistic Model Plots

#Confusion matrix

cm = confusion_matrix(y_true_cls, y_pred_cls)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Pred Fail", "Pred Pass"],
            yticklabels=["True Fail", "True Pass"])
plt.title(f"Logistic: Confusion Matrix\nAccuracy = {acc:.3f}")
plt.show()
"""
-TN (True Negative) = 30 — students who failed and were correctly predicted to fail.
-FP (False Positive) = 10 — students who failed but were predicted to pass.
-FN (False Negative) = 22 — students who passed but were predicted to fail.
-TP (True Positive) = 137 — students who passed and were correctly predicted to pass.

Total Students = 30 + 10 + 22 + 137 = 199.
"""

fpr, tpr, _ = roc_curve(y_true_cls, y_prob)

plt.plot(fpr, tpr, color='blue', label=f"ROC curve (area = {round(auc_score, 4)})")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Logistic: ROC curve")
plt.legend()
plt.show()
"""
blue line leans toward the top-left corner right at the beginning - model can catch a huge percentage of passing students with very few false alarms
supported by the strong value of the area under the curve.
"""
