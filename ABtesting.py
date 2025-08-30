import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

# =============================
# 1. SIMULATE OR LOAD DATA
# =============================
np.random.seed(42)  # reproducibility

# Example: 2 groups, each with 1000 visitors
n_A = 1000  # visitors in control group A
n_B = 1000  # visitors in treatment group B

# Conversion rates (true underlying probabilities)
p_A = 0.12  # 12% conversion
p_B = 0.15  # 15% conversion

# Simulate conversions: 1 = converted, 0 = did not convert
conversions_A = np.random.binomial(1, p_A, n_A)
conversions_B = np.random.binomial(1, p_B, n_B)

# Create a DataFrame for inspection
df = pd.DataFrame({
    "Group": ["A"] * n_A + ["B"] * n_B,
    "Converted": np.concatenate([conversions_A, conversions_B])
})

print("🔹 First few rows of simulated data:\n", df.head(), "\n")

# =============================
# 2. DESCRIPTIVE STATISTICS
# =============================
# Conversion rates
conversion_rate_A = conversions_A.mean()
conversion_rate_B = conversions_B.mean()

# Number of conversions
success_A = conversions_A.sum()
success_B = conversions_B.sum()

# Print summary
print("📊 Descriptive Statistics:")
print(f"Group A: {success_A}/{n_A} = {conversion_rate_A:.4f}")
print(f"Group B: {success_B}/{n_B} = {conversion_rate_B:.4f}")
print(f"Difference (B - A): {conversion_rate_B - conversion_rate_A:.4f}\n")

# =============================
# 3. FREQUENTIST APPROACH
# =============================

# --- (a) Two-proportion z-test
successes = np.array([success_A, success_B])
samples = np.array([n_A, n_B])

z_stat, p_value = stats.proportions_ztest(successes, samples)
print("📌 Frequentist Z-Test Results:")
print(f"Z-statistic: {z_stat:.3f}")
print(f"P-value: {p_value:.4f}")

# --- (b) Confidence Intervals for conversion rates
conf_int_A = stats.binomtest(success_A, n_A).proportion_ci(confidence_level=0.95)
conf_int_B = stats.binomtest(success_B, n_B).proportion_ci(confidence_level=0.95)

print(f"\n95% CI for Group A conversion: {conf_int_A}")
print(f"95% CI for Group B conversion: {conf_int_B}")

# --- (c) Confidence Interval for difference in proportions
# Standard error of the difference
p_pool = (success_A + success_B) / (n_A + n_B)  # pooled probability
se_diff = np.sqrt(p_pool * (1 - p_pool) * (1/n_A + 1/n_B))

# CI for difference
diff = conversion_rate_B - conversion_rate_A
z_crit = stats.norm.ppf(0.975)  # 1.96 for 95% CI
ci_low, ci_high = diff - z_crit * se_diff, diff + z_crit * se_diff

print(f"95% CI for difference in conversion rates (B - A): ({ci_low:.4f}, {ci_high:.4f})\n")

# =============================
# 4. EFFECT SIZE (Cohen’s h)
# =============================
# Cohen’s h for proportions: h = 2 * arcsin(sqrt(p1)) - 2 * arcsin(sqrt(p2))
def cohens_h(p1, p2):
    return 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))

effect_size = cohens_h(conversion_rate_B, conversion_rate_A)
print(f"📌 Effect Size (Cohen’s h): {effect_size:.3f} (small=0.2, medium=0.5, large=0.8)\n")

# =============================
# 5. BAYESIAN APPROACH
# =============================
# Using Beta distribution as conjugate prior for binomial likelihood
alpha_prior, beta_prior = 1, 1  # uniform prior Beta(1,1)

# Posterior for Group A
posterior_A = stats.beta(alpha_prior + success_A, beta_prior + (n_A - success_A))
# Posterior for Group B
posterior_B = stats.beta(alpha_prior + success_B, beta_prior + (n_B - success_B))

# Probability that B > A
samples_A = posterior_A.rvs(100_000)
samples_B = posterior_B.rvs(100_000)

prob_B_superior = np.mean(samples_B > samples_A)
print(f"📌 Bayesian Result: P(B > A) = {prob_B_superior:.3f}\n")

# =============================
# 6. VISUALIZATIONS
# =============================

# --- Conversion rates bar plot
plt.figure(figsize=(6,4))
plt.bar(["A (Control)", "B (Treatment)"], [conversion_rate_A, conversion_rate_B], 
        color=["skyblue", "lightgreen"], edgecolor="black")
plt.ylabel("Conversion Rate")
plt.title("A/B Test Conversion Rates")
plt.show()

# --- Bayesian posterior distributions
x = np.linspace(0, 0.3, 1000)
plt.figure(figsize=(8,5))
plt.plot(x, posterior_A.pdf(x), label="Posterior A", color="blue")
plt.plot(x, posterior_B.pdf(x), label="Posterior B", color="green")
plt.title("Posterior Distributions of Conversion Rates")
plt.xlabel("Conversion Rate")
plt.ylabel("Density")
plt.legend()
plt.show()
