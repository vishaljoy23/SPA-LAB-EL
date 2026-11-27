# Uncertainty-Aware Online Learning — Lab Benchmark Results

Evaluated on `1500` streaming events per scenario (Target Coverage $1 - \alpha = 0.90$).

| Experiment | Task | Target Cov | Empirical Cov | Post-Drift Cov | Avg Width/Size | Mean Err | Accepted Err | Err Drop (15% Abstain) | Drift Alerts | P99 Latency (ms) | Throughput (ev/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Synthetic Reg (Static Conformal) | regression | 0.90 | **0.893** | 0.852 | 5.42 | 1.240 | 0.895 | 19.7% | 0 | 0.90 | 1838 |
| Synthetic Reg (ACI) | regression | 0.90 | **0.896** | 0.898 | 6.51 | 1.240 | 0.923 | 21.5% | 0 | 0.84 | 1950 |
| Synthetic Reg (ACI + ADWIN) | regression | 0.90 | **0.879** | 0.882 | 6.42 | 1.222 | 0.917 | 21.2% | 18 | 0.91 | 1900 |
| Synthetic Reg (ACI + Delay D=50) | regression | 0.90 | **0.772** | 0.693 | 22.81 | 1.753 | 1.471 | 16.4% | 24 | 0.91 | 1859 |
| Bike Sharing (Static Conformal) | regression | 0.90 | **0.930** | 0.845 | 210.83 | 35.297 | 28.011 | 12.5% | 0 | 1.18 | 1799 |
| Bike Sharing (ACI + ADWIN) | regression | 0.90 | **0.884** | 0.880 | 158.94 | 38.118 | 33.834 | 23.2% | 28 | 0.96 | 1785 |
| SEA Drift (ACI + Leveraging Bagging) | classification | 0.90 | **0.921** | 0.885 | 1.44 | 0.233 | 0.184 | 17.7% | 3 | 1.02 | 2038 |
| Elec2 Price Shift (ACI + ADWIN) | classification | 0.90 | **0.924** | 0.905 | 1.42 | 0.201 | 0.156 | 20.4% | 0 | 1.03 | 1788 |
