# Literature comparison: VMD + entropy for bearing fault diagnosis

For Chapter 2 (literature review) and Chapter 5 (discussion).
Details are taken from the abstracts and publisher records. Before citing a paper, open its full text and check
the dataset and the accuracy. Where the abstract does not give a value, the table says "see full text".

## 1. Studies that combine VMD and entropy

| No | Authors (year) | Journal | VMD setting | Entropy feature | Classifier | Data | Reported result |
|---|---|---|---|---|---|---|---|
| 1 | Zheng X., Zhou G., Ren H., Fu Y. (2017) | J. Vibration and Shock 36(22) 22-28 | VMD | Permutation entropy of each mode | SVM | see full text | Better than EMD + PE |
| 2 | Ye M., Yan X., Jia M. (2021) | Entropy 23(6) 762, doi:10.3390/e23060762 | VMD | Multiscale permutation entropy (MPE) | PSO-optimised SVM | Two experimental cases | Higher than VMD-MSE, VMD-MFE, EMD-MPE and WT-MPE |
| 3 | Lv J., Sun W., Wang H., Zhang F. (2021) | Sensors 21(16) 5297, doi:10.3390/s21165297 | VMD | Refined composite multiscale dispersion entropy (RCMDE) | Sparrow-search-optimised SVM | Wind turbine drivetrain simulator | RCMDE better than multiscale sample entropy and multiscale dispersion entropy |
| 4 | Jin Z., Chen G., Yang Z. (2022) | Entropy 24(7) 927, doi:10.3390/e24070927 | K and alpha chosen by whale optimisation (WOA) | MPE | MPSO-optimised LSSVM | see full text | Higher than PSO-SVM, LSSVM and PSO-LSSVM |
| 5 | Jin Z., Sun Y. (2022/2023) | J. Vib. Eng. Technol. 11(2), doi:10.1007/s42417-022-00595-9 | VMD | Fuzzy entropy | Deep belief network (butterfly-optimised) | Two experiments | 98.33 % and 100 % |
| 6 | Zhuang D. et al. (2023) | Sensors 23(2) 991, doi:10.3390/s23020991 | VMD | Sample entropy | SMO classifier (bat-algorithm-optimised) | see full text | "good recognition rate" (see full text) |
| 7 | Ma Z., Zhang Y. (2025) | Scientific Reports, doi:10.1038/s41598-025-89161-3 | K and alpha chosen by the RIME algorithm | Sample entropy of the reconstructed signal | SVM | see full text | 99.79 % (98.33 % with WOA-VMD) |
| 8 | Xia X., Wang X., Chen W. (2025) | Int. J. Rotating Machinery, doi:10.1155/ijrm/7990867 | Optimised VMD | Fuzzy dispersion entropy | SVM-based hybrid model | see full text | see full text |

## 2. Entropy without VMD, and MaFaulDa studies

| No | Authors (year) | Journal | Method | Data | Reported result |
|---|---|---|---|---|---|
| 9 | Liu A., Yang Z., Li H., Wang C., Liu X. (2022) | Sensors 22(5) 2046 | Refined composite multiscale reverse dispersion entropy + feature selection + random forest | Simulation + experimental bearing data | 97.33 % after feature selection; +2.67 % vs RCMDE, +8.67 % vs MDE |
| 10 | Rigas S. et al. (2024 preprint / 2025) | Entropy 27(4) 403, doi:10.3390/e27040403 (preprint arXiv:2412.01322) | Time, frequency and wavelet features (incl. wavelet Shannon entropy) + Kolmogorov-Arnold network | CWRU and MaFaulDa | Perfect F1 for fault detection (see full text for MaFaulDa) |

## 3. Comparison with this project

| | Most papers | This project |
|---|---|---|
| Decomposition | VMD; K and alpha often chosen by an optimiser (WOA, PSO, RIME, GOA) | VMD; K = 4, 6, 8 and alpha = 1000, 2000, 5000 tested in a grid + centre-frequency check |
| Entropy | usually ONE entropy, often multiscale (MPE most common; fuzzy, sample, dispersion) | SEVEN entropies compared on the same data (SampEn, ApEn, FuzzyEn, PermEn, DispEn, SpecEn, ShanEn) |
| Classifier | SVM (often with an optimiser), LSSVM, random forest, DBN | SVM and k-NN without optimiser |
| Data | mostly CWRU or own rig, few MaFaulDa | MaFaulDa (underhang bearing, 0g, 3 speeds) |
| Test | usually random train/test split | time split AND leave-one-speed-out (unseen speed) |
| Accuracy | typically 95-100 % | 98 % (time split), 71 % (unseen speed) |
| Best combination | MPE most popular | VMD (K = 6, alpha = 1000) + dispersion entropy |
| Envelope | used for VMD tuning (minimum envelope entropy) or fault-frequency check | fault-frequency check (step 5) and as feature (step 7e: 91 %, worse than without envelope) |

## 4. Points for the discussion

1. The method of this project (VMD -> entropy of each mode -> SVM) is the most common approach in the literature (papers 1-8).
2. Most papers test one entropy. This project compares seven on the same data, which shows which entropy suits which signal.
   Here dispersion entropy was best, in line with paper 3, which found dispersion-type entropy better than sample entropy.
3. The 98 % of this project is in the same range as papers 5 and 7 (98-100 %).
4. Most papers report a random split. The unseen-speed test of this project (71 %) is stricter and shows that entropy
   values depend on shaft speed. Few papers test this.
5. Papers 4 and 7 choose K and alpha with an optimiser. This could be future work; the grid used here is simpler
   and easier to explain.
6. MaFaulDa is rarely used for VMD + entropy studies (paper 10 used it with other features), so results on it add
   something new compared with the many CWRU studies.

## Sources

- https://jvs.sjtu.edu.cn/EN/Y2017/V36/I22/22
- https://www.mdpi.com/1099-4300/23/6/762
- https://www.mdpi.com/1424-8220/21/16/5297
- https://www.mdpi.com/1099-4300/24/7/927
- https://link.springer.com/article/10.1007/s42417-022-00595-9
- https://www.mdpi.com/1424-8220/23/2/991
- https://www.nature.com/articles/s41598-025-89161-3
- https://onlinelibrary.wiley.com/doi/abs/10.1155/ijrm/7990867
- https://www.mdpi.com/1424-8220/22/5/2046
- https://www.mdpi.com/1099-4300/27/4/403 and https://arxiv.org/abs/2412.01322
